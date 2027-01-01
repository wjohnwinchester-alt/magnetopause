from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
import io
import json
import math
from pathlib import Path
import threading
from typing import Any

from PIL import Image

PRICING = json.loads(Path(__file__).with_name("pricing.json").read_text(encoding="utf-8"))
CREDIT_LIMIT = int(PRICING["credits_per_prompt"])
CALL_LIMIT = int(PRICING["calls_per_prompt"])
LONG_CONTEXT = int(PRICING["long_context_above_input_tokens"])
FULL_LIMIT = 5_000_000
LOW_BUDGET = CREDIT_LIMIT < FULL_LIMIT
WORKING_CEILING = 2_910_000 if CREDIT_LIMIT == 3_000_000 else int(CREDIT_LIMIT * 0.97)
EMERGENCY_CEILING = 2_998_000 if CREDIT_LIMIT == 3_000_000 else int(CREDIT_LIMIT * 0.999)
SAFETY = max(0.03, (CREDIT_LIMIT - WORKING_CEILING) / max(CREDIT_LIMIT, 1))
HARD_ROOM = max(0.0005, (CREDIT_LIMIT - EMERGENCY_CEILING) / max(CREDIT_LIMIT, 1))
TOKENS_PER_IMAGE = 1340
CHARS_PER_TOKEN = 2.75
PROTOCOL_OVERHEAD_TOKENS = 340
MAX_WIRE_BYTES = 8 * 1024 * 1024

VOTE_GUARD_IN = 5_000
VOTE_GUARD_OUT = 1_600

RESERVE_OUTPUT: dict[tuple[str, int], int] = {
    ("gpt-6.3-astra", 8800): 8800,
    ("gpt-6.2-sol", 24500): 24500,
    ("gpt-6.2-sol", 10100): 10100,
    ("gpt-6.2-sol", 9500): 9500,
    ("gpt-6.2-sol", 4096): 4096,
    ("gpt-6.2-sol", 2048): 2048,
    ("gpt-6.2-sol", 1536): 1536,
    ("gpt-6.2-sol", 1024): 1024,
}


def extract_strict_usage(usage: object) -> tuple[int, int]:
    if usage is None:
        raise ValueError("Missing usage object")
    get = (lambda obj, key: obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None))
    in_tok = get(usage, "input_tokens")
    out_tok = get(usage, "output_tokens")
    tot_tok = get(usage, "total_tokens")
    if type(in_tok) is not int or type(out_tok) is not int or in_tok < 0 or out_tok < 0:
        raise ValueError(f"Invalid token counts: input={in_tok!r}, output={out_tok!r}")
    if tot_tok is not None and (type(tot_tok) is not int or tot_tok != in_tok + out_tok):
        raise ValueError(f"Inconsistent total_tokens: {tot_tok!r} != {in_tok} + {out_tok}")
    return in_tok, out_tok


def call_credits(model: str, input_tokens: int, output_tokens: int) -> int:
    if type(input_tokens) is not int or type(output_tokens) is not int or input_tokens < 0 or output_tokens < 0:
        raise ValueError(f"Invalid token counts: input={input_tokens!r}, output={output_tokens!r}")
    weights = PRICING["models"][model]
    long = input_tokens > LONG_CONTEXT
    in_w = Decimal(str(weights["long_input_credits_per_token" if long else "input_credits_per_token"]))
    out_w = Decimal(str(weights["long_output_credits_per_token" if long else "output_credits_per_token"]))
    total = in_w * Decimal(input_tokens) + out_w * Decimal(output_tokens)
    return int(total.to_integral_value(rounding=ROUND_CEILING))


def quote_call_pair(model: str, in_cap: int, out_cap: int, *, is_vote: bool = False) -> tuple[int, int]:
    nominal = call_credits(model, in_cap, out_cap)
    if is_vote:
        guarded = call_credits(model, max(in_cap, VOTE_GUARD_IN), max(out_cap, VOTE_GUARD_OUT))
    else:
        g_in = in_cap + 1_000
        g_out = (5 * out_cap + 3) // 4
        guarded = call_credits(model, g_in, g_out)
    return nominal, max(nominal, guarded)


def quote_slot_hold(
    model: str,
    in_cap: int,
    out_cap: int,
    *,
    n_votes: int = 0,
    vote_model: str = "gpt-6.2-sol",
    vote_in_cap: int = 4_800,
    vote_out_cap: int = 1_024,
    renders: int = 0,
) -> SlotHold:
    ed_n, ed_g = quote_call_pair(model, in_cap, out_cap, is_vote=False)
    if n_votes > 0:
        v_n, v_g = quote_call_pair(vote_model, vote_in_cap, vote_out_cap, is_vote=True)
    else:
        v_n, v_g = 0, 0
    return SlotHold(
        nominal=ed_n + n_votes * v_n,
        guarded=ed_g + n_votes * v_g,
        calls=1 + n_votes,
        renders=renders,
    )


def worst_case(model: str, text_chars: int, images: int, max_output_tokens: int) -> float:
    input_tokens = (4 * int(text_chars) + 10) // 11 + images * TOKENS_PER_IMAGE + PROTOCOL_OVERHEAD_TOKENS
    return float(call_credits(model, input_tokens, RESERVE_OUTPUT.get((model, max_output_tokens), max_output_tokens)))


def exact_case(model: str, text_chars: int, images: int, output_tokens: int) -> float:
    input_tokens = (4 * int(text_chars) + 10) // 11 + images * TOKENS_PER_IMAGE + PROTOCOL_OVERHEAD_TOKENS
    return float(call_credits(model, input_tokens, output_tokens))


def image_dimensions_tokens(width: int, height: int) -> int:
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    scale = min(1.0, 2048.0 / max(width, height))
    sw, sh = width * scale, height * scale
    if min(sw, sh) > 768.0:
        s2 = 768.0 / min(sw, sh)
        sw, sh = sw * s2, sh * s2
    tiles_x = max(1, int(math.ceil(sw / 512.0)))
    tiles_y = max(1, int(math.ceil(sh / 512.0)))
    est = 140 + 300 * (tiles_x * tiles_y)
    return max(1280, est)


def _image_token_bound(data_uri: str) -> int:
    if not data_uri.startswith("data:image/"):
        raise ValueError("Unsupported image_url scheme")
    comma = data_uri.find(",")
    if comma < 0:
        raise ValueError("Malformed data URI")
    raw = base64.b64decode(data_uri[comma + 1 :], validate=False)
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
    return image_dimensions_tokens(w, h)


def _escaped_json_upper_bound(raw: bytes) -> int:
    extra = raw.count(b"\\") + raw.count(b'"') + raw.count(b"\n") + raw.count(b"\r") + raw.count(b"\t")
    ctrl = sum(1 for b in raw if b < 0x20 and b not in (9, 10, 13))
    return len(raw) + extra + 5 * ctrl


def measure_payload_bytes_and_images(
    instructions: str,
    content: Sequence[dict[str, Any]],
    text_schema: dict[str, Any] | None = None,
) -> tuple[int, int, int]:
    ins_bytes = (instructions or "").encode("utf-8")
    utf8_bytes = len(ins_bytes)
    wire_bytes = _escaped_json_upper_bound(ins_bytes) + 1024
    img_tokens = 0
    for item in content:
        kind = item.get("type")
        if kind == "input_text":
            raw_t = str(item.get("text", "")).encode("utf-8")
            utf8_bytes += len(raw_t)
            wire_bytes += _escaped_json_upper_bound(raw_t) + 96
        elif kind == "input_image":
            uri = str(item.get("image_url", ""))
            img_tokens += _image_token_bound(uri)
            wire_bytes += len(uri.encode("utf-8")) + 96
        else:
            raise ValueError(f"Unsupported content item type: {kind!r}")
    if text_schema is not None:
        sch = json.dumps(text_schema, separators=(",", ":")).encode("utf-8")
        utf8_bytes += len(sch)
        wire_bytes += len(sch) + 96
    return utf8_bytes, img_tokens, wire_bytes


def quote_input_tokens(
    instructions: str,
    content: Sequence[dict[str, Any]],
    text_schema: dict[str, Any] | None = None,
) -> int:
    utf8_bytes, img_tokens, _ = measure_payload_bytes_and_images(instructions, content, text_schema)
    text_tokens = (4 * utf8_bytes + 10) // 11
    return PROTOCOL_OVERHEAD_TOKENS + img_tokens + text_tokens


def estimate_input_tokens(
    instructions: str,
    content: Sequence[dict[str, Any]],
    text_schema: dict[str, Any] | None = None,
    *,
    model: str = "gpt-6.2-sol",
    js_bytes: int = 0,
) -> tuple[int, int]:
    utf8_bytes, img_tokens, wire_bytes = measure_payload_bytes_and_images(instructions, content, text_schema)
    base_q = PROTOCOL_OVERHEAD_TOKENS + img_tokens + (4 * utf8_bytes + 10) // 11
    if "astra" not in model or js_bytes <= 0:
        return base_q, wire_bytes
    j_clamped = min(utf8_bytes, max(0, int(js_bytes)))
    p_bytes = utf8_bytes - j_clamped
    guarded_q = PROTOCOL_OVERHEAD_TOKENS + img_tokens + (4 * p_bytes + 10) // 11 + (4 * j_clamped + 8) // 9
    return max(base_q, guarded_q), wire_bytes


@dataclass(frozen=True)
class SlotHold:
    nominal: int
    guarded: int
    calls: int
    renders: int = 0

    @property
    def credits(self) -> int:
        return self.nominal


class Ledger:
    def __init__(
        self,
        *,
        working_ceiling: int = WORKING_CEILING,
        guarded_ceiling: int | None = None,
        hard_limit: int = CREDIT_LIMIT,
        call_limit: int = CALL_LIMIT,
        render_limit: int = 78,
    ) -> None:
        self._lock = threading.Lock()
        self.working_ceiling = int(working_ceiling)
        self.hard_limit = int(hard_limit)
        self.guarded_ceiling = int(self.hard_limit if guarded_ceiling is None else guarded_ceiling)
        self.call_limit = int(call_limit)
        self.render_limit = int(render_limit)

        self.settled_credits = 0
        self.settled_calls = 0
        self.used_renders = 0

        self.in_flight: dict[Any, tuple[int, int]] = {}
        self.settled_keys: dict[Any, int] = {}
        self.unknown_keys: set[Any] = set()

        self.holds: dict[str, SlotHold] = {}
        self.prebook_nominal_envelope = 0
        self.guard_breached = False
        self.faulted = False

    @property
    def in_flight_nominal(self) -> int:
        return sum(v[0] for v in self.in_flight.values())

    @property
    def in_flight_guarded(self) -> int:
        return sum(v[1] for v in self.in_flight.values())

    @property
    def in_flight_calls(self) -> int:
        return len(self.in_flight)

    def _other_totals(self, exclude_slot: str = "") -> tuple[int, int, int, int]:
        nom = sum(h.nominal for k, h in self.holds.items() if k != exclude_slot)
        grd = sum(h.guarded for k, h in self.holds.items() if k != exclude_slot)
        cal = sum(h.calls for k, h in self.holds.items() if k != exclude_slot)
        rnd = sum(h.renders for k, h in self.holds.items() if k != exclude_slot)
        return nom, grd, cal, rnd

    def prebook(
        self,
        slot: str,
        nominal: int,
        calls: int,
        renders: int = 0,
        *,
        guarded: int | None = None,
    ) -> SlotHold:
        g_val = int(nominal if guarded is None else guarded)
        new_hold = SlotHold(int(nominal), max(int(nominal), g_val), int(calls), int(renders))
        with self._lock:
            if self.faulted or self.guard_breached:
                raise ValueError(f"Ledger is faulted/frozen; cannot prebook {slot}")
            o_nom, o_grd, o_cal, o_rnd = self._other_totals(exclude_slot=slot)
            if (
                self.settled_credits + self.in_flight_nominal + o_nom + new_hold.nominal > self.working_ceiling
                or self.settled_credits + self.in_flight_guarded + o_grd + new_hold.guarded > self.guarded_ceiling
                or self.settled_calls + self.in_flight_calls + o_cal + new_hold.calls > self.call_limit
                or self.used_renders + o_rnd + new_hold.renders > self.render_limit
            ):
                raise ValueError(f"Prebook exceeds ceiling for slot {slot}")
            self.holds[slot] = new_hold
            cur_env = self.settled_credits + self.in_flight_nominal + o_nom + new_hold.nominal
            if cur_env > self.prebook_nominal_envelope:
                self.prebook_nominal_envelope = cur_env
            return new_hold

    def admit_slot(
        self,
        slot: str,
        nominal: int,
        calls: int,
        renders: int = 0,
        *,
        guarded: int | None = None,
    ) -> bool:
        g_val = int(nominal if guarded is None else guarded)
        new_hold = SlotHold(int(nominal), max(int(nominal), g_val), int(calls), int(renders))
        with self._lock:
            if self.faulted or self.guard_breached:
                return False
            o_nom, o_grd, o_cal, o_rnd = self._other_totals(exclude_slot=slot)
            if (
                self.settled_credits + self.in_flight_nominal + o_nom + new_hold.nominal > self.working_ceiling
                or self.settled_credits + self.in_flight_guarded + o_grd + new_hold.guarded > self.guarded_ceiling
                or self.settled_calls + self.in_flight_calls + o_cal + new_hold.calls > self.call_limit
                or self.used_renders + o_rnd + new_hold.renders > self.render_limit
            ):
                return False
            self.holds[slot] = new_hold
            return True

    def upgrade_holds_from_savings(self, updates: dict[str, SlotHold], *, min_source_savings: int = 0, actual_source_savings: int = 0) -> bool:
        with self._lock:
            if self.faulted or self.guard_breached or not updates:
                return False
            if actual_source_savings < min_source_savings:
                return False
            if any(slot not in self.holds for slot in updates):
                return False
            merged = dict(self.holds)
            merged.update(updates)
            tot_nom = self.settled_credits + self.in_flight_nominal + sum(h.nominal for h in merged.values())
            tot_grd = self.settled_credits + self.in_flight_guarded + sum(h.guarded for h in merged.values())
            tot_cal = self.settled_calls + self.in_flight_calls + sum(h.calls for h in merged.values())
            tot_rnd = self.used_renders + sum(h.renders for h in merged.values())
            nom_cap = min(self.working_ceiling, self.prebook_nominal_envelope) if self.prebook_nominal_envelope > 0 else self.working_ceiling
            if (
                tot_nom > nom_cap
                or tot_grd > self.guarded_ceiling
                or tot_cal > self.call_limit
                or tot_rnd > self.render_limit
            ):
                return False
            self.holds = merged
            return True

    def remaining_holds(self, exclude_slot: str = "") -> SlotHold:
        with self._lock:
            nom, grd, cal, rnd = self._other_totals(exclude_slot=exclude_slot)
            return SlotHold(nom, grd, cal, rnd)

    def release_slot(self, slot: str) -> None:
        with self._lock:
            self.holds.pop(slot, None)

    def release_all_holds(self) -> None:
        with self._lock:
            self.holds.clear()

    def can_admit(
        self,
        nominal: int,
        calls: int,
        renders: int = 0,
        *,
        guarded: int | None = None,
        exclude_slot: str = "",
    ) -> bool:
        g_val = max(int(nominal), int(nominal if guarded is None else guarded))
        with self._lock:
            if self.faulted or self.guard_breached:
                return False
            o_nom, o_grd, o_cal, o_rnd = self._other_totals(exclude_slot=exclude_slot)
            return (
                self.settled_credits + self.in_flight_nominal + o_nom + int(nominal) <= self.working_ceiling
                and self.settled_credits + self.in_flight_guarded + o_grd + g_val <= self.guarded_ceiling
                and self.settled_calls + self.in_flight_calls + o_cal + int(calls) <= self.call_limit
                and self.used_renders + o_rnd + int(renders) <= self.render_limit
            )

    def begin_calls(
        self,
        slot: str,
        call_specs: Sequence[tuple[Any, int, int]],
        *,
        secured_gate: bool = False,
    ) -> bool:
        if not call_specs:
            return True
        keys = [spec[0] for spec in call_specs]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate call_key in begin_calls batch")
        tot_nom = sum(int(spec[1]) for spec in call_specs)
        tot_grd = sum(max(int(spec[1]), int(spec[2])) for spec in call_specs)
        n_calls = len(call_specs)

        with self._lock:
            if self.faulted:
                return False
            if self.guard_breached and not secured_gate:
                return False
            if any(k in self.in_flight or k in self.settled_keys or k in self.unknown_keys for k in keys):
                raise ValueError("Call key already active or settled")
            cur = self.holds.get(slot)
            if secured_gate and (cur is None or cur.calls < n_calls):
                return False

            o_nom, o_grd, o_cal, _ = self._other_totals(exclude_slot=slot)
            rem_nom = max(0, (cur.nominal - tot_nom) if cur is not None else 0)
            rem_grd = max(0, (cur.guarded - tot_grd) if cur is not None else 0)
            rem_cal = max(0, (cur.calls - n_calls) if cur is not None else 0)

            proj_calls = self.settled_calls + self.in_flight_calls + o_cal + rem_cal + n_calls
            proj_grd = self.settled_credits + self.in_flight_guarded + o_grd + rem_grd + tot_grd
            proj_nom = self.settled_credits + self.in_flight_nominal + o_nom + rem_nom + tot_nom

            if proj_calls > self.call_limit or proj_grd > self.guarded_ceiling:
                return False
            if (not secured_gate or self.guarded_ceiling <= self.working_ceiling) and proj_nom > self.working_ceiling:
                return False

            if cur is not None:
                self.holds[slot] = SlotHold(rem_nom, rem_grd, rem_cal, cur.renders)
            for key, nom_q, grd_q in call_specs:
                self.in_flight[key] = (int(nom_q), max(int(nom_q), int(grd_q)))
            return True

    def cancel_unsent(self, call_key: Any) -> None:
        with self._lock:
            self.in_flight.pop(call_key, None)

    def mark_dispatched_unknown(self, call_key: Any) -> None:
        with self._lock:
            if call_key in self.settled_keys or call_key in self.unknown_keys:
                return
            self.in_flight.pop(call_key, None)
            self.unknown_keys.add(call_key)
            self.settled_calls += 1
            self.faulted = True

    def settle_call(self, call_key: Any, model: str, usage: object | None) -> int:
        with self._lock:
            if call_key in self.settled_keys or call_key in self.unknown_keys:
                raise ValueError(f"Duplicate settlement for call_key={call_key!r}")
            if call_key not in self.in_flight:
                raise ValueError(f"Unknown in-flight call_key={call_key!r}")

            _, grd_q = self.in_flight.pop(call_key)

            if usage is None:
                self.unknown_keys.add(call_key)
                self.settled_calls += 1
                self.faulted = True
                return 0

            try:
                in_tok, out_tok = extract_strict_usage(usage)
                charged = call_credits(model, in_tok, out_tok)
            except Exception:
                self.unknown_keys.add(call_key)
                self.settled_calls += 1
                self.faulted = True
                raise

            self.settled_keys[call_key] = charged
            self.settled_credits += charged
            self.settled_calls += 1
            if charged > grd_q:
                self.guard_breached = True
            if self.settled_credits > self.hard_limit or self.settled_calls > self.call_limit:
                self.faulted = True
            return charged

    def record_render(self, slot: str = "") -> bool:
        with self._lock:
            cur = self.holds.get(slot)
            _, _, _, o_rnd = self._other_totals(exclude_slot=slot)
            rem_rnd = max(0, (cur.renders - 1) if cur is not None else 0)
            if self.used_renders + o_rnd + rem_rnd + 1 > self.render_limit:
                return False
            if cur is not None and cur.renders > 0:
                self.holds[slot] = SlotHold(cur.nominal, cur.guarded, cur.calls, rem_rnd)
            self.used_renders += 1
            return True

    def verify_clean(self) -> None:
        with self._lock:
            if self.unknown_keys:
                raise ValueError(f"Unresolved unknown usage keys: {sorted(self.unknown_keys)!r}")
            if self.in_flight:
                raise ValueError(f"Unsettled in-flight keys: {sorted(self.in_flight)!r}")
            if self.holds:
                raise ValueError(f"Unreleased slot holds: {sorted(self.holds)!r}")
            if self.settled_calls > self.call_limit:
                raise ValueError(f"Call limit exceeded: {self.settled_calls} > {self.call_limit}")
            if self.settled_credits > self.hard_limit:
                raise ValueError(f"Credit limit exceeded: {self.settled_credits} > {self.hard_limit}")
            if self.used_renders > self.render_limit:
                raise ValueError(f"Render limit exceeded: {self.used_renders} > {self.render_limit}")
            if self.faulted:
                raise ValueError("Ledger faulted during run")
