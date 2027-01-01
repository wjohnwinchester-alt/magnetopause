from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
from typing import Protocol

S1_ANGLES: tuple[tuple[int, int, str, str], ...] = (
    (30, 0, "front_left", "slightly left of the front"),
    (330, 0, "front_right", "slightly right of the front"),
    (0, 15, "front_below", "the front, from slightly below"),
    (0, -30, "front_above", "the front, from slightly above"),
)


@dataclass(frozen=True)
class GateSpec:
    base_id: int
    angles: tuple[int, ...]
    policy: str
    target_angles: tuple[int, ...] = ()


@dataclass(frozen=True)
class AngleVote:
    angle_idx: int
    label: str
    ab: tuple[int, int] | None
    ba: tuple[int, int] | None
    issues_ab: str = ""
    issues_ba: str = ""

    @property
    def valid(self) -> bool:
        return self.ab is not None and self.ba is not None

    @property
    def contradictory(self) -> bool:
        if self.ab is None or self.ba is None:
            return True
        diff_ab = self.ab[0] - self.ab[1]
        diff_ba = self.ba[1] - self.ba[0]
        return (diff_ab > 0 and diff_ba < 0) or (diff_ab < 0 and diff_ba > 0)

    @property
    def x(self) -> int:
        if self.ab is None or self.ba is None:
            return 10
        return self.ab[0] + self.ba[1]

    @property
    def y(self) -> int:
        if self.ab is None or self.ba is None:
            return 10
        return self.ab[1] + self.ba[0]

    @property
    def z(self) -> int:
        return self.x - self.y

    @property
    def strict_both_positive(self) -> bool:
        if self.ab is None or self.ba is None:
            return False
        return (self.ab[0] > self.ab[1]) and (self.ba[1] > self.ba[0])


@dataclass(frozen=True)
class GateEvidence:
    mode: str
    votes: tuple[AngleVote, ...]
    s1_verdict: str
    s1_reason: str
    kept: bool
    decision_reason: str
    survivor_penalties_x2: dict[int, int]
    open_issues: tuple[str, ...]


def clamp_penalty(val: object) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if type(val) is int:
        return val if 0 <= val <= 10 else None
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            return None
        ival = int(val)
        return ival if 0 <= ival <= 10 else None
    return None


def parse_penalty_reply(text: str | None) -> tuple[tuple[int, int] | None, str]:
    if not text:
        return None, ""
    raw = text.strip()
    candidates = [raw]
    start = raw.find("{")
    end = raw.rfind("}")
    if 0 <= start < end:
        sub = raw[start : end + 1]
        if sub not in candidates:
            candidates.append(sub)
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        p1 = clamp_penalty(obj.get("penalty_1"))
        p2 = clamp_penalty(obj.get("penalty_2"))
        if p1 is None or p2 is None:
            continue
        issues = str(obj.get("issues") or "").strip()
        if issues == "JSON_PARSE_FAILED":
            return None, ""
        return (p1, p2), issues[:260]
    return None, ""


def s1_aggregate_integer(votes: Sequence[AngleVote]) -> tuple[str, str]:
    consistent = [v for v in votes if not v.contradictory]
    n = len(consistent)
    if n == 0:
        return "draw", "draw_empty"
    sum_xy = sum(v.x + v.y for v in consistent)
    total_z = sum(v.z for v in consistent)
    pos = sum(1 for v in consistent if v.z > 0)
    neg = sum(1 for v in consistent if v.z < 0)
    if sum_xy >= 32 * n and abs(total_z) <= 3 * n:
        return "draw", "draw_both_bad"
    if 5 * abs(total_z) <= 7 * n:
        return "draw", "draw_band"
    if pos + neg >= 3 and 20 * abs(pos - neg) < 13 * (pos + neg):
        return "draw", "draw_split"
    return ("child", "win_child") if total_z > 0 else ("parent", "win_parent")


def accept_decision(
    votes: Sequence[AngleVote],
    policy: str,
    target_angles: tuple[int, ...] = (),
    *,
    verified_count_fix: bool = False,
) -> tuple[bool, str, str]:
    s1_verdict, _ = s1_aggregate_integer(votes)
    if not votes:
        return False, s1_verdict, "missing_vote"
    invalid_votes = [v for v in votes if not v.valid]
    allow_7of8_upgrade = (
        policy == "upgrade"
        and len(votes) == 4
        and len(invalid_votes) == 1
        and sum((v.ab is not None) + (v.ba is not None) for v in votes) == 7
        and (
            (invalid_votes[0].ab is not None and invalid_votes[0].ab[0] >= invalid_votes[0].ab[1])
            or (invalid_votes[0].ba is not None and invalid_votes[0].ba[1] >= invalid_votes[0].ba[0])
        )
    )
    if invalid_votes and not allow_7of8_upgrade:
        return False, s1_verdict, "missing_vote"

    by_idx = {v.angle_idx: v for v in votes}
    if len(by_idx) != len(votes) or any(idx not in (0, 1, 2, 3) for idx in by_idx):
        return False, s1_verdict, "duplicate_or_invalid_angle"
    if any(t_idx not in by_idx for t_idx in target_angles):
        return False, s1_verdict, "missing_target_angle"

    consistent = [v for v in votes if not v.contradictory]
    n = len(consistent)
    if n == 0:
        return False, s1_verdict, "all_contradictory"

    sum_xy = sum(v.x + v.y for v in consistent)
    if sum_xy >= 32 * n:
        return False, s1_verdict, "both_bad"

    total_z = sum(v.z for v in consistent)
    neg = sum(1 for v in consistent if v.z < 0)
    pos = sum(1 for v in consistent if v.z > 0)

    if policy == "early":
        if len(votes) < 2 or n < len(votes):
            return False, s1_verdict, "early_contradictory"
        if neg > 0:
            return False, s1_verdict, "early_angle_regression"
        if total_z > 0:
            return True, s1_verdict, "early_positive"
        if total_z == 0 and verified_count_fix:
            return True, s1_verdict, "early_verified_tie"
        return False, s1_verdict, "early_tie_keep_parent"

    if policy == "pose":
        if len(votes) != 4 or n < 4:
            return False, s1_verdict, "pose_contradictory"
        if neg > 0:
            return False, s1_verdict, "pose_angle_regression"
        if 2 * total_z < n:
            return False, s1_verdict, "pose_gain_below_threshold"
        below = by_idx.get(2)
        if below is None or not below.strict_both_positive:
            return False, s1_verdict, "pose_below_not_strict"
        return True, s1_verdict, "pose_accepted"

    if policy == "upgrade":
        if len(votes) != 4:
            return False, s1_verdict, "upgrade_incomplete_angles"
        if len(target_angles) != 2 or len(set(target_angles)) != 2:
            return False, s1_verdict, "upgrade_invalid_targets"
        if n < 3:
            return False, s1_verdict, "upgrade_too_many_contradictions"
        t_strongs: list[bool] = []
        t_ok: list[bool] = []
        for t_idx in target_angles:
            tv = by_idx.get(t_idx)
            if tv is None:
                return False, s1_verdict, "upgrade_target_contradictory"
            if not tv.valid and allow_7of8_upgrade:
                surv_nonneg = (tv.ab is not None and tv.ab[0] >= tv.ab[1]) or (tv.ba is not None and tv.ba[1] >= tv.ba[0])
                if not surv_nonneg:
                    return False, s1_verdict, "upgrade_target_contradictory"
                t_strongs.append(False)
                t_ok.append(True)
                continue
            if tv.contradictory or tv.ab is None or tv.ba is None:
                return False, s1_verdict, "upgrade_target_contradictory"
            tf = tv.ab[0] - tv.ab[1]
            tr = tv.ba[1] - tv.ba[0]
            is_str = tf > 0 and tr > 0
            is_neu = tf == 0 and tr == 0
            t_strongs.append(is_str)
            t_ok.append(is_str or is_neu)
        sum_f = sum((v.ab[0] - v.ab[1]) for v in consistent if v.ab is not None)
        sum_r = sum((v.ba[1] - v.ba[0]) for v in consistent if v.ba is not None)
        if 2 * total_z < n or sum_f <= 0 or sum_r <= 0:
            return False, s1_verdict, "upgrade_gain_below_threshold"
        if not (any(t_strongs) and all(t_ok)):
            return False, s1_verdict, "upgrade_weak_target"
        if neg > 0:
            if n != 4 or neg != 1 or not all(t_strongs):
                return False, s1_verdict, "upgrade_angle_regression"
            neg_v = next(v for v in consistent if v.z < 0)
            if neg_v.angle_idx in target_angles or neg_v.z < -2:
                return False, s1_verdict, "upgrade_angle_regression"
        return True, s1_verdict, "upgrade_accepted"

    if policy != "astra":
        return False, s1_verdict, "unknown_policy"

    if len(votes) != 4:
        return False, s1_verdict, "astra_incomplete_angles"
    if n < 3:
        return False, s1_verdict, "astra_too_many_contradictions"
    for t_idx in target_angles:
        tv = by_idx.get(t_idx)
        if tv is None or tv.contradictory:
            return False, s1_verdict, "astra_target_contradictory"
    if neg > 0:
        return False, s1_verdict, "astra_angle_regression"
    if 2 * total_z < n:
        return False, s1_verdict, "astra_gain_below_threshold"
    strong_angle = any(v.strict_both_positive for v in consistent)
    if not (strong_angle or pos >= 2):
        return False, s1_verdict, "astra_weak_signal"
    return True, s1_verdict, "astra_accepted"


def _extract_attributed_issue(raw: str, survivor_num: int) -> str:
    clean = " ".join(raw.split()).strip()
    if not clean:
        return ""
    other_num = 3 - survivor_num
    surv_tag = f"model {survivor_num}"
    other_tag = f"model {other_num}"
    praise = ("more faithful", "is closer", "better match", "better matches", "slightly more faithful")
    parts = [seg.strip() for seg in clean.replace(";", ".").split(".") if seg.strip()]
    chosen: list[str] = []
    for seg in parts:
        low = seg.casefold()
        has_surv = surv_tag in low
        has_other = other_tag in low
        has_shared = any(w in low for w in ("both ", "both models", "both renders", "both capture", "neither "))
        if has_other and not has_surv and not has_shared:
            continue
        if has_surv and not has_other and any(p in low for p in praise) and "but " not in low and "though " not in low:
            continue
        if has_surv or has_shared or (not has_other):
            chosen.append(seg)
    out = ". ".join(chosen).strip()
    if out and not out.endswith("."):
        out += "."
    return out


def survivor_penalties_and_issues(
    votes: Sequence[AngleVote],
    kept: bool,
    prev_penalties: dict[int, int] | None = None,
) -> tuple[dict[int, int], tuple[str, ...]]:
    penalties = dict(prev_penalties or {})
    for v in votes:
        if v.valid:
            penalties[v.angle_idx] = v.y if kept else v.x
    ranked = sorted(
        (v for v in votes if v.valid),
        key=lambda v: (-(v.y if kept else v.x), v.angle_idx),
    )
    issues: list[str] = []
    seen: set[str] = set()
    for v in ranked:
        if v.contradictory:
            continue
        pen_x2 = v.y if kept else v.x
        if pen_x2 <= 2:
            continue
        ordered_notes = (
            ((v.issues_ba, 1), (v.issues_ab, 2))
            if kept
            else ((v.issues_ab, 1), (v.issues_ba, 2))
        )
        for raw, surv_num in ordered_notes:
            attr = _extract_attributed_issue(raw, surv_num)
            if not attr:
                continue
            tag = f"[{v.label}, pen={pen_x2 / 2:.1f}] {attr[:120]}"
            key = attr[:96].casefold()
            if key in seen:
                continue
            seen.add(key)
            issues.append(tag)
            break
        if len(issues) >= 2:
            break
    return penalties, tuple(issues)


def pick_worst_two_angles(
    penalties_x2: dict[int, int],
    default: tuple[int, int] = (0, 2),
    *,
    contradictory: frozenset[int] | set[int] = frozenset(),
    prior_pair: tuple[int, int] | None = None,
) -> tuple[int, int]:
    if len(penalties_x2) < 2:
        return default
    prior = set(prior_pair) if prior_pair is not None else set()
    ordered = sorted(
        range(4),
        key=lambda idx: (idx in contradictory, -penalties_x2.get(idx, -1), idx in prior, idx),
    )
    a, b = ordered[0], ordered[1]
    return (a, b) if a < b else (b, a)


DispatchResult = Sequence[str | None] | Mapping[int, str | None]


class Selector(Protocol):
    mode: str

    def quote_votes(self, spec: GateSpec, per_vote_credits: int) -> tuple[int, int, int]: ...

    def evaluate(
        self,
        parent_shots: Sequence[bytes],
        child_shots: Sequence[bytes],
        spec: GateSpec,
        dispatch_fn: Callable[[list[tuple[int, int, bytes, bytes, str]]], DispatchResult],
        *,
        verified_count_fix: bool = False,
        prev_penalties: dict[int, int] | None = None,
    ) -> GateEvidence: ...


class PairwiseSolSelector:
    mode = "pairwise_sol"

    def quote_votes(self, spec: GateSpec, per_vote_credits: int) -> tuple[int, int, int]:
        n_calls = 2 * len(spec.angles)
        return (n_calls * per_vote_credits, n_calls, 0)

    def evaluate(
        self,
        parent_shots: Sequence[bytes],
        child_shots: Sequence[bytes],
        spec: GateSpec,
        dispatch_fn: Callable[[list[tuple[int, int, bytes, bytes, str]]], DispatchResult],
        *,
        verified_count_fix: bool = False,
        prev_penalties: dict[int, int] | None = None,
    ) -> GateEvidence:
        if len(parent_shots) < 4 or len(child_shots) < 4:
            return GateEvidence(
                mode=self.mode,
                votes=(),
                s1_verdict="draw",
                s1_reason="missing_shots",
                kept=False,
                decision_reason="missing_shots",
                survivor_penalties_x2=dict(prev_penalties or {}),
                open_issues=(),
            )
        if not spec.angles or len(set(spec.angles)) != len(spec.angles) or any(a not in (0, 1, 2, 3) for a in spec.angles):
            return GateEvidence(
                mode=self.mode,
                votes=(),
                s1_verdict="draw",
                s1_reason="invalid_spec_angles",
                kept=False,
                decision_reason="invalid_spec_angles",
                survivor_penalties_x2=dict(prev_penalties or {}),
                open_issues=(),
            )
        if any(t not in spec.angles for t in spec.target_angles):
            return GateEvidence(
                mode=self.mode,
                votes=(),
                s1_verdict="draw",
                s1_reason="missing_target_angle",
                kept=False,
                decision_reason="missing_target_angle",
                survivor_penalties_x2=dict(prev_penalties or {}),
                open_issues=(),
            )

        jobs: list[tuple[int, int, bytes, bytes, str]] = []
        for angle_idx in spec.angles:
            _, _, _, desc = S1_ANGLES[angle_idx]
            req_ab = spec.base_id + 10 + 2 * angle_idx
            req_ba = req_ab + 1
            jobs.append((req_ab, angle_idx, parent_shots[angle_idx], child_shots[angle_idx], desc))
            jobs.append((req_ba, angle_idx, child_shots[angle_idx], parent_shots[angle_idx], desc))

        raw_replies = dispatch_fn(jobs)
        if isinstance(raw_replies, Mapping):
            replies = [raw_replies.get(job[0]) for job in jobs]
        else:
            replies = list(raw_replies)

        votes: list[AngleVote] = []
        for pos, angle_idx in enumerate(spec.angles):
            _, _, label, _ = S1_ANGLES[angle_idx]
            ab_text = replies[2 * pos] if 2 * pos < len(replies) else None
            ba_text = replies[2 * pos + 1] if 2 * pos + 1 < len(replies) else None
            ab_pair, ab_iss = parse_penalty_reply(ab_text)
            ba_pair, ba_iss = parse_penalty_reply(ba_text)
            votes.append(
                AngleVote(
                    angle_idx=angle_idx,
                    label=label,
                    ab=ab_pair,
                    ba=ba_pair,
                    issues_ab=ab_iss,
                    issues_ba=ba_iss,
                )
            )

        kept, s1_verdict, reason = accept_decision(
            votes,
            spec.policy,
            spec.target_angles,
            verified_count_fix=verified_count_fix,
        )
        penalties, open_issues = survivor_penalties_and_issues(votes, kept, prev_penalties)
        return GateEvidence(
            mode=self.mode,
            votes=tuple(votes),
            s1_verdict=s1_verdict,
            s1_reason=s1_aggregate_integer(votes)[1],
            kept=kept,
            decision_reason=reason,
            survivor_penalties_x2=penalties,
            open_issues=open_issues,
        )
