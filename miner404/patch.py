from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import difflib
import hashlib
import re
from typing import Any

from . import codefix, powfix

_BLOCK = re.compile(r"^<{5,9} ?SEARCH[ \t]*\n(.*?)^={5,9}[ \t]*\n(.*?)^>{5,9} ?REPLACE[ \t]*$", re.S | re.M)
_RAW_ANY_MARKER_RE = re.compile(r"^[ \t]*(?:<{5,9}(?:[ \t]*SEARCH)?|={5,9}|>{5,9}(?:[ \t]*REPLACE)?)[ \t]*$", re.M)
_NO_CHANGE_EXACT_RE = re.compile(r"^(?:NO_CHANGE|\{\s*\"status\"\s*:\s*\"NO_CHANGE\"\s*\})$")
_BUILDER_HDR_RE = re.compile(
    r"^[ \t]*(?:function[ \t]+(build[A-Z][A-Za-z0-9_$]*)[ \t]*\([^(){}\n]*\)"
    r"|const[ \t]+(build[A-Z][A-Za-z0-9_$]*)[ \t]*=[ \t]*\([^(){}\n]*\)[ \t]*=>)[ \t]*\{[ \t]*$"
)
_BUILDER_CLOSE_RE = re.compile(r"^[ \t]*\};?[ \t]*$")
_OMITTED_LINE_RE = re.compile(r"\[omitted L\d+\.\.L\d+\]|\.\.\. unchanged lines")

MAX_MEMORY_UTF8_BYTES = 1_237

_MUTATION_OPS = frozenset(("=", "+=", "-=", "*=", "/=", "%=", "**=", "<<=", ">>=", ">>>=", "&=", "|=", "^=", "&&=", "||=", "??=", "++", "--"))
_DECLARE_WORDS = frozenset(("const", "let", "var", "function", "class"))


@dataclass
class PatchResult:
    code: str | None
    applied: int = 0
    skipped: list[str] = field(default_factory=list)
    full: bool = False
    no_change: bool = False
    changed_lines: int = 0
    reject_reason: str = ""


@dataclass(frozen=True)
class HistoryEntry:
    stage_index: int
    kind: str
    insertion_index: int
    text: str

    def render_line(self) -> str:
        if self.text.startswith("\n"):
            return self.text
        if self.text.startswith("- "):
            return "\n" + self.text
        return f"\n- {self.kind}: {self.text}"


@dataclass(frozen=True)
class PackedEditPrompt:
    instructions: str
    content: list[dict[str, Any]]
    displayed_source: str
    excluded_spans: tuple[tuple[int, int], ...]
    estimated_tokens: int
    wire_bytes: int
    estimate_trace: tuple[int, ...]


def blocks(reply: str) -> list[tuple[str, str]]:
    return [(s, r) for s, r in _BLOCK.findall(reply or "")]


def count_changed_lines(old: str, new: str) -> int:
    old_lines = old.splitlines()
    new_lines = new.splitlines()
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    changed = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            changed += max(i2 - i1, j2 - j1)
    return changed


def _split_block_lines(chunk: str) -> list[str]:
    if chunk == "":
        return []
    body = chunk[:-1] if chunk.endswith("\n") else chunk
    return body.split("\n")


def _decode_js_string_token(raw_tok: str) -> str:
    if len(raw_tok) >= 2 and raw_tok[0] in ("'", '"', "`") and raw_tok[-1] == raw_tok[0]:
        return raw_tok[1:-1]
    if raw_tok.startswith("`") and raw_tok.endswith("${"):
        return raw_tok[1:-2]
    return raw_tok


def _extract_lock_bindings(
    src: str,
    literals: Sequence[str],
) -> tuple[dict[str, int], dict[str, int], set[tuple[str, str]]] | None:
    active = [lit for lit in literals if lit]
    if not active:
        return {}, {}, set()
    toks = powfix._tokens(src)
    if toks is None:
        return None
    exact_counts = {lit: 0 for lit in active}
    sub_counts = {lit: 0 for lit in active}
    owned_exact: set[tuple[str, str]] = set()
    for idx, (kind, s, e) in enumerate(toks):
        if kind not in ("str", "tmpl", "tmplh"):
            continue
        val = _decode_js_string_token(src[s:e])
        owner = ""
        if idx >= 2 and toks[idx - 1][0] == "p" and src[toks[idx - 1][1] : toks[idx - 1][2]] in ("=", ":"):
            if toks[idx - 2][0] == "word":
                owner = src[toks[idx - 2][1] : toks[idx - 2][2]]
        for lit in active:
            if val == lit:
                exact_counts[lit] += 1
                if owner:
                    owned_exact.add((owner, val))
            if lit in val:
                sub_counts[lit] += 1
                if owner and val == lit:
                    owned_exact.add((owner, val))
    return exact_counts, sub_counts, owned_exact


def verify_locked_literals(base_src: str, candidate_src: str, locked_literals: Sequence[str]) -> tuple[bool, str]:
    active = [lit for lit in locked_literals if lit]
    if not active:
        return True, ""
    base_info = _extract_lock_bindings(base_src, active)
    cand_info = _extract_lock_bindings(candidate_src, active)
    if cand_info is None:
        return False, "unparseable_candidate_tokens"
    if base_info is None:
        return False, "unparseable_base_tokens"
    base_exact, base_sub, base_owned = base_info
    cand_exact, cand_sub, cand_owned = cand_info
    for lit in active:
        if base_exact.get(lit, 0) > 0 and cand_exact.get(lit, 0) < base_exact[lit]:
            return False, f"dropped_exact_locked_literal:{lit[:24]}"
        if base_sub.get(lit, 0) > 0 and cand_sub.get(lit, 0) < base_sub[lit]:
            return False, f"dropped_locked_literal:{lit[:24]}"
    for owner, exact_val in base_owned:
        if (owner, exact_val) not in cand_owned:
            return False, f"mutated_locked_owner:{owner}:{exact_val[:24]}"
    return True, ""


ANCHOR_MARK = "<<< SKIP >>>"
_ANCHOR_ALNUM_RE = re.compile(r"[a-zA-Z0-9]")


def _locate_anchor_end(
    base_lines: list[str],
    rows: list[str],
    excluded_spans: Sequence[tuple[int, int]] = (),
) -> tuple[int, int] | None:
    if not 1 <= len(rows) <= 4:
        return None
    if len(_ANCHOR_ALNUM_RE.findall("".join(rows))) < 4:
        return None
    return _locate_exact_span(base_lines, "\n".join(rows) + "\n", excluded_spans=excluded_spans)[0]


def _materialize_anchor_search(
    base_lines: list[str],
    short_search: str,
    excluded_spans: Sequence[tuple[int, int]] = (),
) -> str:
    parts = _split_block_lines(short_search)
    if parts.count(ANCHOR_MARK) != 1:
        raise ValueError("anchor syntax")
    idx = parts.index(ANCHOR_MARK)
    a = _locate_anchor_end(base_lines, parts[:idx], excluded_spans)
    b = _locate_anchor_end(base_lines, parts[idx + 1 :], excluded_spans)
    if not a or not b or b[0] - a[1] < 3 or b[1] - a[0] > 680:
        raise ValueError("anchor range")
    exact = "\n".join(base_lines[a[0] : b[1]]) + "\n"
    if _locate_exact_span(base_lines, exact, excluded_spans=excluded_spans)[0] != (a[0], b[1]):
        raise ValueError("excluded")
    if _RAW_ANY_MARKER_RE.search(exact) or "<<< SKIP" in exact:
        raise ValueError("embedded marker")
    return exact


def expand_anchor_blocks(
    parent: str,
    reply: str,
    *,
    excluded_spans: Sequence[tuple[int, int]] = (),
    max_blocks: int = 24,
) -> str:
    if ANCHOR_MARK not in reply and "<<< SKIP" not in reply:
        return reply
    if "<<< SKIP" in parent or len(reply) > 500_000 or "\r" in reply or ANCHOR_MARK not in reply:
        raise ValueError("anchor collision")
    matches = list(_BLOCK.finditer(reply))
    if not 1 <= len(matches) <= max_blocks or len(_RAW_ANY_MARKER_RE.findall(reply)) != 3 * len(matches):
        raise ValueError("incomplete")
    base_lines = _split_block_lines(parent.replace("\r\n", "\n"))
    expanded_count = 0
    for blk in reversed(matches):
        if ANCHOR_MARK not in blk.group(1):
            continue
        full = _materialize_anchor_search(base_lines, blk.group(1), excluded_spans)
        reply = reply[: blk.start(1)] + full + reply[blk.end(1) :]
        expanded_count += 1
    if "<<< SKIP" in reply or expanded_count == 0:
        raise ValueError("misplaced marker")
    return reply


def _locate_exact_span(
    base_lines: list[str],
    search: str,
    excluded_spans: Sequence[tuple[int, int]] = (),
) -> tuple[tuple[int, int] | None, str]:
    if not search or not search.strip():
        return None, "empty SEARCH"
    if _OMITTED_LINE_RE.search(search):
        return None, "elided marker in SEARCH"
    want_exact = _split_block_lines(search)
    m_len = len(want_exact)
    if m_len == 0 or m_len > len(base_lines):
        return None, "SEARCH longer than module"
    exact_hits = [i for i in range(len(base_lines) - m_len + 1) if base_lines[i : i + m_len] == want_exact]
    if not exact_hits:
        return None, "SEARCH not found"
    if len(exact_hits) > 1:
        return None, f"SEARCH found {len(exact_hits)} times"
    s0, s1 = exact_hits[0], exact_hits[0] + m_len
    for ex0, ex1 in excluded_spans:
        if max(s0, ex0) < min(s1, ex1):
            return None, f"SEARCH overlaps omitted lines L{ex0 + 1}..L{ex1}"
    return (s0, s1), ""


def _validate_non_block_prose(
    text: str,
    matches: list[re.Match[str]],
    *,
    max_bullets: int,
    max_bullet_words: int,
) -> str:
    lead = text[: matches[0].start()].strip()
    if lead:
        if "```" in lead:
            return "code_fence_in_leading_bullets"
        lines = [ln.strip() for ln in lead.split("\n") if ln.strip()]
        if len(lines) > max_bullets:
            return f"too_many_bullets:{len(lines)}>{max_bullets}"
        if any(not ln.startswith(("-", "*", "•")) for ln in lines):
            return "non_bullet_leading_prose"
        words = sum(len(ln.lstrip("-*• \t").split()) for ln in lines)
        if words > max_bullet_words:
            return f"bullet_words_exceeded:{words}>{max_bullet_words}"
    for idx in range(len(matches) - 1):
        mid = text[matches[idx].end() : matches[idx + 1].start()]
        if mid.strip():
            return "stray_prose_between_blocks"
    tail = text[matches[-1].end() :]
    if tail.strip():
        return "stray_prose_after_blocks"
    return ""


def apply_atomic(
    code: str,
    reply: str,
    *,
    allow_full: bool = False,
    extract_full: Callable[[str], str | None] | None = None,
    max_blocks: int = 3,
    max_changed_lines: int = 80,
    max_bullets: int = 3,
    max_bullet_words: int = 80,
    locked_literals: Sequence[str] = (),
    seen_digests: set[str] | None = None,
    expected_parent_digest: str | None = None,
    excluded_spans: Sequence[tuple[int, int]] = (),
) -> PatchResult:
    norm_base = (code or "").replace("\r\n", "\n")
    if expected_parent_digest is not None:
        cur_dig = hashlib.sha256(norm_base.encode("utf-8")).hexdigest()
        if cur_dig != expected_parent_digest:
            return PatchResult(code=None, reject_reason="stale_parent_digest")

    raw_text = (reply or "").replace("\r\n", "\n")
    text = raw_text.strip()
    if not text:
        return PatchResult(code=None, reject_reason="empty_reply")

    all_markers = _RAW_ANY_MARKER_RE.findall(text)
    matches = list(_BLOCK.finditer(text))
    if len(all_markers) != 3 * len(matches):
        return PatchResult(code=None, skipped=["dangling_patch_marker"], reject_reason="dangling_patch_marker")

    if "<<< SKIP" in text:
        eff_max_blocks = max_blocks if max_blocks > 0 else 24
        try:
            text = expand_anchor_blocks(
                norm_base,
                text,
                excluded_spans=excluded_spans,
                max_blocks=eff_max_blocks,
            )
        except ValueError:
            return PatchResult(code=None, skipped=["invalid_anchors"], reject_reason="invalid_anchors")
        all_markers = _RAW_ANY_MARKER_RE.findall(text)
        matches = list(_BLOCK.finditer(text))
        if len(all_markers) != 3 * len(matches):
            return PatchResult(code=None, skipped=["invalid_anchors"], reject_reason="invalid_anchors")

    if not matches:
        if _NO_CHANGE_EXACT_RE.fullmatch(text):
            return PatchResult(code=None, no_change=True, reject_reason="no_change")
        if allow_full and extract_full is not None:
            full = extract_full(text)
            if full is not None:
                norm_full = full.replace("\r\n", "\n")
                if norm_full == norm_base:
                    return PatchResult(code=None, no_change=True, reject_reason="identical_to_parent")
                ok_lock, lock_why = verify_locked_literals(norm_base, norm_full, locked_literals)
                if not ok_lock:
                    return PatchResult(code=None, reject_reason=lock_why)
                dig = hashlib.sha256(norm_full.encode("utf-8")).hexdigest()
                if seen_digests is not None and dig in seen_digests:
                    return PatchResult(code=None, reject_reason="cycle_seen_digest")
                return PatchResult(
                    code=norm_full,
                    applied=1,
                    full=True,
                    changed_lines=count_changed_lines(norm_base, norm_full),
                )
        return PatchResult(code=None, skipped=["no blocks"], reject_reason="full_or_missing_blocks_rejected")

    if "NO_CHANGE" in text[: matches[0].start()] or "NO_CHANGE" in text[matches[-1].end() :]:
        return PatchResult(code=None, reject_reason="mixed_no_change_and_blocks")

    prose_err = _validate_non_block_prose(
        text,
        matches,
        max_bullets=max_bullets,
        max_bullet_words=max_bullet_words,
    )
    if prose_err:
        return PatchResult(code=None, reject_reason=prose_err)

    if len(matches) > max_blocks:
        return PatchResult(
            code=None,
            skipped=[f"too many blocks: {len(matches)} > {max_blocks}"],
            reject_reason="too_many_blocks",
        )

    has_trailing_nl = norm_base.endswith("\n")
    base_lines = norm_base[:-1].split("\n") if has_trailing_nl else norm_base.split("\n")

    located: list[tuple[int, int, list[str]]] = []
    for match in matches:
        search, replace = match.group(1), match.group(2)
        span, why = _locate_exact_span(base_lines, search, excluded_spans=excluded_spans)
        if span is None:
            return PatchResult(code=None, applied=0, skipped=[why], reject_reason=f"atomic_mismatch:{why}")
        rep_lines = _split_block_lines(replace)
        located.append((span[0], span[1], rep_lines))

    ordered = sorted(located, key=lambda item: (item[0], item[1]))
    for idx in range(len(ordered) - 1):
        if ordered[idx][1] > ordered[idx + 1][0]:
            return PatchResult(code=None, applied=0, skipped=["overlapping_spans"], reject_reason="overlapping_spans")

    out_lines = list(base_lines)
    for start_i, end_i, rep_lines in reversed(ordered):
        out_lines[start_i:end_i] = rep_lines
    out = "\n".join(out_lines) + ("\n" if has_trailing_nl else "")

    if out == norm_base:
        return PatchResult(code=None, no_change=True, reject_reason="zero_effective_diff")

    changed = count_changed_lines(norm_base, out)
    if max_changed_lines > 0 and changed > max_changed_lines:
        return PatchResult(
            code=None,
            changed_lines=changed,
            reject_reason=f"changed_lines_exceeded:{changed}>{max_changed_lines}",
        )

    ok_lock, lock_why = verify_locked_literals(norm_base, out, locked_literals)
    if not ok_lock:
        return PatchResult(code=None, changed_lines=changed, reject_reason=lock_why)

    dig = hashlib.sha256(out.encode("utf-8")).hexdigest()
    if seen_digests is not None and dig in seen_digests:
        return PatchResult(code=None, changed_lines=changed, reject_reason="cycle_seen_digest")

    return PatchResult(code=out, applied=len(matches), changed_lines=changed)


def apply(code: str, reply: str, extract_full: Callable[[str], str | None] | None) -> PatchResult:
    return apply_atomic(
        code,
        reply,
        allow_full=extract_full is not None,
        extract_full=extract_full,
        max_blocks=6,
        max_changed_lines=0,
        max_bullets=6,
        max_bullet_words=200,
    )


def summarize_diff(old: str, new: str, max_items: int = 3) -> str:
    old_lines = old.splitlines()
    new_lines = new.splitlines()
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        sample = ""
        for ln in new_lines[j1:j2] if j2 > j1 else old_lines[i1:i2]:
            s = ln.strip()
            if s:
                sample = s[:72]
                break
        parts.append(f"L{i1 + 1}({tag}:{max(i2 - i1, j2 - j1)}ln {sample})")
        if len(parts) >= max_items:
            break
    return "; ".join(parts) if parts else "minor edit"


def serialize_branch_memory(
    protected_prefix: str,
    entries: Sequence[HistoryEntry],
    *,
    max_utf8_bytes: int = MAX_MEMORY_UTF8_BYTES,
) -> tuple[str, list[HistoryEntry]] | None:
    kept = list(entries)
    if not protected_prefix and not kept:
        return "", []
    header = protected_prefix or "\n\nBranch edit memory:"

    def render(cur: Sequence[HistoryEntry]) -> str:
        if not protected_prefix and not cur:
            return ""
        return header + "".join(e.render_line() for e in cur)

    if len(header.encode("utf-8")) > max_utf8_bytes:
        return None

    eviction_order = sorted(
        kept,
        key=lambda e: (e.stage_index, 0 if e.kind == "DONE" else 1, e.insertion_index),
    )
    while kept and len(render(kept).encode("utf-8")) > max_utf8_bytes:
        oldest = eviction_order.pop(0)
        kept.remove(oldest)

    out = render(kept)
    if len(out.encode("utf-8")) > max_utf8_bytes:
        return None
    return out, kept


def build_protected_memory_prefix(
    *,
    locked_texts: Sequence[str] = (),
    locked_counts: Sequence[str] = (),
    open_issues: Sequence[str] = (),
    max_utf8_bytes: int = 860,
) -> str:
    header = "\n\nBranch edit memory:\n"
    keep_texts = [f'text "{t[:40]}"' for t in locked_texts[:6] if t]
    keep_counts = [c[:32] for c in locked_counts[:5] if c]
    keep_line = ""
    if keep_texts or keep_counts:
        keep_items = [*keep_texts]
        for c_item in keep_counts:
            trial = "- KEEP (verified, never delete or alter): " + "; ".join([*keep_items, c_item])
            if len((header + trial).encode("utf-8")) <= max_utf8_bytes:
                keep_items.append(c_item)
        keep_line = "- KEEP (verified, never delete or alter): " + "; ".join(keep_items)

    open_kept: list[str] = []
    for iss in open_issues[:2]:
        trimmed = iss[:160]
        cand_open = "- OPEN (highest-penalty views on current module): " + " | ".join([*open_kept, trimmed])
        lines_try = [ln for ln in (keep_line, cand_open) if ln]
        if len((header + "\n".join(lines_try)).encode("utf-8")) <= max_utf8_bytes:
            open_kept.append(trimmed)

    lines: list[str] = []
    if keep_line:
        lines.append(keep_line)
    if open_kept:
        lines.append("- OPEN (highest-penalty views on current module): " + " | ".join(open_kept))
    if not lines:
        return ""
    return header + "\n".join(lines)


def format_branch_memory(
    *,
    locked_texts: Sequence[str] = (),
    locked_counts: Sequence[str] = (),
    done_records: Sequence[str] = (),
    avoid_records: Sequence[str] = (),
    open_issues: Sequence[str] = (),
    max_utf8_bytes: int = MAX_MEMORY_UTF8_BYTES,
) -> str:
    prefix = build_protected_memory_prefix(
        locked_texts=locked_texts,
        locked_counts=locked_counts,
        open_issues=open_issues,
    )
    entries: list[HistoryEntry] = []
    for idx, rec in enumerate(done_records[-3:]):
        entries.append(HistoryEntry(stage_index=idx, kind="DONE", insertion_index=idx, text=rec))
    base = len(entries)
    for idx, rec in enumerate(avoid_records[-2:]):
        entries.append(HistoryEntry(stage_index=base + idx, kind="AVOID", insertion_index=base + idx, text=rec))
    res = serialize_branch_memory(prefix, entries, max_utf8_bytes=max_utf8_bytes)
    if res is None:
        return ""
    return res[0]


@dataclass(frozen=True)
class _BuilderSpan:
    name: str
    hdr_line: int
    close_line: int
    open_tok: int
    close_tok: int
    net_saving_bytes: int


def _line_index_at(line_starts: list[int], offset: int) -> int:
    lo, hi = 0, len(line_starts) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if line_starts[mid] <= offset:
            lo = mid + 1
        else:
            hi = mid - 1
    return max(0, hi)


def discover_removable_builders(
    raw: str,
    *,
    target_builder: str,
    locked_literals: Sequence[str] = (),
) -> list[_BuilderSpan]:
    if not raw or not target_builder:
        return []
    toks = powfix._tokens(raw)
    if toks is None:
        return []
    partners = codefix._partners(raw, toks)
    if partners is None:
        return []

    def tok_text(idx: int) -> str:
        return raw[toks[idx][1] : toks[idx][2]]

    gen_opens: list[int] = []
    for k in range(len(toks) - 7):
        if (
            toks[k][0] == "word"
            and tok_text(k) == "export"
            and toks[k + 1][0] == "word"
            and tok_text(k + 1) == "default"
            and toks[k + 2][0] == "word"
            and tok_text(k + 2) == "function"
            and toks[k + 3][0] == "word"
            and tok_text(k + 3) == "generate"
            and toks[k + 4][0] == "p"
            and tok_text(k + 4) == "("
            and toks[k + 5][0] == "word"
            and tok_text(k + 5) == "THREE"
            and toks[k + 6][0] == "p"
            and tok_text(k + 6) == ")"
            and toks[k + 7][0] == "p"
            and tok_text(k + 7) == "{"
            and codefix._enclosing(raw, toks, k, partners) is None
        ):
            gen_opens.append(k + 7)
    if len(gen_opens) != 1:
        return []

    gen_open = gen_opens[0]
    gen_close = partners.get(gen_open)
    if gen_close is None:
        return []

    has_trailing_nl = raw.endswith("\n")
    lines = raw[:-1].split("\n") if has_trailing_nl else raw.split("\n")
    line_starts: list[int] = []
    pos = 0
    for ln in lines:
        line_starts.append(pos)
        pos += len(ln) + 1

    tok_at_end_of_line: dict[int, int] = {}
    tok_on_close_line: dict[int, int] = {}
    for k in range(gen_open + 1, gen_close):
        if toks[k][0] != "p":
            continue
        txt = tok_text(k)
        ln_idx = _line_index_at(line_starts, toks[k][1])
        if txt == "{":
            line_end = line_starts[ln_idx] + len(lines[ln_idx])
            if raw[toks[k][2] : line_end].strip(" \t") == "":
                tok_at_end_of_line[ln_idx] = k
        elif txt == "}":
            tok_on_close_line.setdefault(ln_idx, k)

    builders: dict[str, _BuilderSpan] = {}
    seen_names: set[str] = set()
    ln_idx = _line_index_at(line_starts, toks[gen_open][1]) + 1
    gen_close_line = _line_index_at(line_starts, toks[gen_close][1])

    while ln_idx < gen_close_line:
        m = _BUILDER_HDR_RE.match(lines[ln_idx])
        if not m:
            ln_idx += 1
            continue
        bname = m.group(1) or m.group(2) or ""
        open_k = tok_at_end_of_line.get(ln_idx)
        if not bname or open_k is None or codefix._enclosing(raw, toks, open_k, partners) != gen_open:
            ln_idx += 1
            continue
        close_k = partners.get(open_k)
        if close_k is None:
            return []
        close_ln = _line_index_at(line_starts, toks[close_k][1])
        if close_ln <= ln_idx + 1 or not _BUILDER_CLOSE_RE.match(lines[close_ln]):
            ln_idx = max(ln_idx + 1, close_ln + 1)
            continue
        if tok_on_close_line.get(close_ln) != close_k:
            ln_idx = max(ln_idx + 1, close_ln + 1)
            continue
        if bname in seen_names:
            return []
        seen_names.add(bname)
        removed_bytes = sum(len(lines[r].encode("utf-8")) + 1 for r in range(ln_idx + 1, close_ln))
        header_bytes = len(f"[omitted L{ln_idx + 2}..L{close_ln}]\n".encode("utf-8"))
        builders[bname] = _BuilderSpan(
            name=bname,
            hdr_line=ln_idx,
            close_line=close_ln,
            open_tok=open_k,
            close_tok=close_k,
            net_saving_bytes=removed_bytes - header_bytes,
        )
        ln_idx = close_ln + 1

    if target_builder not in builders:
        return []

    builder_names = set(builders)
    callees: dict[str, set[str]] = {b: set() for b in builder_names}
    unsafe: set[str] = set()
    active_locks = [lit for lit in locked_literals if lit]

    for bname, bspan in builders.items():
        local_decls: set[str] = set()
        for k in range(bspan.open_tok + 1, bspan.close_tok):
            kind, s, e = toks[k]
            t = raw[s:e]
            if kind == "word" and k > bspan.open_tok + 1 and toks[k - 1][0] == "word" and tok_text(k - 1) in _DECLARE_WORDS:
                local_decls.add(t)
            if kind in ("str", "tmpl", "tmplh"):
                val = _decode_js_string_token(t)
                if any(lit in val for lit in active_locks):
                    unsafe.add(bname)
            if kind == "word" and t in builder_names and t != bname:
                callees[bname].add(t)
            if kind == "word" and t in ("eval", "Function", "arguments"):
                unsafe.add(bname)
            if kind == "word" and t in ("mat", "paint", "tex") and k >= 2 and tok_text(k - 1) == "." and tok_text(k - 2) == "F":
                if k >= 4 and tok_text(k - 3) == "=" and toks[k - 4][0] == "word" and tok_text(k - 4) not in local_decls:
                    unsafe.add(bname)
        for k in range(bspan.open_tok + 1, bspan.close_tok):
            kind, s, e = toks[k]
            t = raw[s:e]
            if kind == "p" and t in _MUTATION_OPS:
                if t in ("++", "--"):
                    adj = k - 1 if (k > bspan.open_tok + 1 and toks[k - 1][0] == "word") else (k + 1 if k + 1 < bspan.close_tok else -1)
                    if adj >= 0 and toks[adj][0] == "word":
                        prev_dot = adj > 0 and tok_text(adj - 1) in (".", "?.")
                        if not prev_dot and tok_text(adj) not in local_decls:
                            unsafe.add(bname)
                elif k > bspan.open_tok + 1 and toks[k - 1][0] == "word":
                    prev_dot = k >= 2 and tok_text(k - 2) in (".", "?.")
                    is_decl = t == "=" and k >= 2 and toks[k - 2][0] == "word" and tok_text(k - 2) in _DECLARE_WORDS
                    if not prev_dot and not is_decl and tok_text(k - 1) not in local_decls:
                        unsafe.add(bname)

    in_any_builder: set[int] = set()
    for bspan in builders.values():
        in_any_builder.update(range(bspan.open_tok, bspan.close_tok + 1))

    for k in range(gen_open + 1, gen_close):
        if k in in_any_builder:
            continue
        if toks[k][0] == "word" and tok_text(k) in builder_names:
            bref = tok_text(k)
            is_plain_call = (k + 1 < gen_close and toks[k + 1][0] == "p" and tok_text(k + 1) == "(")
            is_decl_name = (k > 0 and toks[k - 1][0] == "word" and tok_text(k - 1) in ("function", "const"))
            if not (is_plain_call or is_decl_name):
                unsafe.add(bref)

    protected: set[str] = {target_builder}
    queue = [target_builder]
    while queue:
        cur = queue.pop()
        for nxt in callees.get(cur, ()):
            if nxt not in protected:
                protected.add(nxt)
                queue.append(nxt)
        for caller, cset in callees.items():
            if cur in cset and caller not in protected:
                protected.add(caller)
                queue.append(caller)

    removable = [
        bspan
        for bname, bspan in builders.items()
        if bname not in protected and bname not in unsafe and bspan.net_saving_bytes > 0
    ]
    removable.sort(key=lambda b: (-b.net_saving_bytes, b.hdr_line, b.name))
    return removable


def render_source_with_omissions(raw: str, excluded_spans: Sequence[tuple[int, int]]) -> str:
    if not excluded_spans:
        return raw
    has_trailing_nl = raw.endswith("\n")
    lines = raw[:-1].split("\n") if has_trailing_nl else raw.split("\n")
    ordered = sorted(excluded_spans)
    by_start = {a: b for a, b in ordered}
    out_lines: list[str] = []
    idx = 0
    n = len(lines)
    while idx < n:
        end = by_start.get(idx)
        if end is not None:
            out_lines.append(f"[omitted L{idx + 1}..L{end}]")
            idx = end
        else:
            out_lines.append(lines[idx])
            idx += 1
    return "\n".join(out_lines) + ("\n" if has_trailing_nl else "")


def pack_edit_prompt(
    *,
    raw_source: str,
    instructions: str,
    user_template: str,
    view_desc: str,
    phase_goal: str,
    protected_memory_prefix: str,
    history_entries: Sequence[HistoryEntry],
    core_images: Sequence[tuple[str, str]],
    optional_closeup: tuple[str, str] | None = None,
    optional_sheet: tuple[str, str] | None = None,
    in_cap: int = 23_500,
    max_wire_bytes: int = 8 * 1024 * 1024,
    max_memory_utf8_bytes: int = MAX_MEMORY_UTF8_BYTES,
    target_builder: str = "",
    locked_literals: Sequence[str] = (),
    pair_resizer_fn: Callable[[int], tuple[str, str]] | None = None,
    estimator_fn: Callable[[str, list[dict[str, Any]], int], tuple[int, int]] | None = None,
) -> PackedEditPrompt | None:
    norm_raw = (raw_source or "").replace("\r\n", "\n")
    mem_init = serialize_branch_memory(protected_memory_prefix, history_entries, max_utf8_bytes=max_memory_utf8_bytes)
    if mem_init is None:
        return None
    _, active_history = mem_init

    active_core = list(core_images)
    has_closeup = optional_closeup is not None
    has_sheet = optional_sheet is not None and len(active_core) >= 3
    excluded: list[tuple[int, int]] = []
    trace: list[int] = []

    def build_and_measure() -> tuple[str, list[dict[str, Any]], int, int] | None:
        mem_res = serialize_branch_memory(protected_memory_prefix, active_history, max_utf8_bytes=max_memory_utf8_bytes)
        if mem_res is None:
            return None
        mem_str, _ = mem_res
        disp_src = render_source_with_omissions(norm_raw, excluded)
        user_prompt = user_template.format(
            view_desc=view_desc,
            phase_goal=phase_goal,
            memory=mem_str,
            source=disp_src,
        )
        content: list[dict[str, Any]] = []
        if len(active_core) >= 1:
            cap0, url0 = active_core[0]
            if cap0:
                content.append({"type": "input_text", "text": cap0})
            content.append({"type": "input_image", "image_url": url0})
        if has_closeup and optional_closeup is not None:
            cap_c, url_c = optional_closeup
            if cap_c:
                content.append({"type": "input_text", "text": cap_c})
            content.append({"type": "input_image", "image_url": url_c})
        for cap_i, url_i in active_core[1:3]:
            if cap_i:
                content.append({"type": "input_text", "text": cap_i})
            content.append({"type": "input_image", "image_url": url_i})
        if has_sheet and optional_sheet is not None:
            cap_s, url_s = optional_sheet
            if cap_s:
                content.append({"type": "input_text", "text": cap_s})
            content.append({"type": "input_image", "image_url": url_s})
        for cap_i, url_i in active_core[3:]:
            if cap_i:
                content.append({"type": "input_text", "text": cap_i})
            content.append({"type": "input_image", "image_url": url_i})
        content.append({"type": "input_text", "text": user_prompt})
        js_b = len(disp_src.encode("utf-8"))
        if estimator_fn is not None:
            est_tok, wire_b = estimator_fn(instructions, content, js_b)
        else:
            from .budget import estimate_input_tokens
            est_tok, wire_b = estimate_input_tokens(instructions, content, model="gpt-6.3-astra", js_bytes=js_b)
        return disp_src, content, est_tok, wire_b

    cur = build_and_measure()
    if cur is None:
        return None
    disp_src, content, est_tok, wire_b = cur
    trace.append(est_tok)

    def fits(tok: int, wb: int) -> bool:
        return tok <= in_cap and wb <= max_wire_bytes

    if fits(est_tok, wire_b):
        return PackedEditPrompt(
            instructions=instructions,
            content=content,
            displayed_source=disp_src,
            excluded_spans=tuple(excluded),
            estimated_tokens=est_tok,
            wire_bytes=wire_b,
            estimate_trace=tuple(trace),
        )

    if has_closeup:
        has_closeup = False
        cur = build_and_measure()
        if cur is None:
            return None
        disp_src, content, est_tok, wire_b = cur
        trace.append(est_tok)
        if fits(est_tok, wire_b):
            return PackedEditPrompt(
                instructions=instructions,
                content=content,
                displayed_source=disp_src,
                excluded_spans=tuple(excluded),
                estimated_tokens=est_tok,
                wire_bytes=wire_b,
                estimate_trace=tuple(trace),
            )

    eviction_order = sorted(
        active_history,
        key=lambda e: (e.stage_index, 0 if e.kind == "DONE" else 1, e.insertion_index),
    )
    while eviction_order and not fits(est_tok, wire_b):
        oldest = eviction_order.pop(0)
        active_history.remove(oldest)
        cur = build_and_measure()
        if cur is None:
            return None
        disp_src, content, est_tok, wire_b = cur
        trace.append(est_tok)
        if fits(est_tok, wire_b):
            return PackedEditPrompt(
                instructions=instructions,
                content=content,
                displayed_source=disp_src,
                excluded_spans=tuple(excluded),
                estimated_tokens=est_tok,
                wire_bytes=wire_b,
                estimate_trace=tuple(trace),
            )

    if has_sheet and not fits(est_tok, wire_b):
        has_sheet = False
        cur = build_and_measure()
        if cur is None:
            return None
        disp_src, content, est_tok, wire_b = cur
        trace.append(est_tok)
        if fits(est_tok, wire_b):
            return PackedEditPrompt(
                instructions=instructions,
                content=content,
                displayed_source=disp_src,
                excluded_spans=tuple(excluded),
                estimated_tokens=est_tok,
                wire_bytes=wire_b,
                estimate_trace=tuple(trace),
            )

    if pair_resizer_fn is not None and len(active_core) >= 3 and not fits(est_tok, wire_b):
        for target_h in (765, 512):
            resized_urls = tuple(pair_resizer_fn(target_h))
            for idx_u, new_url in enumerate(resized_urls, start=1):
                if idx_u < len(active_core):
                    active_core[idx_u] = (active_core[idx_u][0], new_url)
            cur = build_and_measure()
            if cur is None:
                return None
            disp_src, content, est_tok, wire_b = cur
            trace.append(est_tok)
            if fits(est_tok, wire_b):
                return PackedEditPrompt(
                    instructions=instructions,
                    content=content,
                    displayed_source=disp_src,
                    excluded_spans=tuple(excluded),
                    estimated_tokens=est_tok,
                    wire_bytes=wire_b,
                    estimate_trace=tuple(trace),
                )

    if target_builder and not fits(est_tok, wire_b):
        removable = discover_removable_builders(norm_raw, target_builder=target_builder, locked_literals=locked_literals)
        for bspan in removable:
            excluded.append((bspan.hdr_line + 1, bspan.close_line))
            excluded.sort()
            cur = build_and_measure()
            if cur is None:
                return None
            disp_src, content, est_tok, wire_b = cur
            trace.append(est_tok)
            if fits(est_tok, wire_b):
                return PackedEditPrompt(
                    instructions=instructions,
                    content=content,
                    displayed_source=disp_src,
                    excluded_spans=tuple(excluded),
                    estimated_tokens=est_tok,
                    wire_bytes=wire_b,
                    estimate_trace=tuple(trace),
                )

    return None
