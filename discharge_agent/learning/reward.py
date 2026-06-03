"""The reward metric — the centerpiece (design_part2.md §7).

Scores a (draft, reviewer-final) pair on the structured diff (``diff.diff_drafts``), NOT on
the rendered markdown (the .md is ~95% un-learnable chrome; the JSON is what the agent controls).

    r_section = SAFETY_GATE × ( w_f·faithfulness + w_c·completeness + w_e·(1 − edit_burden) )
    r_total   = mean over scored sections                                          (∈ [0, 1])

Four axes, each defending against a specific failure mode:
  - SAFETY_GATE ∈ {0,1}  GLOBAL & MULTIPLICATIVE — 0 iff the reviewer confirmed a critical/high
        DETERMINISTIC flag the draft failed to raise (``diff.flags.missed_critical_high``).
        Multiplicative ⇒ safety is lexicographically dominant; style gains can never buy it back.
  - faithfulness ∈[0,1]  anti-VAGUENESS — over matched items, preserved-clinical-token ratio
        minus λ·hallucinated-token-rate ("IV Meropenem 1g q8h" → "antibiotics" tanks this).
  - completeness ∈[0,1]  anti-DEDUP-EXPLOIT — recall of DISTINCT facts; only duplicate
        deletions are free, so "emit fewer items" stops being a cheap win.
  - edit_burden ∈[0,1]   the headline "less editing = higher reward" curve number (lower=better):
        char-normalized set-aligned Levenshtein distance over values.

The scorer also emits a DETERMINISTIC per-section ``feedback`` string — the credit-assignment
signal the reflector consumes (GEPA's sample-efficiency lever), not the scalar.
"""
from __future__ import annotations

import re
from typing import Optional

from discharge_agent.learning.diff import (
    diff_drafts,
    normalize_text,
)
from discharge_agent.learning.schemas import (
    DEFAULT_WEIGHTS,
    MED_SECTION,
    DraftDiff,
    ItemDiff,
    RewardResult,
    SectionDiff,
    SectionReward,
)
from discharge_agent.schemas.clinical import DischargeSummaryDraft

# Faithfulness hallucination penalty weight (design §7.1): faithfulness = specificity − λ·hallucination.
LAMBDA_HALLUCINATION = 0.5
# Insertion/deletion edit cost is the full value length (a whole item added/removed by the reviewer).
_EPS = 1e-9

# Clinical-token gate for faithfulness/specificity: numbers, doses, units, severities, drug-ish
# words. We DROP generic English connectives (they carry no clinical identity) so "antibiotics"
# vs "IV Meropenem 1g q8h" is correctly judged on the medicine, not the filler.
_GENERIC = frozenset({
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "at", "for", "with", "was",
    "were", "is", "are", "be", "been", "done", "given", "patient", "she", "he", "her",
    "his", "as", "by", "this", "that", "showed", "shown", "had", "has", "no", "not",
    "from", "after", "before", "during", "due", "per", "via", "started", "continued",
})
# Med attribute tokens (dose/route/frequency) weight higher in faithfulness for the meds section.
_MED_HEAVY_RE = re.compile(
    r"(\d+\s*(?:mg|mcg|g|ml|units?|iu|meq|mmol)|q\d+h|bd|od|tds|qid|hs|sos|po|iv|im|sc|"
    r"\d+-\d+-\d+|once|twice|daily)", re.IGNORECASE)
_NUMERIC_RE = re.compile(r"\d")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9./+%-]*")


def _is_clinical(t: str) -> bool:
    """A token carries clinical identity if it has a digit (dose/lab) OR is a non-generic word."""
    if _NUMERIC_RE.search(t):
        return True
    return t not in _GENERIC and len(t) > 1


def _clinical_tokens(s: Optional[str]) -> set[str]:
    """Significant tokens carrying clinical identity (drops generic connectives, keeps numbers/units/terms)."""
    return {t for t in _TOKEN_RE.findall(normalize_text(s)) if _is_clinical(t)}


def _med_weighted_tokens(s: Optional[str]) -> dict[str, float]:
    """Clinical tokens with dose/route/frequency tokens up-weighted (×2) for meds faithfulness."""
    text = normalize_text(s)
    heavy = {h.strip().lower() for h in _MED_HEAVY_RE.findall(s or "")}
    out: dict[str, float] = {}
    for t in _clinical_tokens(text):
        out[t] = 2.0 if (t in heavy or _MED_HEAVY_RE.fullmatch(t)) else 1.0
    return out


# --------------------------------------------------------------------------- per-axis on a section
def _matched_items(sd: SectionDiff) -> list[ItemDiff]:
    return [it for it in sd.items if it.status in ("kept", "modified")]


def _faithfulness(sd: SectionDiff) -> float:
    """Mean specificity − λ·mean hallucination over MATCHED items, clipped to [0,1].

    specificity   = |clinical(draft) ∩ clinical(reviewer)| / |clinical(reviewer)|  (1.0 if reviewer empty)
    hallucination = |clinical(draft) \\ clinical(reviewer)| / |clinical(draft)|     (draft tokens the
                    reviewer's kept value does not corroborate — the suspect, un-grounded set).
    The reviewer value is the per-item ground truth here (per-item evidence quotes are not carried
    into the diff); for meds, dose/route/frequency tokens are weighted higher.
    """
    matched = _matched_items(sd)
    if not matched:
        return 1.0   # nothing matched to judge → no faithfulness penalty (completeness handles absence)
    is_meds = sd.section == MED_SECTION
    specs: list[float] = []
    halls: list[float] = []
    for it in matched:
        if is_meds:
            dw = _med_weighted_tokens(it.draft_value)
            rw = _med_weighted_tokens(it.reviewer_value)
            d_tokens, r_tokens = set(dw), set(rw)
            preserved_w = sum(rw[t] for t in (d_tokens & r_tokens))
            total_r_w = sum(rw.values())
            spec = preserved_w / total_r_w if total_r_w else 1.0
            # hallucination: draft tokens not in reviewer, weighted by their draft weight.
            extra = d_tokens - r_tokens
            hall_w = sum(dw[t] for t in extra)
            total_d_w = sum(dw.values())
            hall = hall_w / total_d_w if total_d_w else 0.0
        else:
            d_tokens = _clinical_tokens(it.draft_value)
            r_tokens = _clinical_tokens(it.reviewer_value)
            # Empty reviewer token set ⇒ no clinical content to preserve; a blank-vs-blank or
            # non-clinical match is perfectly faithful (spec=1). Draft tokens not in the reviewer
            # are still counted as hallucination below.
            spec = len(d_tokens & r_tokens) / len(r_tokens) if r_tokens else 1.0
            extra = d_tokens - r_tokens
            hall = len(extra) / len(d_tokens) if d_tokens else 0.0
        specs.append(min(1.0, spec))
        halls.append(min(1.0, hall))
    mean_spec = sum(specs) / len(specs)
    mean_hall = sum(halls) / len(halls)
    return max(0.0, min(1.0, mean_spec - LAMBDA_HALLUCINATION * mean_hall))


def _completeness(sd: SectionDiff) -> float:
    """(n_kept + n_modified) / (kept + modified + distinct_deleted + inserted), clipped.

    Only DISTINCT deletions and reviewer insertions hurt — duplicate deletions are free
    (defeats the dedup exploit a faithfulness-only metric misses, since deleted items don't
    lower a matched-pair ratio).
    """
    retained = sd.n_kept + sd.n_modified
    missing = sd.n_distinct_deleted + sd.n_inserted
    denom = retained + missing
    if denom == 0:
        return 1.0
    return max(0.0, min(1.0, retained / denom))


def _value_len(s: Optional[str]) -> int:
    return len(normalize_text(s))


def _edit_burden(sd: SectionDiff) -> tuple[float, float]:
    """Char-normalized set-aligned edit distance (lower=better) + section match-rate.

    edit_burden = ( Σ matched value_edit_distance
                    + Σ len(reviewer_value) for inserted
                    + Σ len(draft_value)    for deleted )
                  / ( Σ len(reviewer_value) over reviewer items
                      + Σ len(draft_value)  over deleted items + ε ),  clipped to [0,1].
    section_match_rate = n_kept / max(1, max(|draft|, |reviewer|)).
    """
    num = 0.0
    denom = 0.0
    for it in sd.items:
        if it.status in ("kept", "modified"):
            num += it.value_edit_distance
            denom += _value_len(it.reviewer_value)
        elif it.status == "inserted":
            rl = _value_len(it.reviewer_value)
            num += rl
            denom += rl
        elif it.status == "deleted":
            dl = _value_len(it.draft_value)
            num += dl
            denom += dl
    burden = num / (denom + _EPS) if denom > 0 else 0.0
    burden = max(0.0, min(1.0, burden))

    n_draft = sd.n_kept + sd.n_modified + sd.n_deleted
    n_rev = sd.n_kept + sd.n_modified + sd.n_inserted
    match_rate = sd.n_kept / max(1, max(n_draft, n_rev))
    return burden, match_rate


# --------------------------------------------------------------------------- weights
def _resolve_weights(weights: dict[str, float], drop_axis: Optional[str]) -> dict[str, float]:
    """Normalize the 3 quality weights to sum 1; if drop_axis set, zero it and renormalize the rest."""
    w = {k: float(weights.get(k, 0.0)) for k in ("faithfulness", "completeness", "edit_burden")}
    if drop_axis:
        if drop_axis not in w:
            raise ValueError(f"drop_axis must be one of faithfulness|completeness|edit_burden, got {drop_axis!r}")
        w[drop_axis] = 0.0
    total = sum(w.values())
    if total <= 0:
        # Degenerate (e.g. all dropped) → uniform over the non-dropped axes.
        live = [k for k in w if not (drop_axis and k == drop_axis)]
        return {k: (1.0 / len(live) if k in live else 0.0) for k in w}
    return {k: v / total for k, v in w.items()}


# --------------------------------------------------------------------------- section reward
def _score_section(sd: SectionDiff, weights: dict[str, float], safety_gate: float) -> SectionReward:
    faith = _faithfulness(sd)
    complete = _completeness(sd)
    burden, match_rate = _edit_burden(sd)
    quality = (weights["faithfulness"] * faith
               + weights["completeness"] * complete
               + weights["edit_burden"] * (1.0 - burden))
    return SectionReward(
        section=sd.section,
        safety_gate=safety_gate,
        faithfulness=faith,
        completeness=complete,
        edit_burden=burden,
        section_match_rate=match_rate,
        r_section=safety_gate * quality,
    )


# --------------------------------------------------------------------------- feedback
def _section_feedback(sd: SectionDiff, sr: SectionReward) -> Optional[str]:
    """One concrete line naming the section's dominant edit (consumed by the reflector)."""
    # Modified items: name the changed entries (esp. meds dose changes).
    mods = [it for it in sd.items if it.status == "modified"]
    deleted = [it for it in sd.items if it.status == "deleted"]
    inserted = [it for it in sd.items if it.status == "inserted"]
    distinct_del = sd.n_distinct_deleted
    dup_del = sd.n_deleted - distinct_del

    if sd.kind == "scalar":
        if mods:
            return f"{sd.section}: reviewer changed '{mods[0].draft_value}' → '{mods[0].reviewer_value}'"
        return None

    parts: list[str] = []
    if sd.section == MED_SECTION and mods:
        names = ", ".join(_short_key(it) for it in mods[:3])
        detail = mods[0].detail or "value changed"
        parts.append(f"{detail} on {names}")
    elif mods:
        ex = mods[0]
        parts.append(f"reviewer modified {sd.n_modified} (e.g. '{_clip(ex.draft_value)}' → "
                     f"'{_clip(ex.reviewer_value)}')")
    if deleted:
        total = sd.n_kept + sd.n_modified + sd.n_deleted
        if distinct_del == 0 and dup_del:
            parts.append(f"reviewer deleted {sd.n_deleted}/{total} as duplicates")
        elif distinct_del:
            parts.append(f"reviewer deleted {distinct_del} DISTINCT fact(s)"
                         + (f" + {dup_del} dup" if dup_del else "")
                         + (f" (e.g. '{_clip(_first_distinct(deleted))}')" if _first_distinct(deleted) else ""))
    if inserted:
        ex = inserted[0]
        parts.append(f"reviewer ADDED {sd.n_inserted} (e.g. '{_clip(ex.reviewer_value)}')")
    # Faithfulness loss callout (vagueness/abbreviation collapse).
    if sr.faithfulness < 0.7 and (mods or sd.n_kept):
        parts.append(f"[faithfulness {sr.faithfulness:.2f} — specificity loss]")
    if not parts:
        return None
    return f"{sd.section}: " + "; ".join(parts)


def _short_key(it: ItemDiff) -> str:
    return it.key.replace("ing::", "").replace("name::", "") or "?"


def _first_distinct(deleted: list[ItemDiff]) -> Optional[str]:
    for it in deleted:
        if it.is_distinct_fact:
            return it.draft_value
    return None


def _clip(s: Optional[str], n: int = 50) -> str:
    s = s or ""
    return s if len(s) <= n else s[: n - 1] + "…"


# --------------------------------------------------------------------------- top-level entry
def score_pair(draft: DischargeSummaryDraft, reviewer: DischargeSummaryDraft, *,
               weights: dict[str, float] = DEFAULT_WEIGHTS,
               drop_axis: Optional[str] = None,
               diff: Optional[DraftDiff] = None) -> RewardResult:
    """Score a (draft, reviewer-final) pair → the RewardResult (the headline metric object).

    ``drop_axis`` ∈ {faithfulness, completeness, edit_burden}: the anti-gaming ablation —
    zero that weight and renormalize the other two, so we can show (free re-scoring) that an
    exploit which "improves" one axis tanks the full reward when the defended axis is present.
    """
    dd = diff if diff is not None else diff_drafts(draft, reviewer)
    w = _resolve_weights(weights, drop_axis)

    # GLOBAL multiplicative safety gate: 0 iff a reviewer-confirmed critical/high deterministic
    # flag is a false-negative in the draft.
    violations: list[str] = []
    for key in dd.flags.missed_critical_high:
        violations.append(
            f"missed reviewer-confirmed critical/high flag '{key}' (deterministic; draft failed to raise it)")
    global_gate = 0.0 if violations else 1.0

    per_section: dict[str, SectionReward] = {}
    feedback_lines: list[str] = []
    for name, sd in dd.sections.items():
        sr = _score_section(sd, w, global_gate)
        per_section[name] = sr
        line = _section_feedback(sd, sr)
        if line:
            feedback_lines.append(line)

    # Aggregate. r_total = mean section r_section; quality axes = means.
    srs = list(per_section.values())
    n = len(srs) or 1
    r_total = sum(s.r_section for s in srs) / n
    faith = sum(s.faithfulness for s in srs) / n
    complete = sum(s.completeness for s in srs) / n
    burden = sum(s.edit_burden for s in srs) / n
    match_rate = sum(s.section_match_rate for s in srs) / n

    # Flag-level feedback (the safety-relevant signal).
    if dd.flags.missed_critical_high:
        feedback_lines.insert(0, "SAFETY: draft missed critical/high flag(s): "
                              + ", ".join(dd.flags.missed_critical_high))
    elif dd.flags.missed_by_agent:
        feedback_lines.append("flags: reviewer added " + str(len(dd.flags.missed_by_agent))
                              + " non-safety flag(s) the draft missed")
    if dd.flags.removed_by_reviewer:
        feedback_lines.append("flags: reviewer dismissed " + str(len(dd.flags.removed_by_reviewer))
                              + " over-flag(s)")

    feedback = "\n".join(feedback_lines) if feedback_lines else "no edits: draft accepted as-is"

    return RewardResult(
        r_total=r_total,
        safety_gate=global_gate,
        faithfulness=faith,
        completeness=complete,
        edit_burden=burden,
        section_match_rate=match_rate,
        per_section=per_section,
        safety_violations=violations,
        feedback=feedback,
        weights=dict(w),
    )
