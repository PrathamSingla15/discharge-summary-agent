"""Set-aligned structured diff of (draft, reviewer-final) DischargeSummaryDraft pairs.

The content lists (hospital_course≈60, procedures≈34, allergies≈21, ...) are UNORDERED
with no stable IDs, so a positional ``draft[i]`` vs ``reviewer[i]`` diff is ~100% alignment
noise (design_part2.md §6.2 / §13#1). We therefore **set-align** the two item sets by
token-Jaccard similarity (meds by RxNorm ingredient) and classify every item as
``kept`` / ``modified`` / ``inserted`` (reviewer ADDED) / ``deleted`` (reviewer REMOVED).

The output (``DraftDiff`` from ``learning.schemas``) is the sole input to the reward scorer
(``reward.py``) and the deterministic textual feedback consumed by the reflector. Everything
here is pure + LLM-free so the reward curve is reproducible across prompt-version changes.
"""
from __future__ import annotations

import re
from typing import Optional

from rapidfuzz.distance import Levenshtein

from discharge_agent.knowledge.loader import normalize_drug
from discharge_agent.learning.schemas import (
    DEMOGRAPHIC_LEAVES,
    LIST_SECTIONS,
    LLM_DERIVED_FLAG_CATEGORIES,
    MED_CHANGES_SECTION,
    MED_SECTION,
    SAFETY_SEVERITIES,
    SCALAR_SECTIONS,
    DraftDiff,
    FlagDiff,
    ItemDiff,
    SectionDiff,
    flag_key,
)
from discharge_agent.schemas.clinical import (
    ClinicalValue,
    DischargeSummaryDraft,
    MedicationChange,
    MedicationEntry,
)

# Token-Jaccard threshold: two list items count as the SAME fact at/above this similarity.
JACCARD_MATCH_THRESHOLD = 0.8

# Tokens dropped from Jaccard/normalization — they carry no clinical identity and would
# inflate similarity between unrelated items (every line shares "the", "of", "and", ...).
_STOPWORDS = frozenset({
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "at", "for", "with", "was",
    "were", "is", "are", "be", "been", "done", "given", "patient", "she", "he", "her",
    "his", "as", "by", "this", "that", "showed", "shown", "had", "has", "no",
})

_PUNCT_RE = re.compile(r"[^\w\s./+%-]")   # keep . / + % - (doses, ratios, units); drop other punctuation
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9./+%-]*")


# --------------------------------------------------------------------------- text helpers
def normalize_text(s: Optional[str]) -> str:
    """Lowercase, strip punctuation (keeping dose/unit chars), collapse whitespace."""
    if not s:
        return ""
    out = _PUNCT_RE.sub(" ", str(s).lower())
    return _WS_RE.sub(" ", out).strip()


def _tokens(s: Optional[str]) -> list[str]:
    return _TOKEN_RE.findall(normalize_text(s))


def _token_set(s: Optional[str]) -> set[str]:
    """Significant token set (stopwords removed) for Jaccard alignment."""
    return {t for t in _tokens(s) if t not in _STOPWORDS}


def jaccard(a: Optional[str], b: Optional[str]) -> float:
    """Token-set Jaccard similarity ∈ [0,1] of two strings (1.0 if both empty)."""
    sa, sb = _token_set(a), _token_set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def value_edit_distance(a: Optional[str], b: Optional[str]) -> int:
    """Levenshtein distance over normalized value strings (the char-level edit burden)."""
    return Levenshtein.distance(normalize_text(a), normalize_text(b))


def _norm_eq(a: Optional[str], b: Optional[str]) -> bool:
    return normalize_text(a) == normalize_text(b)


# --------------------------------------------------------------------------- scalar diff
def _scalar_value(cv: Optional[ClinicalValue]) -> str:
    if cv is None:
        return ""
    val = cv.value if cv.value is not None else ""
    return str(val)


def _scalar_status(cv: Optional[ClinicalValue]) -> str:
    if cv is None:
        return "missing"
    return cv.status.value if hasattr(cv.status, "value") else str(cv.status)


def _diff_scalar(section: str, draft_cv: Optional[ClinicalValue],
                 rev_cv: Optional[ClinicalValue]) -> SectionDiff:
    """Compare one scalar leaf on (value, status) → a single ItemDiff."""
    d_val, r_val = _scalar_value(draft_cv), _scalar_value(rev_cv)
    d_status, r_status = _scalar_status(draft_cv), _scalar_status(rev_cv)
    equal = _norm_eq(d_val, r_val) and d_status == r_status
    item = ItemDiff(
        status="kept" if equal else "modified",
        key=section,
        draft_value=d_val,
        reviewer_value=r_val,
        similarity=1.0 if equal else jaccard(d_val, r_val),
        value_edit_distance=0 if equal else value_edit_distance(d_val, r_val),
        detail="" if equal else f"status {d_status}→{r_status}",
    )
    sd = SectionDiff(section=section, kind="scalar", items=[item])
    if equal:
        sd.n_kept = 1
        sd.note = "unchanged"
    else:
        sd.n_modified = 1
        sd.note = f"reviewer changed value/status ({d_status}→{r_status})"
    return sd


# --------------------------------------------------------------------------- list diff (set-aligned)
def _greedy_align(draft_keys: list[str], rev_keys: list[str],
                  sim: "callable") -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    """Greedy best-match alignment of two item lists by a similarity function.

    Returns (matches, unmatched_draft_idx, unmatched_rev_idx) where matches is a list of
    (draft_idx, rev_idx, similarity) with similarity >= JACCARD_MATCH_THRESHOLD, each index
    used at most once, taken in descending-similarity order (stable, deterministic).
    """
    candidates: list[tuple[float, int, int]] = []
    for i in range(len(draft_keys)):
        for j in range(len(rev_keys)):
            s = sim(i, j)
            if s >= JACCARD_MATCH_THRESHOLD:
                candidates.append((s, i, j))
    # Highest similarity first; ties broken by index for determinism.
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    used_d: set[int] = set()
    used_r: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for s, i, j in candidates:
        if i in used_d or j in used_r:
            continue
        used_d.add(i)
        used_r.add(j)
        matches.append((i, j, s))
    unmatched_d = {i for i in range(len(draft_keys)) if i not in used_d}
    unmatched_r = {j for j in range(len(rev_keys)) if j not in used_r}
    return matches, unmatched_d, unmatched_r


def _diff_list(section: str, draft_items: list[ClinicalValue],
               rev_items: list[ClinicalValue]) -> SectionDiff:
    """Set-align two ClinicalValue lists by token-Jaccard; classify each item.

    A ``deleted`` (draft-only = reviewer-removed) item is marked ``is_distinct_fact=False``
    when it is a near-duplicate (sim ≥ τ) of an item that SURVIVES in the draft (a kept/
    modified item, or another deleted item that is the canonical copy) — those deletions are
    the reviewer merely de-duplicating and must be free under completeness. Otherwise it is a
    genuine distinct fact the reviewer chose to drop.
    """
    d_vals = [iv.value for iv in draft_items]
    r_vals = [iv.value for iv in rev_items]

    def sim(i: int, j: int) -> float:
        return jaccard(d_vals[i], r_vals[j])

    matches, unmatched_d, unmatched_r = _greedy_align(d_vals, r_vals, sim)

    items: list[ItemDiff] = []
    matched_draft_idx: set[int] = set()
    for i, j, s in sorted(matches, key=lambda m: (m[0], m[1])):
        matched_draft_idx.add(i)
        equal = _norm_eq(d_vals[i], r_vals[j])
        items.append(ItemDiff(
            status="kept" if equal else "modified",
            key=normalize_text(d_vals[i])[:80],
            draft_value=d_vals[i] if d_vals[i] is not None else "",
            reviewer_value=r_vals[j] if r_vals[j] is not None else "",
            similarity=s,
            value_edit_distance=0 if equal else value_edit_distance(d_vals[i], r_vals[j]),
        ))

    # Deletions: draft-only items. Decide distinctness against surviving draft items.
    survivor_idx = sorted(matched_draft_idx)
    deleted_idx = sorted(unmatched_d)
    distinct_deleted = 0
    canonical_deleted: list[int] = []   # deleted items already counted as "the one kept copy"
    for i in deleted_idx:
        dup_of_survivor = any(jaccard(d_vals[i], d_vals[k]) >= JACCARD_MATCH_THRESHOLD
                              for k in survivor_idx)
        dup_of_prior_deleted = any(jaccard(d_vals[i], d_vals[k]) >= JACCARD_MATCH_THRESHOLD
                                   for k in canonical_deleted)
        is_distinct = not (dup_of_survivor or dup_of_prior_deleted)
        if is_distinct:
            distinct_deleted += 1
            canonical_deleted.append(i)   # first occurrence becomes the canonical copy
        items.append(ItemDiff(
            status="deleted",
            key=normalize_text(d_vals[i])[:80],
            draft_value=d_vals[i] if d_vals[i] is not None else "",
            reviewer_value=None,
            similarity=0.0,
            value_edit_distance=0,
            is_distinct_fact=is_distinct,
            detail="" if is_distinct else "duplicate",
        ))

    # Insertions: reviewer-only items (reviewer ADDED).
    for j in sorted(unmatched_r):
        items.append(ItemDiff(
            status="inserted",
            key=normalize_text(r_vals[j])[:80],
            draft_value=None,
            reviewer_value=r_vals[j] if r_vals[j] is not None else "",
            similarity=0.0,
            value_edit_distance=0,
        ))

    return _finalize_list_section(section, items, distinct_deleted)


def _finalize_list_section(section: str, items: list[ItemDiff],
                           n_distinct_deleted: int) -> SectionDiff:
    sd = SectionDiff(section=section, kind="list", items=items)
    sd.n_kept = sum(1 for it in items if it.status == "kept")
    sd.n_modified = sum(1 for it in items if it.status == "modified")
    sd.n_inserted = sum(1 for it in items if it.status == "inserted")
    sd.n_deleted = sum(1 for it in items if it.status == "deleted")
    sd.n_distinct_deleted = n_distinct_deleted
    total = sd.n_kept + sd.n_modified + sd.n_deleted
    sd.note = _section_note(sd, total)
    return sd


def _section_note(sd: SectionDiff, total: int) -> str:
    parts: list[str] = []
    if sd.n_deleted:
        dup = sd.n_deleted - sd.n_distinct_deleted
        if dup and not sd.n_distinct_deleted:
            parts.append(f"reviewer deleted {sd.n_deleted}/{total} as duplicates")
        elif dup:
            parts.append(f"reviewer deleted {sd.n_deleted}/{total} "
                         f"({sd.n_distinct_deleted} distinct, {dup} dup)")
        else:
            parts.append(f"reviewer deleted {sd.n_deleted}/{total} (all distinct)")
    if sd.n_modified:
        parts.append(f"{sd.n_modified} modified")
    if sd.n_inserted:
        parts.append(f"reviewer added {sd.n_inserted}")
    if not parts:
        parts.append(f"unchanged ({sd.n_kept} kept)")
    return "; ".join(parts)


# --------------------------------------------------------------------------- medication diff
def _med_key(m: MedicationEntry) -> str:
    """Alignment key: rxnorm ingredient → normalize_drug(name) ingredient → normalized name."""
    if m.rxnorm_ingredient:
        return f"ing::{m.rxnorm_ingredient.strip().lower()}"
    name = m.name.value if m.name and m.name.value else ""
    norm = normalize_drug(name)
    if norm.get("ingredient"):
        return f"ing::{norm['ingredient'].strip().lower()}"
    return f"name::{normalize_text(name)}"


def _med_value_str(m: MedicationEntry) -> str:
    """A compact name+dose+route+frequency string for edit-distance / display."""
    def v(cv: Optional[ClinicalValue]) -> str:
        return (cv.value or "") if cv else ""
    return " | ".join([v(m.name), v(m.dose), v(m.route), v(m.frequency)]).strip()


def _med_attrs_equal(a: MedicationEntry, b: MedicationEntry) -> tuple[bool, list[str]]:
    """Compare name/dose/route/frequency .value pairwise; return (all_equal, changed_attrs)."""
    changed: list[str] = []
    for attr in ("name", "dose", "route", "frequency"):
        av = getattr(a, attr)
        bv = getattr(b, attr)
        a_val = av.value if av else None
        b_val = bv.value if bv else None
        if not _norm_eq(a_val, b_val):
            changed.append(attr)
    return (not changed), changed


def _diff_meds(draft_meds: list[MedicationEntry],
               rev_meds: list[MedicationEntry]) -> SectionDiff:
    d_keys = [_med_key(m) for m in draft_meds]
    r_keys = [_med_key(m) for m in rev_meds]

    def sim(i: int, j: int) -> float:
        # Exact ingredient/name key match aligns; otherwise no match (meds are key-aligned).
        return 1.0 if d_keys[i] == r_keys[j] else 0.0

    matches, unmatched_d, unmatched_r = _greedy_align(d_keys, r_keys, sim)

    items: list[ItemDiff] = []
    for i, j, _s in sorted(matches, key=lambda m: (m[0], m[1])):
        equal, changed = _med_attrs_equal(draft_meds[i], rev_meds[j])
        d_str, r_str = _med_value_str(draft_meds[i]), _med_value_str(rev_meds[j])
        items.append(ItemDiff(
            status="kept" if equal else "modified",
            key=d_keys[i],
            draft_value=d_str,
            reviewer_value=r_str,
            similarity=1.0,
            value_edit_distance=0 if equal else value_edit_distance(d_str, r_str),
            detail="" if equal else f"changed: {', '.join(changed)}",
        ))
    for i in sorted(unmatched_d):
        d_str = _med_value_str(draft_meds[i])
        items.append(ItemDiff(status="deleted", key=d_keys[i], draft_value=d_str,
                              reviewer_value=None, is_distinct_fact=True))
    for j in sorted(unmatched_r):
        r_str = _med_value_str(rev_meds[j])
        items.append(ItemDiff(status="inserted", key=r_keys[j], draft_value=None,
                              reviewer_value=r_str))

    sd = SectionDiff(section=MED_SECTION, kind="meds", items=items)
    sd.n_kept = sum(1 for it in items if it.status == "kept")
    sd.n_modified = sum(1 for it in items if it.status == "modified")
    sd.n_inserted = sum(1 for it in items if it.status == "inserted")
    sd.n_deleted = sum(1 for it in items if it.status == "deleted")
    sd.n_distinct_deleted = sd.n_deleted   # meds align by ingredient → every deletion is a distinct drug
    total = sd.n_kept + sd.n_modified + sd.n_deleted
    if sd.n_modified:
        mods = [it.key.replace("ing::", "").replace("name::", "") for it in items
                if it.status == "modified"]
        sd.note = f"dose/route/freq changed on {', '.join(mods)}"
    else:
        sd.note = _section_note(sd, total)
    return sd


# --------------------------------------------------------------------------- medication_changes diff
def _mc_key(mc: MedicationChange) -> str:
    return normalize_text(mc.drug)


def _mc_value_str(mc: MedicationChange) -> str:
    return f"{mc.drug} | {mc.change_type} | {mc.detail}".strip()


def _diff_med_changes(draft_mcs: list[MedicationChange],
                      rev_mcs: list[MedicationChange]) -> SectionDiff:
    d_keys = [_mc_key(m) for m in draft_mcs]
    r_keys = [_mc_key(m) for m in rev_mcs]

    def sim(i: int, j: int) -> float:
        if d_keys[i] and d_keys[i] == r_keys[j]:
            return 1.0
        return jaccard(d_keys[i], r_keys[j])

    matches, unmatched_d, unmatched_r = _greedy_align(d_keys, r_keys, sim)

    items: list[ItemDiff] = []
    for i, j, s in sorted(matches, key=lambda m: (m[0], m[1])):
        d_change, r_change = draft_mcs[i], rev_mcs[j]
        equal = (_norm_eq(d_change.detail, r_change.detail)
                 and d_change.change_type == r_change.change_type)
        d_str, r_str = _mc_value_str(d_change), _mc_value_str(r_change)
        changed = []
        if d_change.change_type != r_change.change_type:
            changed.append(f"type {d_change.change_type}→{r_change.change_type}")
        if not _norm_eq(d_change.detail, r_change.detail):
            changed.append("detail")
        items.append(ItemDiff(
            status="kept" if equal else "modified",
            key=d_keys[i],
            draft_value=d_str,
            reviewer_value=r_str,
            similarity=s,
            value_edit_distance=0 if equal else value_edit_distance(d_str, r_str),
            detail="" if equal else "; ".join(changed),
        ))
    for i in sorted(unmatched_d):
        items.append(ItemDiff(status="deleted", key=d_keys[i],
                              draft_value=_mc_value_str(draft_mcs[i]),
                              reviewer_value=None, is_distinct_fact=True))
    for j in sorted(unmatched_r):
        items.append(ItemDiff(status="inserted", key=r_keys[j], draft_value=None,
                              reviewer_value=_mc_value_str(rev_mcs[j])))

    sd = SectionDiff(section=MED_CHANGES_SECTION, kind="list", items=items)
    sd.n_kept = sum(1 for it in items if it.status == "kept")
    sd.n_modified = sum(1 for it in items if it.status == "modified")
    sd.n_inserted = sum(1 for it in items if it.status == "inserted")
    sd.n_deleted = sum(1 for it in items if it.status == "deleted")
    sd.n_distinct_deleted = sd.n_deleted   # keyed by drug → each deletion is a distinct change
    total = sd.n_kept + sd.n_modified + sd.n_deleted
    sd.note = _section_note(sd, total)
    return sd


# --------------------------------------------------------------------------- flag diff
def _flag_map(draft: DischargeSummaryDraft) -> dict[str, "Flag"]:
    """Map flag_key → flag; later duplicates collapse (the key is the alignment identity)."""
    out: dict[str, object] = {}
    for f in draft.flags:
        out[flag_key(f.category, f.field)] = f
    return out


def _diff_flags(draft: DischargeSummaryDraft, reviewer: DischargeSummaryDraft) -> FlagDiff:
    """Align flags by flag_key(category, field).

    - kept                 : key in both
    - removed_by_reviewer  : draft-only (the reviewer dismissed this over-flag)
    - missed_by_agent      : reviewer-only (reviewer-confirmed flag the agent failed to raise)
    - missed_critical_high : the SAFETY subset of missed_by_agent — reviewer flag has
                             severity in SAFETY_SEVERITIES AND category is deterministic
                             (NOT omission/unverified, which are nondeterministic LLM flags
                             excluded from the multiplicative safety gate).
    """
    d_map = _flag_map(draft)
    r_map = _flag_map(reviewer)
    d_keys, r_keys = set(d_map), set(r_map)

    fd = FlagDiff(
        kept=sorted(d_keys & r_keys),
        removed_by_reviewer=sorted(d_keys - r_keys),
        missed_by_agent=sorted(r_keys - d_keys),
    )
    missed_critical: list[str] = []
    for key in fd.missed_by_agent:
        rf = r_map[key]
        sev = rf.severity if isinstance(rf.severity, str) else str(rf.severity)
        cat = (rf.category or "").strip().lower()
        if sev in SAFETY_SEVERITIES and cat not in LLM_DERIVED_FLAG_CATEGORIES:
            missed_critical.append(key)
    fd.missed_critical_high = sorted(missed_critical)
    return fd


# --------------------------------------------------------------------------- top-level entry
def diff_drafts(draft: DischargeSummaryDraft,
                reviewer: DischargeSummaryDraft) -> DraftDiff:
    """Produce the full set-aligned structured diff of (draft, reviewer-final).

    Sections covered: 5 demographics leaves, 3 scalar sections, 7 list sections,
    discharge_medications (ingredient-aligned), medication_changes (drug-aligned), and the
    flag set (key-aligned). This is the sole substrate for ``reward.score_pair``.
    """
    dd = DraftDiff()

    # Demographics leaves (scalar each, namespaced so keys are unique in the section map).
    for leaf in DEMOGRAPHIC_LEAVES:
        d_cv = getattr(draft.demographics, leaf, None)
        r_cv = getattr(reviewer.demographics, leaf, None)
        dd.sections[f"demographics.{leaf}"] = _diff_scalar(f"demographics.{leaf}", d_cv, r_cv)

    # Top-level scalar sections.
    for section in SCALAR_SECTIONS:
        d_cv = getattr(draft, section, None)
        r_cv = getattr(reviewer, section, None)
        dd.sections[section] = _diff_scalar(section, d_cv, r_cv)

    # List sections (set-aligned by token-Jaccard).
    for section in LIST_SECTIONS:
        d_items = getattr(draft, section, []) or []
        r_items = getattr(reviewer, section, []) or []
        dd.sections[section] = _diff_list(section, d_items, r_items)

    # Medications (ingredient-aligned) + medication_changes (drug-aligned).
    dd.sections[MED_SECTION] = _diff_meds(
        draft.discharge_medications or [], reviewer.discharge_medications or [])
    dd.sections[MED_CHANGES_SECTION] = _diff_med_changes(
        draft.medication_changes or [], reviewer.medication_changes or [])

    # Flag set.
    dd.flags = _diff_flags(draft, reviewer)
    return dd
