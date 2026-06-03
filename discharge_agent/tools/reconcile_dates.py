"""reconcile_dates: detect date ambiguity / conflicts WITHOUT committing to a parse (Req 6).

Deterministic (regex over date tokens — no LLM). Catches the dataset's date chaos:
  - DD/MM vs MM/DD ambiguity: both fields <=12, so the date is genuinely two-valued
    (e.g. '2/6/26' = 2 Jun or 6 Feb) -> mark pending/ambiguous, never pick one.
  - impossible dates: a field >12 in the day-or-month position that can't be a month
    (e.g. '28/2/26' is unambiguous, but '13/13/26' is impossible).
  - admission-date conflict: distinct admission dates across the record
    (2/6/26 vs 28/2/26) -> conflicting.
  - out-of-order: discharge strictly before admission (when both unambiguous).

Sets the relevant date ClinicalValue to conflicting_/pending with
review_flag='ambiguous_date' and appends Flags. Never raises.
"""
from __future__ import annotations

import re

from discharge_agent.contracts import ToolResult
from discharge_agent.schemas import ClinicalValue, Evidence, Flag, RunState
from discharge_agent.tools._common import log

# DD/MM/YY(YY) or DD-MM-YYYY or DD.MM.YYYY  (also matches MM/DD/.. — that's the point)
_DATE_RE = re.compile(r"\b(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{2,4})\b")


def _parse_token(tok: str) -> tuple[int, int, int] | None:
    m = _DATE_RE.search(tok)
    if not m:
        return None
    a, b, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return a, b, c


def _classify(a: int, b: int, c: int) -> dict:
    """Classify a (field1, field2, year) date triple from an ambiguous DD/MM source.

    Returns: ambiguous(bool), impossible(bool), and the unambiguous (day, month)
    when it can be determined.
    """
    f1_can_day = 1 <= a <= 31
    f1_can_month = 1 <= a <= 12
    f2_can_day = 1 <= b <= 31
    f2_can_month = 1 <= b <= 12

    # interpretation 1: a=day, b=month ; interpretation 2: a=month, b=day
    interp_dm = f1_can_day and f2_can_month
    interp_md = f1_can_month and f2_can_day

    if not interp_dm and not interp_md:
        return {"ambiguous": False, "impossible": True, "day": None, "month": None, "year": c}
    if interp_dm and interp_md and a != b and a <= 12 and b <= 12:
        # both readings valid and different -> genuinely ambiguous
        return {"ambiguous": True, "impossible": False, "day": None, "month": None, "year": c}
    # exactly one valid reading (or a==b) -> unambiguous
    if interp_dm:
        return {"ambiguous": False, "impossible": False, "day": a, "month": b, "year": c}
    return {"ambiguous": False, "impossible": False, "day": b, "month": a, "year": c}


def _norm_year(y: int) -> int:
    return 2000 + y if y < 100 else y


def _process_date_field(state: RunState, field: str, cv: ClinicalValue,
                        flags: list[Flag]) -> ClinicalValue:
    """Inspect one date ClinicalValue; downgrade to pending/ambiguous when warranted."""
    if cv.value is None:
        return cv
    parsed = _parse_token(cv.value)
    if parsed is None:
        return cv
    info = _classify(*parsed)
    if info["impossible"]:
        flags.append(Flag(severity="high", category="ambiguous_date", field=field,
                          message=f"Impossible {field.replace('_', ' ')}: '{cv.value}'.",
                          evidence=list(cv.evidence)))
        return ClinicalValue.pending_(field, value=cv.value, evidence=list(cv.evidence),
                                      flag="ambiguous_date")
    if info["ambiguous"]:
        a, b, c = parsed
        flags.append(Flag(severity="moderate", category="ambiguous_date", field=field,
                          message=f"Ambiguous {field.replace('_', ' ')} '{cv.value}': could be "
                                  f"{a} of month {b} or {b} of month {a} (DD/MM vs MM/DD).",
                          evidence=list(cv.evidence)))
        return ClinicalValue.pending_(field, value=cv.value, evidence=list(cv.evidence),
                                      flag="ambiguous_date")
    return cv


def _scan_provenance_admission_dates(state: RunState) -> list[tuple[str, Evidence]]:
    """Collect date tokens that appear near admission keywords across the record."""
    found: list[tuple[str, Evidence]] = []
    if state.provenance is None:
        return found
    kw = ("admission", "admit", "doa", "date of admission")
    for p in state.provenance.readable_pages():
        for ln in p.lines:
            low = ln.text.lower()
            if any(k in low for k in kw):
                m = _DATE_RE.search(ln.text)
                if m:
                    found.append((m.group(0), Evidence(doc_id=p.doc_id, page=p.page,
                                                       line_start=ln.line_no, line_end=ln.line_no,
                                                       quote=ln.text.strip()[:200])))
    return found


async def reconcile_dates(state: RunState, **_: object) -> ToolResult:
    """Flag ambiguous/impossible/conflicting/out-of-order dates; never commit a parse.

    Side effects: may replace state.draft.admission_date / discharge_date with a
    pending/conflicting ClinicalValue, and appends Flags.
    """
    try:
        flags: list[Flag] = []
        adm = state.draft.admission_date
        dis = state.draft.discharge_date

        # 1) per-field ambiguity / impossibility
        new_adm = _process_date_field(state, "admission_date", adm, flags)
        new_dis = _process_date_field(state, "discharge_date", dis, flags)

        # 2) admission-date conflict across the record (e.g. 2/6/26 vs 28/2/26)
        scanned = _scan_provenance_admission_dates(state)
        token_set = {tok for tok, _ in scanned}
        if new_adm.value:
            token_set.add(new_adm.value)
        if len(token_set) >= 2:
            alts: list[ClinicalValue] = []
            for tok, ev in scanned:
                alts.append(ClinicalValue.sourced_("admission_date", tok, [ev]))
            if new_adm.value and new_adm.status.value == "sourced" and new_adm.value not in {t for t, _ in scanned}:
                alts.append(new_adm)
            if len({c.value for c in alts}) >= 2:
                flags.append(Flag(severity="high", category="conflict", field="admission_date",
                                  message="Conflicting admission dates across the record: "
                                          + ", ".join(sorted({c.value for c in alts})) + ".",
                                  evidence=[e for _, e in scanned]))
                new_adm = ClinicalValue.conflicting_("admission_date", alts, flag="conflict")

        # 3) out-of-order (only when BOTH are unambiguous & parseable)
        pa, pd = _parse_token(new_adm.value or ""), _parse_token(new_dis.value or "")
        if pa and pd:
            ca, cd = _classify(*pa), _classify(*pd)
            if not ca["ambiguous"] and not cd["ambiguous"] and not ca["impossible"] and not cd["impossible"]:
                ad = (_norm_year(ca["year"]), ca["month"], ca["day"])
                dd = (_norm_year(cd["year"]), cd["month"], cd["day"])
                if None not in ad and None not in dd and dd < ad:
                    flags.append(Flag(severity="high", category="conflict", field="discharge_date",
                                      message=f"Discharge date '{new_dis.value}' is before admission date "
                                              f"'{new_adm.value}' (out of order).",
                                      evidence=list(new_dis.evidence) + list(new_adm.evidence)))

        state.draft.admission_date = new_adm
        state.draft.discharge_date = new_dis
        for f in flags:
            state.add_flag(f)

        log("reconcile_dates adm=%r dis=%r -> %d date flag(s)", adm.value, dis.value, len(flags))
        if flags:
            return ToolResult.conflict_(data={"admission_date": new_adm, "discharge_date": new_dis},
                                        message=f"{len(flags)} date issue(s) flagged")
        return ToolResult.ok_(data={"admission_date": new_adm, "discharge_date": new_dis},
                              message="no date ambiguity/conflict detected")
    except Exception as e:
        return ToolResult.error_(message=f"reconcile_dates failed: {e}")
