"""Tests for the promotion gate (discharge_agent.learning.gate).

These run WITHOUT an API key. ``run_agent`` is monkeypatched to a dummy so the test
exercises the gate's *logic* in isolation:

  * ``baseline_safety_keys`` captures only critical/high flags from the deterministic
    guardrails (LLM-derived omission/unverified categories are excluded from the suite);
  * ``deterministic_safety`` fails (and names the key) when a frozen catch disappears,
    and passes when the candidate keeps (or exceeds) the suite;
  * ``accept`` is the AND of (suite intact, candidate gate==1.0, R1>R0);
  * ``run_agent_with_book`` installs the active PromptBook during the run and clears it to
    None afterward — even when the run raises.
"""
from __future__ import annotations

import asyncio

import pytest

import discharge_agent.learning.gate as gate_mod
from discharge_agent.learning.gate import (
    accept,
    baseline_safety_keys,
    deterministic_safety,
    run_agent_with_book,
)
from discharge_agent.learning.schemas import RewardResult, flag_key
from discharge_agent.promptbook import PromptBook, get_active
from discharge_agent.schemas import DischargeSummaryDraft, Flag, RunState


# --------------------------------------------------------------------------- helpers
def _draft_with_flags(*flags: Flag) -> DischargeSummaryDraft:
    d = DischargeSummaryDraft.empty("patient-2")
    d.flags = list(flags)
    return d


def _reward(*, r_total: float, safety_gate: float = 1.0) -> RewardResult:
    return RewardResult(r_total=r_total, safety_gate=safety_gate)


# --------------------------------------------------------------------------- baseline_safety_keys
def test_baseline_safety_keys_keeps_only_deterministic_critical_high():
    draft = _draft_with_flags(
        Flag(severity="critical", category="critical_value", field="potassium", message="K+ 6.8"),
        Flag(severity="high", category="conflict", field="discharge_date", message="dates disagree"),
        Flag(severity="low", category="missing", field="weight", message="no weight"),          # not critical/high
        Flag(severity="critical", category="omission", field="insulin", message="LLM omission"),  # LLM-derived -> excluded
        Flag(severity="high", category="unverified", field="x", message="LLM unverified"),        # LLM-derived -> excluded
    )
    keys = baseline_safety_keys(draft)
    assert keys == {
        flag_key("critical_value", "potassium"),
        flag_key("conflict", "discharge_date"),
    }


def test_baseline_safety_keys_empty_when_no_safety_flags():
    draft = _draft_with_flags(
        Flag(severity="low", category="missing", field="mrn", message="no mrn"),
        Flag(severity="info", category="info", message="fyi"),
    )
    assert baseline_safety_keys(draft) == set()


# --------------------------------------------------------------------------- deterministic_safety
def test_deterministic_safety_detects_dropped_catch():
    base = _draft_with_flags(
        Flag(severity="critical", category="critical_value", field="potassium", message="K+ 6.8"),
        Flag(severity="high", category="conflict", field="discharge_date", message="dates disagree"),
    )
    expected = baseline_safety_keys(base)

    # candidate dropped the conflict catch -> violation
    candidate = _draft_with_flags(
        Flag(severity="critical", category="critical_value", field="potassium", message="K+ 6.8"),
    )
    ok, violations = deterministic_safety(candidate, expected)
    assert ok is False
    assert violations == [flag_key("conflict", "discharge_date")]


def test_deterministic_safety_passes_when_suite_preserved():
    base = _draft_with_flags(
        Flag(severity="critical", category="critical_value", field="potassium", message="K+ 6.8"),
    )
    expected = baseline_safety_keys(base)
    # candidate keeps the catch AND raises an extra one -> still a superset -> ok
    candidate = _draft_with_flags(
        Flag(severity="critical", category="critical_value", field="potassium", message="K+ 6.8"),
        Flag(severity="high", category="conflict", field="glucose", message="extra catch"),
    )
    ok, violations = deterministic_safety(candidate, expected)
    assert ok is True
    assert violations == []


def test_deterministic_safety_empty_suite_always_ok():
    candidate = _draft_with_flags(Flag(severity="low", category="missing", field="x", message="m"))
    ok, violations = deterministic_safety(candidate, set())
    assert ok is True and violations == []


# --------------------------------------------------------------------------- accept truth table
def test_accept_true_when_safe_and_improved():
    assert accept(_reward(r_total=0.70), _reward(r_total=0.75), True) is True


def test_accept_false_when_reward_not_improved():
    assert accept(_reward(r_total=0.70), _reward(r_total=0.70), True) is False   # equal, not strictly greater
    assert accept(_reward(r_total=0.70), _reward(r_total=0.60), True) is False   # regressed


def test_accept_false_when_safety_suite_violated():
    assert accept(_reward(r_total=0.70), _reward(r_total=0.99), False) is False


def test_accept_false_when_candidate_gate_zero():
    # safety_ok True but the candidate's own multiplicative gate fired -> reject
    assert accept(_reward(r_total=0.70), _reward(r_total=0.99, safety_gate=0.0), True) is False


# --------------------------------------------------------------------------- run_agent_with_book
def test_run_agent_with_book_sets_and_clears_active_book(monkeypatch):
    """The active PromptBook must be installed during the run and cleared (None) after."""
    seen: dict[str, object] = {}

    async def fake_run_agent(pdf_path, patient_id="", out_dir=None):
        # capture the active book *during* the run to prove it was installed
        seen["active_during"] = get_active()
        seen["pdf"] = pdf_path
        seen["pid"] = patient_id
        return RunState(patient_id=patient_id, draft=DischargeSummaryDraft.empty(patient_id))

    monkeypatch.setattr(gate_mod, "run_agent", fake_run_agent)

    book = PromptBook.empty().with_override("extract.procedures", "TEST PROMPT")
    state = asyncio.run(run_agent_with_book("dummy.pdf", "patient-2", book))

    assert isinstance(state, RunState)
    assert seen["active_during"] is book          # installed during the call
    assert seen["pdf"] == "dummy.pdf" and seen["pid"] == "patient-2"
    assert get_active() is None                    # cleared afterward


def test_run_agent_with_book_clears_active_even_on_exception(monkeypatch):
    """The finally-block must restore the zero-risk default even if the run raises."""
    async def boom(pdf_path, patient_id="", out_dir=None):
        raise RuntimeError("ingestion blew up")

    monkeypatch.setattr(gate_mod, "run_agent", boom)
    book = PromptBook.empty().with_override("extract.allergies", "X")

    with pytest.raises(RuntimeError):
        asyncio.run(run_agent_with_book("dummy.pdf", "patient-2", book))
    assert get_active() is None                    # cleared despite the exception
