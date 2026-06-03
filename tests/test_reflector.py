"""Tests for the reflector (discharge_agent.learning.reflector).

These run WITHOUT an API key:

  * ``section_to_module`` maps section names to PromptBook module-ids (diagnoses/meds
    collapse to their shared extractor; everything else -> extract.<section>);
  * with no key, ``call_text`` raises ``LLMError`` and ``propose_mutation`` degrades to a
    no-op lesson whose ``new_prompt_text`` is the *current* prompt (never empty, never a crash);
  * with the LLM monkeypatched to return a ``<NEW_PROMPT>`` payload, a valid in-budget rewrite
    is adopted; an over-budget rewrite falls back to the current prompt.
"""
from __future__ import annotations

import asyncio

import pytest

import discharge_agent.learning.reflector as reflector_mod
from discharge_agent.learning.reflector import propose_mutation, section_to_module
from discharge_agent.learning.schemas import DraftDiff, RewardResult, SectionReward
from discharge_agent.promptbook import PromptBook, current_prompt


# --------------------------------------------------------------------------- section_to_module
def test_section_to_module_simple_sections():
    assert section_to_module("procedures") == "extract.procedures"
    assert section_to_module("allergies") == "extract.allergies"
    assert section_to_module("hospital_course") == "extract.hospital_course"
    assert section_to_module("follow_up") == "extract.follow_up"


def test_section_to_module_collapsed_extractors():
    assert section_to_module("principal_diagnoses") == "extract.diagnoses"
    assert section_to_module("secondary_diagnoses") == "extract.diagnoses"
    assert section_to_module("discharge_medications") == "extract.medications"
    assert section_to_module("medication_changes") == "extract.medications"


# --------------------------------------------------------------------------- fixtures
def _reward_weakest(section: str, *, faith: float = 0.5) -> RewardResult:
    """A RewardResult whose weakest section (lowest r_section) is ``section``."""
    return RewardResult(
        r_total=0.7,
        per_section={
            "hospital_course": SectionReward(section="hospital_course", r_section=0.95,
                                             faithfulness=0.95, completeness=0.95, edit_burden=0.05),
            section: SectionReward(section=section, r_section=0.40,
                                   faithfulness=faith, completeness=0.6, edit_burden=0.4),
        },
        feedback=f"{section}: collapsed a specific item to a vague one [faithfulness loss]",
    )


# --------------------------------------------------------------------------- no-key graceful path
def test_propose_mutation_no_key_returns_noop_with_current_prompt(monkeypatch):
    """With no API key, call_text raises LLMError -> a no-op lesson keeping the current prompt."""
    monkeypatch.setattr(reflector_mod.settings, "openrouter_api_key", "", raising=False)

    book = PromptBook.empty()
    reward = _reward_weakest("procedures")
    diff = DraftDiff()

    lesson = asyncio.run(propose_mutation(diff, reward, book=book, iteration=1))

    assert lesson.module == "extract.procedures"
    # the no-op keeps the live Part-1 prompt verbatim (never empty)
    assert lesson.new_prompt_text == current_prompt(book, "extract.procedures")
    assert lesson.new_prompt_text.strip() != ""
    assert "no mutation applied" in lesson.diagnosis.lower()


# --------------------------------------------------------------------------- mocked-LLM success
def test_propose_mutation_adopts_growing_rewrite_within_absolute_floor(monkeypatch):
    """A SHORT prompt + a ~150-char rewrite that GROWS it must be ADOPTED, not rejected.

    Regression test for the absolute-floor budget: the _SECTION_GUIDANCE prompts are tiny
    (~100-130 chars), so a pure 1.10x cap allowed only ~10-13 chars of headroom and blocked
    every legitimate surgical clinical instruction. The MIN_HEADROOM floor (=160) gives short
    prompts room for one sentence. ``extract.allergies`` is ~118 chars; a 150-char rewrite is
    OVER the old 1.10x cap (~129) but WITHIN the new floor cap (~278), so it must apply.
    """
    book = PromptBook.empty()
    reward = _reward_weakest("allergies")
    cur = current_prompt(book, "extract.allergies")
    # A genuinely useful, longer surgical instruction (a clinical sentence). ~150 chars, and
    # crucially LONGER than the current prompt — the case the relative-only cap wrongly blocked.
    new_text = (
        "Capture each documented allergy verbatim, including 'not known'/'NKDA' exactly as "
        "written; consolidate repeated OCR variants of the same allergen into one entry."
    )
    assert len(new_text) > len(cur)                  # the rewrite grows the prompt
    assert len(new_text) > int(len(cur) * 1.10)      # ... past the OLD relative-only cap

    async def fake_call_text(prompt, system=None, model=None, temperature=0.2, timeout=None):
        return f"DIAGNOSIS: allergies lose verbatim detail.\n<NEW_PROMPT>\n{new_text}\n</NEW_PROMPT>"

    monkeypatch.setattr(reflector_mod, "call_text", fake_call_text)

    lesson = asyncio.run(propose_mutation(DraftDiff(), reward, book=book, iteration=2))
    assert lesson.module == "extract.allergies"
    assert lesson.new_prompt_text == new_text        # the growing rewrite was ADOPTED
    assert lesson.new_prompt_text != cur
    assert "verbatim" in lesson.diagnosis.lower()
    assert lesson.iteration == 2


def test_propose_mutation_falls_back_when_over_budget(monkeypatch):
    book = PromptBook.empty()
    reward = _reward_weakest("allergies")
    cur = current_prompt(book, "extract.allergies")
    bloated = cur + ("x" * 500)  # genuinely bloated: far past even the absolute-floor cap

    async def fake_call_text(prompt, system=None, model=None, temperature=0.2, timeout=None):
        return f"DIAGNOSIS: x.\n<NEW_PROMPT>\n{bloated}\n</NEW_PROMPT>"

    monkeypatch.setattr(reflector_mod, "call_text", fake_call_text)

    lesson = asyncio.run(propose_mutation(DraftDiff(), reward, book=book, iteration=1))
    assert lesson.module == "extract.allergies"
    # over-budget rewrite rejected -> current prompt kept verbatim
    assert lesson.new_prompt_text == cur
    assert "budget" in lesson.diagnosis.lower()


def test_propose_mutation_falls_back_when_degenerate(monkeypatch):
    book = PromptBook.empty()
    reward = _reward_weakest("procedures")
    cur = current_prompt(book, "extract.procedures")

    async def fake_call_text(prompt, system=None, model=None, temperature=0.2, timeout=None):
        return "DIAGNOSIS: x.\n<NEW_PROMPT>\nshort\n</NEW_PROMPT>"  # < MIN_PROMPT_CHARS

    monkeypatch.setattr(reflector_mod, "call_text", fake_call_text)

    lesson = asyncio.run(propose_mutation(DraftDiff(), reward, book=book, iteration=1))
    assert lesson.new_prompt_text == cur
    assert "degenerate" in lesson.diagnosis.lower()


def test_propose_mutation_no_per_section_is_safe(monkeypatch):
    """An empty per_section must not crash; it returns a no-op on a stable module."""
    monkeypatch.setattr(reflector_mod.settings, "openrouter_api_key", "", raising=False)
    lesson = asyncio.run(propose_mutation(DraftDiff(), RewardResult(), book=PromptBook.empty(), iteration=1))
    assert lesson.new_prompt_text.strip() != ""
    assert lesson.module.startswith("extract.")
