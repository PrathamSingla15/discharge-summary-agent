"""reviewer.py — SimulatedReviewer ("Dr. Aster"): the hidden, consistent editing policy.

Maps a DischargeSummaryDraft to a doctor_final draft via:
  1. LLM style edits (C1–C3, temp 0, cached, skipped gracefully on LLMError).
  2. Deterministic safety/value enforcement (enforce_safety), always applied LAST.

The reviewer is "hidden" structurally: reviewer.py and reviewer_policy.py are never
imported by the learner (loop-dev's code). The learner sees only the (draft,
doctor_final) pair as DischargeSummaryDraft JSON.

Design note on the style-edit schema
-------------------------------------
The strict ClinicalValue / MedicationEntry schemas have invariants the LLM cannot
reliably satisfy.  We use a LOOSE text-only view: one independent LLM call per list
section, each returning a plain `list[str]`.  Rebuilt sections use
``ClinicalValue.pending_()`` (valid without evidence).

Per-section independence is load-bearing for determinism across prompt mutations:
- Each section's call has its own cache key (prompt = section name + item texts).
- A section whose input is unchanged → identical cache key → cache hit → identical
  output.  A section whose input changed (e.g. allergies 21→7 after a prompt
  mutation) gets one live call; all other sections hit the cache.
- Result: a prompt change that affects only one section cannot perturb the
  reviewer's output for the other six.  The reward delta is clean.

Meds (discharge_medications, medication_changes) are deliberately excluded — their
MedicationEntry sub-fields carry strict invariants the LLM cannot satisfy.
"""
from __future__ import annotations

import json
import logging
from typing import List

from pydantic import BaseModel

from discharge_agent.config import settings
from discharge_agent.llm.client import LLMError, call_structured
from discharge_agent.schemas.clinical import ClinicalValue, DischargeSummaryDraft
from discharge_agent.learning.reviewer_policy import (
    STYLE_SYSTEM_PROMPT,
    ABBREVIATION_MAP,
    enforce_safety,
)

logger = logging.getLogger(__name__)

# The 7 ClinicalValue list sections the LLM style-edit operates on (one call each).
# Meds (discharge_medications, medication_changes) are deliberately excluded.
_STYLE_LIST_SECTIONS: tuple[str, ...] = (
    "principal_diagnoses",
    "secondary_diagnoses",
    "hospital_course",
    "procedures",
    "allergies",
    "follow_up",
    "pending_results",
)


# ---------------------------------------------------------------------------
# Loose per-section LLM schema — a single list[str], no clinical invariants
# ---------------------------------------------------------------------------

class _SectionEditResult(BaseModel):
    """Result of editing ONE list section.

    ``items`` is the edited list of item value texts.  An empty list signals
    "no change requested" — the original section is preserved as-is.
    """
    items: List[str] = []


# Keep the old name as an alias so any external code that imported it still works.
_StyleEditResult = _SectionEditResult


def _section_texts(draft: DischargeSummaryDraft, section: str) -> list[str]:
    """Extract the value text from each ClinicalValue in a list section."""
    items: list[ClinicalValue] = getattr(draft, section, [])
    return [item.value or "" for item in items if item.value is not None]


def _rebuild_section(texts: list[str], field: str) -> list[ClinicalValue]:
    """Rebuild a list section as ClinicalValue.pending_() items from plain strings.

    Status=pending is valid without evidence; the diff aligns items by value text
    and faithfulness uses only the DRAFT side's evidence.
    """
    return [ClinicalValue.pending_(field=field, value=t) for t in texts if t.strip()]


# ---------------------------------------------------------------------------
# SimulatedReviewer
# ---------------------------------------------------------------------------

class SimulatedReviewer:
    """Dr. Aster: a simulated physician reviewer with a hidden, consistent policy.

    Parameters
    ----------
    model:
        Override the LLM model for style edits (default: settings.reviewer_model).
        The reviewer deliberately uses a *different model family* from the agent
        (Gemini vs Claude) to reduce "reviewer-as-target" circularity.
    """

    def __init__(self, model: str | None = None) -> None:
        self.model: str = model or settings.reviewer_model

    async def review(self, draft: DischargeSummaryDraft) -> DischargeSummaryDraft:
        """Apply the full Dr. Aster policy to *draft* and return doctor_final.

        Guarantees:
        - Never mutates the input (deep-copies before any edit).
        - Always applies deterministic safety enforcement (enforce_safety) LAST.
        - If the LLM is unavailable (LLMError), skips style edits gracefully and
          still returns a valid doctor_final with all required safety flags.

        Parameters
        ----------
        draft:
            The Part-1 output to be reviewed.

        Returns
        -------
        DischargeSummaryDraft
            The "doctor-edited" version. Calling twice with identical input yields
            identical output (temp=0 + disk ResponseCache + frozen rubric).
        """
        # Deep-copy: the reviewer never mutates the caller's object.
        working: DischargeSummaryDraft = draft.model_copy(deep=True)

        # Step 1 — Independent per-section LLM style edits (C1–C3).
        # Each section call is isolated → identical section input = cache hit = zero noise.
        working = await self._apply_style_edits(working)

        # Step 2 — Deterministic safety/value enforcement (always runs, always last).
        doctor_final = enforce_safety(working)

        return doctor_final

    async def _apply_style_edits(
        self, draft: DischargeSummaryDraft
    ) -> DischargeSummaryDraft:
        """Apply C1–C3 style edits one section at a time.

        Each of the 7 list sections gets its own independent LLM call so its
        cache key depends only on that section's item texts.  A section that is
        unchanged across prompt mutations hits the cache and produces byte-identical
        output; only the genuinely-changed section fires a live call.

        Per-section LLMError is caught and that section is preserved as-is;
        a failure in one section does not abort the others.
        """
        abbrev_json = json.dumps(ABBREVIATION_MAP, indent=2)

        for section in _STYLE_LIST_SECTIONS:
            texts = _section_texts(draft, section)
            if not texts:
                # Empty section — nothing to edit.
                continue
            try:
                result: _SectionEditResult = await call_structured(
                    prompt=self._build_section_prompt(section, texts, abbrev_json),
                    schema=_SectionEditResult,
                    system=STYLE_SYSTEM_PROMPT,
                    model=self.model,
                    temperature=0.0,
                )
                if result.items:
                    # LLM returned content: replace section with rebuilt pending_ items.
                    setattr(draft, section, _rebuild_section(result.items, section))
                # Empty items = "no change" — keep the original section.
                logger.debug("[reviewer] section '%s' edited (%d→%d items)",
                             section, len(texts), len(result.items) or len(texts))

            except LLMError as exc:
                logger.info(
                    "[reviewer] LLM unavailable for section '%s' (%s) — kept original.",
                    section, exc,
                )
            except Exception as exc:  # noqa: BLE001 — parse/validation failure
                logger.warning(
                    "[reviewer] style-edit failed for section '%s' (%s) — kept original.",
                    section, exc,
                )

        logger.info("[reviewer] per-section style-edit complete (model=%s)", self.model)
        return draft

    def _build_section_prompt(
        self, section: str, texts: list[str], abbrev_json: str
    ) -> str:
        """Build the prompt for editing a SINGLE list section.

        The cache key for this call is determined entirely by (section, texts,
        abbrev_json) — independent of every other section.
        """
        items_json = json.dumps(texts, indent=2)
        return (
            f"You are editing the '{section}' section of a hospital discharge summary.\n"
            "Apply ONLY the style corrections described in the system prompt:\n"
            "  C1 — Consolidate exact duplicates within this section\n"
            "        (e.g. repeated cannula/Foley entries → one representative item;\n"
            "        multiple 'not known' / 'NKDA' / 'NK' allergy entries → one).\n"
            "  C2 — Expand abbreviations per the map below; tighten clinical wording.\n"
            "  C3 — Plain clinical English; reorder for logical flow.\n\n"
            "RULES:\n"
            "  - Return `items` as a list[str] of edited item texts.\n"
            "  - Only drop items that are TRUE duplicates of another item in this list.\n"
            "  - Do NOT invent new items. Do NOT change clinical facts.\n"
            "  - If you make no changes, return the original list unchanged.\n\n"
            f"Abbreviation map:\n{abbrev_json}\n\n"
            f"Items to edit:\n{items_json}"
        )
