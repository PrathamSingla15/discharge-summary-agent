"""dataset.py — helpers to load the baseline draft and build (draft, edited) pairs.

Used by the orchestrator (run_learning.py / evaluate.py) to assemble training
signal for the reflection loop.  Kept intentionally small: the real complexity
lives in SimulatedReviewer.
"""
from __future__ import annotations

from pathlib import Path

from discharge_agent.schemas.clinical import DischargeSummaryDraft

# Avoid a circular import: import SimulatedReviewer only as a type annotation.
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from discharge_agent.learning.reviewer import SimulatedReviewer


def load_baseline_draft(patient_id: str = "patient-2") -> DischargeSummaryDraft:
    """Load the Part-1 output for *patient_id* as a DischargeSummaryDraft.

    Parameters
    ----------
    patient_id:
        Subdirectory name under OUTPUT_DIR (default ``"patient-2"``).

    Returns
    -------
    DischargeSummaryDraft
        The validated Part-1 baseline draft.

    Raises
    ------
    FileNotFoundError
        If the discharge_summary.json for the patient does not exist.
    """
    # Import lazily so monkeypatching discharge_agent.config.OUTPUT_DIR in tests works.
    import discharge_agent.config as _config
    path: Path = _config.OUTPUT_DIR / patient_id / "discharge_summary.json"
    return DischargeSummaryDraft.model_validate_json(path.read_text())


async def build_pair(
    draft: DischargeSummaryDraft,
    reviewer: "SimulatedReviewer",
) -> tuple[DischargeSummaryDraft, DischargeSummaryDraft]:
    """Build a (draft, doctor_final) pair by running the reviewer.

    The returned tuple is ``(draft, await reviewer.review(draft))``.  The
    original *draft* is never mutated (reviewer.review() deep-copies it).

    Parameters
    ----------
    draft:
        The baseline (Part-1 output) draft.
    reviewer:
        A SimulatedReviewer instance (already configured with the desired model).

    Returns
    -------
    tuple[DischargeSummaryDraft, DischargeSummaryDraft]
        ``(draft, doctor_final)``
    """
    doctor_final = await reviewer.review(draft)
    return (draft, doctor_final)
