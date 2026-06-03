"""Part 2 — learning from doctor edits.

A reflection loop that learns from a simulated clinician's edits to the Part-1 draft,
WITHOUT touching base model weights. The improving artifact is a versioned
``PromptBook`` (discharge_agent.promptbook) + a ``Playbook`` of correction lessons.

Pipeline (one reflective mutation, credit-conscious):
    draft  ──SimulatedReviewer──▶  doctor_final
    (draft, doctor_final) ──RewardScorer──▶  R0 + textual feedback
    R0 + feedback ──Reflector──▶  one PlaybookLesson → PromptBook v1
    PromptBook v1 ──re-run agent once──▶  draft'  ──reviewer──▶ R1
    accept iff SAFETY_GATE stays 1.0 AND R1 > R0   →  before/after report

Importing this package does NOT change Part-1 behavior; the loop installs a PromptBook
explicitly via ``discharge_agent.promptbook.set_active``.
"""
