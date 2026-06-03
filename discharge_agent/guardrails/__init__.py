"""Guardrails: no-fabrication & no-omission defense-in-depth (design.md §5.5).

Each guardrail takes a RunState, mutates it in place (adds Flags/Conflicts, downgrades unverifiable
values to `pending`), and returns it. Deterministic gates are sync; LLM-backed gates are async and
degrade gracefully (skip + note) when no LLM is available.

Hard rules enforced here:
  - downgrade, don't delete  (an unverifiable value becomes `pending` + flag, never dropped)
  - flag, don't resolve      (conflicts/safety items are surfaced for the clinician)
  - never fabricate          (no guardrail ever invents or upgrades a value)
"""
from discharge_agent.guardrails._common import iter_clinical_values
from discharge_agent.guardrails.citation import citation_check
from discharge_agent.guardrails.conflict import conflict_detection
from discharge_agent.guardrails.critical_value import critical_value_detector
from discharge_agent.guardrails.entailment import entailment_gate
from discharge_agent.guardrails.injection import sanitize_source_text
from discharge_agent.guardrails.omission import anti_omission_sweep

__all__ = [
    "iter_clinical_values",
    "citation_check",
    "entailment_gate",
    "anti_omission_sweep",
    "conflict_detection",
    "critical_value_detector",
    "sanitize_source_text",
]
