"""Mock clinical knowledge base (drug normalization, interactions, critical-value thresholds)."""
from discharge_agent.knowledge.loader import (
    check_interactions,
    classify_value,
    escalation_rules,
    expand_abbrev,
    find_analyte,
    high_risk_classes,
    load_abbreviations,
    load_drugs,
    load_interactions,
    load_thresholds,
    normalize_drug,
)

__all__ = [
    "check_interactions", "classify_value", "escalation_rules", "expand_abbrev", "find_analyte",
    "high_risk_classes", "load_abbreviations", "load_drugs", "load_interactions", "load_thresholds",
    "normalize_drug",
]
