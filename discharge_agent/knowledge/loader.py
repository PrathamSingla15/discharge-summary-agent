"""Loaders + lookup helpers over the mock knowledge base. Deterministic; no LLM.

Public API (used by tools/guardrails):
  normalize_drug(name)        -> dict(matched, ingredient, drug_class, is_supply, matched_key, score)
  check_interactions(ings)    -> list of {pair, severity, description}
  classify_value(analyte,val) -> dict(level, direction, critical, message)  [critical-value detector]
  expand_abbrev(token)        -> str | None
  high_risk_classes()         -> set[str]
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from discharge_agent.config import KNOWLEDGE_DIR

try:
    from rapidfuzz import fuzz, process
    _HAS_RF = True
except Exception:  # pragma: no cover - rapidfuzz optional
    _HAS_RF = False

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_PREFIX_RE = re.compile(r"\b(tab|tablet|inj|injection|cap|capsule|syp|syrup|ins|t)\.?\b")


def _load(name: str) -> dict:
    data = json.loads((KNOWLEDGE_DIR / name).read_text())
    data.pop("_comment", None)
    return data


@lru_cache(maxsize=1)
def load_drugs() -> dict:
    return _load("drugs.json")


@lru_cache(maxsize=1)
def load_abbreviations() -> dict:
    return _load("abbreviations.json")


@lru_cache(maxsize=1)
def load_interactions() -> dict:
    return _load("interactions.json")


@lru_cache(maxsize=1)
def load_thresholds() -> dict:
    return _load("thresholds.json")


def _entry(e: dict) -> dict:
    return {"ingredient": e.get("ingredient"), "drug_class": e.get("drug_class"), "is_supply": e.get("is_supply", False)}


def normalize_drug(name: str) -> dict:
    """Map a (possibly OCR-garbled) drug name to an ingredient. Fuzzy-matched; unmatched is honest (matched=False)."""
    drugs = load_drugs()
    base = {"input": name, "matched": False, "matched_key": None, "score": 0.0,
            "ingredient": None, "drug_class": None, "is_supply": False}
    raw = (name or "").strip().lower()
    if not raw:
        return base
    if raw in drugs:
        return {**base, "matched": True, "matched_key": raw, "score": 100.0, **_entry(drugs[raw])}
    cleaned = _PREFIX_RE.sub("", raw).strip()
    if cleaned and cleaned in drugs:
        return {**base, "matched": True, "matched_key": cleaned, "score": 96.0, **_entry(drugs[cleaned])}
    if _HAS_RF and (cleaned or raw):
        match = process.extractOne(cleaned or raw, list(drugs.keys()), scorer=fuzz.WRatio, score_cutoff=80)
        if match:
            key, score, _ = match
            return {**base, "matched": True, "matched_key": key, "score": float(score), **_entry(drugs[key])}
    return base


def _atoms(ingredients: list[str]) -> list[str]:
    atoms: list[str] = []
    for ing in ingredients:
        if not ing:
            continue
        low = ing.strip().lower()
        if low and low not in atoms:
            atoms.append(low)
        for part in low.split("+"):
            p = part.strip()
            if p and p not in atoms:
                atoms.append(p)
    return atoms


def check_interactions(ingredients: list[str]) -> list[dict]:
    """Return DDIs among the given ingredient strings (handles combo drugs via '+'-splitting)."""
    inter = load_interactions()
    atoms = _atoms(ingredients)
    found: list[dict] = []
    seen: set[str] = set()
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            key = "|".join(sorted([atoms[i], atoms[j]]))
            if key in inter and key not in seen:
                seen.add(key)
                e = inter[key]
                found.append({"pair": key, "severity": e.get("severity", "moderate"), "description": e.get("description", "")})
    return found


def expand_abbrev(token: str) -> str | None:
    return load_abbreviations().get((token or "").strip().lower())


def _parse_num(value) -> float | None:
    if value is None:
        return None
    m = _NUM_RE.search(str(value))
    return float(m.group()) if m else None


def find_analyte(name: str):
    th = load_thresholds()["analytes"]
    n = (name or "").strip().lower()
    for key, spec in th.items():
        aliases = [a.lower() for a in spec.get("aliases", [])]
        if n == key or n in aliases:
            return key, spec
    for key, spec in th.items():
        for a in spec.get("aliases", []) + [key]:
            if a.lower() in n:
                return key, spec
    return None, None


def classify_value(analyte: str, value) -> dict:
    """Classify a lab/vital against thresholds -> level in {normal, abnormal, critical, unknown}."""
    key, spec = find_analyte(analyte)
    num = _parse_num(value)
    if not spec or num is None:
        return {"analyte": analyte, "level": "unknown", "direction": "", "critical": False, "message": ""}
    level, direction = "normal", ""
    if "low_critical" in spec and num <= spec["low_critical"]:
        level, direction = "critical", "low"
    elif "high_critical" in spec and num >= spec["high_critical"]:
        level, direction = "critical", "high"
    elif "low" in spec and num < spec["low"]:
        level, direction = "abnormal", "low"
    elif "high" in spec and num > spec["high"]:
        level, direction = "abnormal", "high"
    msg = "" if level == "normal" else f"{key} {num}{spec.get('unit', '')} is {direction} ({level})"
    return {"analyte": key, "value": num, "unit": spec.get("unit", ""),
            "level": level, "direction": direction, "critical": level == "critical", "message": msg}


def escalation_rules() -> dict:
    return load_thresholds().get("escalation_rules", {})


def high_risk_classes() -> set[str]:
    return set(escalation_rules().get("unexplained_stop_high_risk_classes", []))
