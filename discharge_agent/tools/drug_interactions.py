"""drug_interaction_lookup: the MOCK external DDI service (Req 7).

This is retrieval against an external reference (knowledge.check_interactions over a
mock DDI DB), NOT the LLM's parametric memory — LLMs are known to miss interactions.
The agent decides when to call it (after the med list is assembled / a new high-risk
drug appears). A non-empty result is a safety surface the loop should escalate.
"""
from __future__ import annotations

from discharge_agent.contracts import ToolResult
from discharge_agent.knowledge import check_interactions, normalize_drug
from discharge_agent.schemas import MedicationEntry, RunState
from discharge_agent.tools._common import log


def _ingredients_from_entries(entries: list[MedicationEntry]) -> list[str]:
    """Normalize each med entry to its RxNorm ingredient (mappable, non-supply only)."""
    ings: list[str] = []
    for m in entries:
        ing = m.rxnorm_ingredient
        if ing is None and m.name and m.name.value:
            ing = normalize_drug(m.name.value).get("ingredient")
        if ing and ing not in ings:
            ings.append(ing)
    return ings


async def drug_interaction_lookup(state: RunState, drugs: list[str] | None = None, **_: object) -> ToolResult:
    """Look up pairwise interactions among `drugs` (ingredient or brand names).

    If `drugs` is None, the ingredient list is derived from the current discharge
    medications. Returns the list of interactions (empty_ when none found).
    """
    try:
        if drugs is None:
            ingredients = _ingredients_from_entries(state.draft.discharge_medications)
        else:
            ingredients = []
            for d in drugs:
                ing = normalize_drug(d).get("ingredient") or (d or "").strip().lower()
                if ing and ing not in ingredients:
                    ingredients.append(ing)

        if len(ingredients) < 2:
            return ToolResult.empty_(message="fewer than two mappable drugs; no interaction check possible",
                                     ingredients=ingredients)

        interactions = check_interactions(ingredients)
        log("drug_interaction_lookup drugs=%d ingredients=%s -> %d interaction(s)",
            len(ingredients), ingredients, len(interactions))
        if not interactions:
            return ToolResult.empty_(message="no interactions found", ingredients=ingredients)
        # surface the worst severity for the loop's escalation decision
        order = {"minor": 0, "moderate": 1, "major": 2}
        worst = max((i.get("severity", "moderate") for i in interactions), key=lambda s: order.get(s, 1))
        return ToolResult.ok_(data=interactions, ingredients=ingredients, count=len(interactions),
                              max_severity=worst)
    except Exception as e:
        return ToolResult.error_(message=f"drug_interaction_lookup failed: {e}")
