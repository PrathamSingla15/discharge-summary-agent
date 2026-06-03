"""The reflector: one GEPA/Reflexion-style surgical prompt mutation (design_part2.md §4, §6.4).

Mirrors the TradeBench ``reflection.py`` shape, specialised to this repo:
the reflector reads the reward breakdown + the deterministic textual diff-feedback +
the current prompt for the WEAKEST module, and asks a stronger LLM for

  (a) a ONE-sentence diagnosis of the single worst weakness, and
  (b) a SURGICAL improved prompt for that one module,

under three TradeBench guard-rails that make the edit safe:

  * **length budget**: the rewrite stays within the current length plus a per-prompt cap
    (the larger of 1.10x or an absolute ~160-char floor — short modular prompts need room);
  * **no rigid quotas**: never "always emit N items" — those froze the TradeBench agent;
  * **fallback to prior**: a degenerate (empty / too-short / too-long) rewrite, or any
    ``LLMError``, falls back to the *current* prompt text, so the loop never crashes and
    a bad reflection is a no-op rather than a regression.

The operative output is ``PlaybookLesson.new_prompt_text`` — the full replacement prompt the
orchestrator installs as a PromptBook override. Everything else on the lesson is the
human-readable, auditable rationale (diagnosis, axis, provenance).
"""
from __future__ import annotations

import logging
import re

from discharge_agent.config import settings
from discharge_agent.learning.schemas import DraftDiff, PlaybookLesson, RewardResult, SectionReward
from discharge_agent.llm.client import LLMError, call_text
from discharge_agent.promptbook import PromptBook, current_prompt, resolve_defaults

logger = logging.getLogger("discharge_agent.learning.reflector")

# A rewrite may grow the prompt by at most this factor (TradeBench's 1.10x budget) OR by an
# absolute headroom floor, whichever is larger. TradeBench's 1.10x worked because its system
# prompts were thousands of chars; our modular _SECTION_GUIDANCE strings are tiny (~100-130
# chars), where a pure RELATIVE cap allows only ~10-13 chars of headroom — too little for a
# surgical clinical instruction (e.g. "consolidate repeated mentions of one procedure into a
# single entry"). The absolute floor gives short prompts room for one sentence while keeping
# large prompts bounded by the relative factor.
LENGTH_BUDGET = 1.10
MIN_HEADROOM = 160  # ~ one clinical sentence of absolute headroom for short prompts
# Below this many characters a "rewrite" is degenerate (the model returned a stub).
MIN_PROMPT_CHARS = 20


def _budget_chars(cur_len: int) -> int:
    """The max allowed rewrite length: the larger of the relative cap and the absolute floor.

    Used identically by the meta-prompt (the number we SHOW the reflector) and the over-budget
    guard (the number we ENFORCE), so the two can never drift apart.
    """
    return max(int(cur_len * LENGTH_BUDGET), cur_len + MIN_HEADROOM)

# Sections whose extraction lives in a shared extract module rather than ``extract.<section>``.
# (principal/secondary diagnoses are one extractor; medications one extractor.)
_SECTION_MODULE_OVERRIDES: dict[str, str] = {
    "principal_diagnoses": "extract.diagnoses",
    "secondary_diagnoses": "extract.diagnoses",
    "discharge_medications": "extract.medications",
    "medication_changes": "extract.medications",
}


def section_to_module(section: str) -> str:
    """Map a draft section name to the PromptBook module-id whose prompt governs it.

    e.g. ``"procedures" -> "extract.procedures"``; the diagnoses sections collapse to the
    single ``extract.diagnoses`` extractor; medications to ``extract.medications``; the
    per-leaf demographic sections (``demographics.name`` etc.) collapse to the single
    ``extract.demographics`` extractor. Anything else defaults to ``extract.<section>``.
    """
    s = (section or "").strip()
    if s in _SECTION_MODULE_OVERRIDES:
        return _SECTION_MODULE_OVERRIDES[s]
    # Demographic leaves (e.g. "demographics.age") all share the one demographics extractor.
    if s.startswith("demographics"):
        return "extract.demographics"
    return f"extract.{s}"


def _weakest_section(reward: RewardResult) -> tuple[str, SectionReward | None]:
    """Pick the weakest section (lowest ``r_section``) that maps to a real prompt module.

    The reflector spends its single mutation on the module with the most headroom — the
    GEPA "diagnose the largest weakness" move. Ties (common when several sections are at
    1.0) break toward the section whose worst individual quality axis is lowest, so we
    still target something with a real signal rather than an alphabetical accident.

    Sections whose ``section_to_module`` maps to a module-id the PromptBook does not know
    are skipped: the reflector can only mutate a tunable prompt site (e.g. there is no
    standalone medication_changes extractor — it shares ``extract.medications``).
    """
    if not reward.per_section:
        return "", None

    known = set(resolve_defaults().keys())

    def worst_axis(sr: SectionReward) -> float:
        # edit_burden is "lower is better"; fold it in as (1 - edit_burden) so all three
        # are comparable as "higher is better" and the min is the true weakest axis.
        return min(sr.faithfulness, sr.completeness, 1.0 - sr.edit_burden)

    tunable = {
        name: sr for name, sr in reward.per_section.items()
        if section_to_module(name) in known
    }
    if not tunable:
        return "", None
    section, sr = min(
        tunable.items(),
        key=lambda kv: (round(kv[1].r_section, 6), worst_axis(kv[1])),
    )
    return section, sr


def _dominant_axis(sr: SectionReward | None) -> str:
    """Which reward axis is weakest for this section (labels the lesson)."""
    if sr is None:
        return ""
    candidates = {
        "faithfulness": sr.faithfulness,
        "completeness": sr.completeness,
        "edit_burden": 1.0 - sr.edit_burden,  # higher-is-better view
    }
    return min(candidates, key=candidates.get)


def _section_breakdown(reward: RewardResult) -> str:
    """A compact per-section table for the meta-prompt (the GEPA credit-assignment signal)."""
    if not reward.per_section:
        return "(no per-section breakdown)"
    lines = ["section                  r_sec  faith  compl  edit_b  match"]
    for name, sr in sorted(reward.per_section.items(), key=lambda kv: kv[1].r_section):
        lines.append(
            f"{name[:24]:24s} {sr.r_section:5.3f}  {sr.faithfulness:5.3f}  "
            f"{sr.completeness:5.3f}  {sr.edit_burden:5.3f}  {sr.section_match_rate:5.3f}"
        )
    return "\n".join(lines)


def _extract_new_prompt(raw: str) -> str:
    """Pull the rewritten prompt out of the reflector's response.

    Strategy (TradeBench): prefer the text between ``<NEW_PROMPT>`` and ``</NEW_PROMPT>``;
    fall back to the first fenced code block; fall back to the whole stripped response.
    """
    m = re.search(r"<NEW_PROMPT>\s*(.*?)\s*</NEW_PROMPT>", raw, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    fenced = re.search(r"```(?:[a-zA-Z]*\n)?(.*?)```", raw, flags=re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    return raw.strip()


def _extract_diagnosis(raw: str, fallback: str) -> str:
    """Pull the one-sentence diagnosis (a ``DIAGNOSIS:`` line) out of the response."""
    m = re.search(r"DIAGNOSIS:\s*(.+)", raw)
    if m:
        return m.group(1).strip().splitlines()[0].strip()[:300]
    return fallback


_REFLECTOR_SYSTEM = """\
You are a senior prompt engineer performing reflective optimisation on ONE extraction
prompt module of a clinical discharge-summary agent. You are NOT the agent; you produce
ONE rewritten prompt per call.

The agent reads a patient's scanned notes and extracts a structured draft, under a hard
safety invariant: NEVER fabricate a value, NEVER silently omit one, FLAG the unknown.
A simulated clinician then edits the draft; the edits are the learning signal. Your job is
to amend this one module's prompt so future drafts need fewer edits on its section, WITHOUT
ever weakening the safety invariant.

The reward has three quality axes (a separate deterministic safety gate, which you must
never trade against, dominates them all):
  - faithfulness: preserved clinical detail; collapsing "IV Meropenem 1 g q8h" to
    "antibiotics" or dropping a dose/route/frequency LOSES faithfulness.
  - completeness: recall of DISTINCT clinical facts; only true duplicates are safe to drop.
  - edit_burden:  how much the clinician had to change (lower is better).

Non-negotiable constraints:
  1. SURGICAL EDITS ONLY. The smallest change that addresses the largest diagnosed weakness
     wins. Amend a phrase, add ONE caution; do not restructure or re-theme the prompt.
  2. LENGTH BUDGET: the new prompt MUST stay within the stated character budget (about the
     current length plus up to ~160 chars, whichever is larger). Make the smallest surgical
     change that fits; drop redundant words before exceeding the cap.
  3. NO RIGID QUOTAS. Never write "always extract N items", "list at least K", "every
     section must have X". Quotas make the agent fabricate or freeze. Use CONDITIONAL,
     source-grounded guidance instead ("when the note records a dose, capture it verbatim").
  4. PRESERVE the safety invariant and the module's intent: never instruct the agent to
     assert un-sourced content as fact, to omit, or to stop flagging.

Output contract (exactly this order, nothing after the closing tag):
  DIAGNOSIS: <one sentence naming the single worst weakness>
  <NEW_PROMPT>
  <the complete rewritten prompt text for this one module>
  </NEW_PROMPT>
"""


def _build_meta_prompt(
    *,
    module_id: str,
    section: str,
    cur_prompt: str,
    reward: RewardResult,
    diff: DraftDiff,
    trace_text: str,
    iteration: int,
) -> str:
    """Compose the user message: the reward signal + the diff feedback + the prompt to fix."""
    cur_chars = len(cur_prompt)
    budget = _budget_chars(cur_chars)  # the SAME cap the over-budget guard enforces
    sec_diff = diff.sections.get(section)
    sec_note = sec_diff.note if sec_diff else ""

    parts: list[str] = []
    parts.append(f"## Reflection iteration: {iteration}")
    parts.append(f"## Target module: {module_id}  (governs draft section '{section}')")
    parts.append("")
    parts.append("## Length budget")
    parts.append(
        f"Current prompt: {cur_chars} chars. Maximum for your rewrite: {budget} chars "
        "(about the current length plus up to ~160 chars, whichever is larger). Stay within "
        "this character budget; make the smallest surgical change that fits."
    )
    parts.append("")
    parts.append("## Reward summary (this draft vs the clinician's edited final)")
    parts.append(reward.summary_line())
    parts.append("")
    parts.append("## Per-section reward breakdown (lowest first)")
    parts.append(_section_breakdown(reward))
    parts.append("")
    if sec_note:
        parts.append(f"## Dominant edit on '{section}'")
        parts.append(sec_note)
        parts.append("")
    parts.append("## Auto-derived edit feedback (what the clinician changed, per section)")
    parts.append(reward.feedback or "(no textual feedback)")
    parts.append("")
    if trace_text:
        parts.append("## Trace excerpt (how the agent extracted this section)")
        parts.append(trace_text[:2000])
        parts.append("")
    parts.append(f"## Current prompt for {module_id} (the prompt to improve)")
    parts.append("```")
    parts.append(cur_prompt)
    parts.append("```")
    parts.append("")
    parts.append(
        "## Your task\n"
        f"Diagnose the single most-impactful weakness in how '{section}' is extracted, then make the "
        "smallest surgical edit to the prompt above that reduces it — within the length budget, with no "
        "rigid quotas, preserving the safety invariant and the module's intent. Output the DIAGNOSIS line "
        "then the rewritten prompt between <NEW_PROMPT> and </NEW_PROMPT>."
    )
    return "\n".join(parts)


def _noop_lesson(
    *, module_id: str, section: str, cur_prompt: str, axis: str, iteration: int, reason: str
) -> PlaybookLesson:
    """A safe no-op: keep the current prompt verbatim and record why we skipped."""
    return PlaybookLesson(
        module=module_id,
        diagnosis=f"No mutation applied to '{section}': {reason}.",
        corrected_behavior="(unchanged — prompt kept as-is)",
        new_prompt_text=cur_prompt,
        axis=axis,
        safety_relevant=False,
        provenance=f"patient-2 / iter {iteration}",
        iteration=iteration,
    )


async def propose_mutation(
    diff: DraftDiff,
    reward: RewardResult,
    *,
    book: PromptBook,
    trace_text: str = "",
    iteration: int = 1,
    model: str | None = None,
) -> PlaybookLesson:
    """Reflect on the reward + diff and return ONE surgical ``PlaybookLesson``.

    Picks the weakest module, asks the reflector LLM for a length-budgeted surgical rewrite,
    and falls back to the current prompt (a no-op lesson) on any degeneracy or ``LLMError`` —
    so a poor or unavailable reflection never crashes or regresses the loop.
    """
    section, sr = _weakest_section(reward)
    if not section:
        # No per-section signal at all — nothing to target; no-op on a stable module.
        module_id = "extract.hospital_course"
        return _noop_lesson(
            module_id=module_id, section="hospital_course",
            cur_prompt=current_prompt(book, module_id), axis="", iteration=iteration,
            reason="reward carried no per-section breakdown",
        )

    module_id = section_to_module(section)
    axis = _dominant_axis(sr)
    cur_prompt = current_prompt(book, module_id)

    meta_prompt = _build_meta_prompt(
        module_id=module_id, section=section, cur_prompt=cur_prompt,
        reward=reward, diff=diff, trace_text=trace_text, iteration=iteration,
    )

    try:
        raw = await call_text(
            meta_prompt,
            system=_REFLECTOR_SYSTEM,
            model=model or settings.reflector_model,
            temperature=0.2,
        )
    except LLMError as e:
        logger.warning("[REFLECTOR] LLM unavailable (%s); emitting no-op lesson", e)
        return _noop_lesson(
            module_id=module_id, section=section, cur_prompt=cur_prompt, axis=axis,
            iteration=iteration, reason=f"reflector LLM call failed ({type(e).__name__})",
        )

    new_prompt = _extract_new_prompt(raw)
    diagnosis = _extract_diagnosis(raw, fallback=f"Weakest section '{section}' on the {axis} axis.")

    # --- TradeBench degeneracy guards: empty / too-short / over-budget -> fall back to prior.
    max_chars = _budget_chars(len(cur_prompt))  # the SAME cap shown to the reflector
    if not new_prompt or len(new_prompt) < MIN_PROMPT_CHARS:
        logger.warning("[REFLECTOR] rewrite too short (%d chars); keeping current prompt", len(new_prompt))
        return _noop_lesson(
            module_id=module_id, section=section, cur_prompt=cur_prompt, axis=axis,
            iteration=iteration, reason=f"rewrite was degenerate ({len(new_prompt)} chars)",
        )
    if len(new_prompt) > max_chars:
        logger.warning(
            "[REFLECTOR] rewrite over budget (%d > %d chars); keeping current prompt",
            len(new_prompt), max_chars,
        )
        return _noop_lesson(
            module_id=module_id, section=section, cur_prompt=cur_prompt, axis=axis,
            iteration=iteration, reason=f"rewrite exceeded the length budget ({len(new_prompt)}>{max_chars} chars)",
        )

    return PlaybookLesson(
        module=module_id,
        diagnosis=diagnosis,
        corrected_behavior="surgical prompt rewrite (see new_prompt_text)",
        new_prompt_text=new_prompt,
        axis=axis,
        safety_relevant=(axis == "faithfulness"),
        provenance=f"patient-2 / iter {iteration}",
        iteration=iteration,
    )


__all__ = ["section_to_module", "propose_mutation", "LENGTH_BUDGET"]
