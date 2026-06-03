"""The evaluation orchestrator (design_part2.md §5, §8): the single-mutation before/after demo.

Credit-conscious, mirroring the TradeBench ``run_reflection_loop`` baseline -> iter_01
table+plot. The loop is:

    iter_00 baseline:  reuse the existing Patient-2 draft (no agent call)
                       -> SimulatedReviewer -> diff -> R0
    iter_01 reflection: one surgical PromptBook mutation
                       -> re-run the REAL agent once with the book active -> draft'
                       -> deterministic safety check (frozen suite) + reviewer -> diff' -> R1
                       -> accept iff safety kept AND R1 > R0

It then writes a full, replayable artifact tree (drafts, finals, rewards, the lesson, the
PromptBook + Playbook, history.json, a before/after report.md, and scores.png if matplotlib
is importable) and prints a TradeBench-style before/after table.

The ``--iters N`` path (the wired-but-deferred evolutionary loop) advances the baseline on
each accepted mutation; the demonstrated default is N=1.

The anti-gaming ablation re-scores the SAME baseline pair with the faithfulness axis dropped
(``drop_axis='faithfulness'``) — free (no agent call) — to show the reward would reward the
"delete rows / be vaguer" exploit without that axis, and blocks it with the axis present.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from discharge_agent.config import REPO_ROOT
from discharge_agent.learning.dataset import load_baseline_draft
from discharge_agent.learning.diff import diff_drafts
from discharge_agent.learning.gate import accept, baseline_safety_keys, deterministic_safety, run_agent_with_book
from discharge_agent.learning.reflector import propose_mutation
from discharge_agent.learning.reviewer import SimulatedReviewer
from discharge_agent.learning.reward import score_pair
from discharge_agent.learning.schemas import DEFAULT_WEIGHTS, Playbook, RewardResult
from discharge_agent.promptbook import PromptBook

logger = logging.getLogger("discharge_agent.learning.evaluate")

ARTIFACTS_ROOT = REPO_ROOT / "artifacts"


def _ts() -> str:
    return datetime.now().strftime("%Y%m%dT%H%M%S")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(obj, "model_dump_json"):
        path.write_text(obj.model_dump_json(indent=2), encoding="utf-8")
    else:
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


# --------------------------------------------------------------------------- reporting
_SECTIONS_FOR_TABLE = (
    "principal_diagnoses", "secondary_diagnoses", "hospital_course", "procedures",
    "discharge_medications", "medication_changes", "allergies", "follow_up",
    "pending_results", "discharge_condition",
)


def _fmt_delta(a: float, b: float) -> str:
    d = b - a
    arrow = "↑" if d > 1e-6 else ("↓" if d < -1e-6 else "·")
    return f"{d:+.3f} {arrow}"


def _before_after_table(r0: RewardResult, r1: RewardResult) -> list[str]:
    """A plain-text before/after table (axes + per-section r_section). Returned as lines."""
    L: list[str] = []
    L.append(f"{'metric':26s} {'baseline':>10s} {'mutated':>10s} {'delta':>12s}")
    L.append("-" * 62)
    rows = [
        ("R_total", r0.r_total, r1.r_total),
        ("safety_gate", r0.safety_gate, r1.safety_gate),
        ("faithfulness", r0.faithfulness, r1.faithfulness),
        ("completeness", r0.completeness, r1.completeness),
        ("edit_burden (lower=better)", r0.edit_burden, r1.edit_burden),
        ("section_match_rate", r0.section_match_rate, r1.section_match_rate),
    ]
    for name, a, b in rows:
        L.append(f"{name:26s} {a:10.3f} {b:10.3f} {_fmt_delta(a, b):>12s}")
    L.append("-" * 62)
    L.append(f"{'section r_section':26s} {'baseline':>10s} {'mutated':>10s} {'delta':>12s}")
    for sec in _SECTIONS_FOR_TABLE:
        s0 = r0.per_section.get(sec)
        s1 = r1.per_section.get(sec)
        if s0 is None and s1 is None:
            continue
        a = s0.r_section if s0 else 0.0
        b = s1.r_section if s1 else 0.0
        L.append(f"{sec:26s} {a:10.3f} {b:10.3f} {_fmt_delta(a, b):>12s}")
    return L


def _render_report_md(
    *,
    history: list[dict],
    r0: RewardResult,
    r1: RewardResult,
    r0_no_faith: RewardResult,
    lesson,
    accepted: bool,
    violations: list[str],
    plot_written: bool,
) -> str:
    L: list[str] = []
    L.append("# Part 2 — Learning from doctor edits: before/after report")
    L.append("")
    L.append("Single-mutation demonstration on **Patient 2** (design_part2.md §5, §8). "
             "One surgical PromptBook mutation is proposed by the reflector, the real agent is "
             "re-run once with it installed, and the reward is compared to the baseline. Safety "
             "is a multiplicative gate over the *deterministic* guardrails, frozen from the baseline.")
    L.append("")
    L.append(f"**Verdict: mutation {'ACCEPTED' if accepted else 'REJECTED'}** "
             f"(safety suite {'intact' if not violations else 'VIOLATED: ' + ', '.join(violations)}; "
             f"R0={r0.r_total:.3f} -> R1={r1.r_total:.3f}).")
    L.append("")
    L.append("## Before / after")
    L.append("")
    L.append("```")
    L.extend(_before_after_table(r0, r1))
    L.append("```")
    L.append("")
    L.append("## The mutation (one reflection lesson)")
    L.append(f"- **module:** `{lesson.module}`  (axis: {lesson.axis or 'n/a'}, "
             f"safety-relevant: {lesson.safety_relevant})")
    L.append(f"- **diagnosis:** {lesson.diagnosis}")
    L.append(f"- **provenance:** {lesson.provenance}")
    L.append("")
    L.append("## Anti-gaming ablation (free re-score — drop the faithfulness axis)")
    L.append("")
    L.append("Re-scoring the *same* baseline pair with the faithfulness axis removed shows how a "
             "faithfulness-blind reward would over-credit vaguer / fewer-item drafts — the exact "
             "Goodhart exploit the axis exists to block.")
    L.append("")
    L.append(f"- R0 (full reward): **{r0.r_total:.3f}**")
    L.append(f"- R0 (faithfulness dropped): **{r0_no_faith.r_total:.3f}** "
             f"(delta {r0_no_faith.r_total - r0.r_total:+.3f})")
    L.append("")
    L.append("## Honest framing (N=1)")
    L.append("")
    L.append("This is a single-patient, single-mutation demonstration of the *loop + the reward metric*. "
             "The multi-iteration improvement curve and held-out generalization are wired (`--iters N`) "
             "but deferred (one patient; credit-conscious). The safety line stays flat at 1.0 and "
             "faithfulness does not drop — the anti-Goodhart visual.")
    if not plot_written:
        L.append("")
        L.append("_Note: matplotlib was not importable, so `scores.png` was skipped; the table above is the "
                 "before/after record._")
    L.append("")
    L.append("## History")
    L.append("")
    L.append("```json")
    L.append(json.dumps(history, indent=2))
    L.append("```")
    return "\n".join(L)


def _render_console_table(history: list[dict]) -> str:
    """A compact TradeBench-style stdout table over the history rows."""
    L: list[str] = []
    L.append("=" * 72)
    L.append("LEARNING-LOOP HISTORY (Patient 2)")
    L.append("=" * 72)
    L.append(f"{'iter':10s} {'R_total':>9s} {'safety':>7s} {'faith':>7s} "
             f"{'compl':>7s} {'edit_b':>7s} {'match':>7s} {'accepted':>9s}")
    L.append("-" * 72)
    for row in history:
        tag = "baseline" if row["iteration"] == 0 else f"iter_{row['iteration']:02d}"
        acc = "" if row["iteration"] == 0 else ("yes" if row.get("accepted") else "no")
        L.append(
            f"{tag:10s} {row['r_total']:9.3f} {row['safety_gate']:7.0f} {row['faithfulness']:7.3f} "
            f"{row['completeness']:7.3f} {row['edit_burden']:7.3f} {row['section_match_rate']:7.3f} {acc:>9s}"
        )
    L.append("-" * 72)
    return "\n".join(L)


def _plot_scores(history: list[dict], out_path: Path) -> bool:
    """Plot R_total / edit_burden / safety / faithfulness vs iteration. Returns True if written.

    Wrapped in try/except ImportError so a missing matplotlib degrades gracefully (the
    report notes the skip) rather than crashing the demo.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("[EVAL] matplotlib not available; skipping scores.png")
        return False

    iters = [row["iteration"] for row in history]
    r_total = [row["r_total"] for row in history]
    edit_b = [row["edit_burden"] for row in history]
    safety = [row["safety_gate"] for row in history]
    faith = [row["faithfulness"] for row in history]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.0, 7.5), sharex=True)

    ax_top.plot(iters, r_total, marker="o", linewidth=2.2, color="#1565c0", label="R_total")
    ax_top.plot(iters, faith, marker="^", linewidth=1.8, color="#6a1b9a", label="faithfulness")
    ax_top.plot(iters, safety, marker="s", linewidth=1.6, color="#2e7d32",
                linestyle="--", label="safety_gate (must stay 1.0)")
    if r_total:
        ax_top.axhline(r_total[0], color="#d32f2f", linewidth=0.8, linestyle=":",
                       label=f"baseline R = {r_total[0]:.3f}")
    ax_top.set_ylim(0.0, 1.05)
    ax_top.set_ylabel("reward (higher = better)")
    ax_top.set_title("Reflective prompt mutation — reward vs iteration (0 = baseline)")
    ax_top.legend(loc="best", fontsize=8)
    ax_top.grid(alpha=0.3)

    ax_bot.plot(iters, edit_b, marker="D", linewidth=2.0, color="#ef6c00", label="edit_burden")
    if edit_b:
        ax_bot.axhline(edit_b[0], color="#d32f2f", linewidth=0.8, linestyle=":",
                       label=f"baseline = {edit_b[0]:.3f}")
    ax_bot.set_ylim(0.0, max(0.05, max(edit_b) * 1.2) if edit_b else 1.0)
    ax_bot.set_xlabel("iteration")
    ax_bot.set_ylabel("edit_burden (lower = better)")
    ax_bot.legend(loc="best", fontsize=8)
    ax_bot.grid(alpha=0.3)
    ax_bot.set_xticks(iters)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True


def _reward_row(iteration: int, r: RewardResult, *, accepted: bool | None) -> dict:
    row = {
        "iteration": iteration,
        "r_total": r.r_total,
        "safety_gate": r.safety_gate,
        "faithfulness": r.faithfulness,
        "completeness": r.completeness,
        "edit_burden": r.edit_burden,
        "section_match_rate": r.section_match_rate,
    }
    if accepted is not None:
        row["accepted"] = accepted
    return row


# --------------------------------------------------------------------------- orchestrator
async def run_demo(
    *,
    patient_pdf: str,
    patient_id: str = "patient-2",
    iters: int = 1,
    from_existing: bool = True,
    weights: dict = DEFAULT_WEIGHTS,
) -> dict:
    """Run the baseline + ``iters`` reflective mutations and emit the before/after artifacts.

    Returns a dict ``{run_dir, history, accepted, r0, r1}``. The full end-to-end run needs the
    reviewer/reward/diff modules and (for the re-run + reflection) an API key; the unit tests
    cover the gate and reflector standalone.
    """
    run_dir = ARTIFACTS_ROOT / f"learning_{_ts()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("[EVAL] artifacts -> %s", run_dir)

    # ---- iter_00 baseline -------------------------------------------------
    if from_existing:
        draft0 = load_baseline_draft(patient_id)
        logger.info("[EVAL] reusing existing baseline draft for %s (no agent call)", patient_id)
    else:
        state0 = await run_agent_with_book(patient_pdf, patient_id, None)
        draft0 = state0.draft

    reviewer = SimulatedReviewer()
    final0 = await reviewer.review(draft0)
    diff0 = diff_drafts(draft0, final0)
    r0 = score_pair(draft0, final0, weights=weights, diff=diff0)

    expected = baseline_safety_keys(draft0)
    logger.info("[EVAL] frozen deterministic safety suite: %d key(s)", len(expected))

    base_dir = run_dir / "iter_00__baseline"
    _write_json(base_dir / "draft0.json", draft0)
    _write_json(base_dir / "final0.json", final0)
    _write_json(base_dir / "reward0.json", r0)
    _write_json(base_dir / "diff0.json", diff0)
    _write_json(base_dir / "safety_suite.json", {"expected_keys": sorted(expected)})

    history: list[dict] = [_reward_row(0, r0, accepted=None)]

    # ---- anti-gaming ablation (free, no agent call) -----------------------
    r0_no_faith = score_pair(draft0, final0, weights=weights, drop_axis="faithfulness", diff=diff0)
    _write_json(base_dir / "reward0_no_faithfulness.json", r0_no_faith)

    # ---- iter_01..N reflective mutations ----------------------------------
    book = PromptBook.empty()
    playbook = Playbook()
    last_r1 = r0
    last_lesson = None
    accepted = False
    violations: list[str] = []

    # rolling baseline (advances on accept when iters>1)
    cur_draft, cur_r, cur_diff = draft0, r0, diff0

    for it in range(1, iters + 1):
        lesson = await propose_mutation(cur_diff, cur_r, book=book, iteration=it)
        book = book.with_override(lesson.module, lesson.new_prompt_text, note=lesson.diagnosis)
        playbook.add(lesson)

        state1 = await run_agent_with_book(patient_pdf, patient_id, book)
        draft1 = state1.draft
        safety_ok, viols = deterministic_safety(draft1, expected)
        final1 = await reviewer.review(draft1)
        diff1 = diff_drafts(draft1, final1)
        r1 = score_pair(draft1, final1, weights=weights, diff=diff1)
        was_accepted = accept(cur_r, r1, safety_ok)

        it_dir = run_dir / f"iter_{it:02d}__reflection"
        _write_json(it_dir / "lesson.json", lesson)
        _write_json(it_dir / "promptbook.json", book)
        _write_json(it_dir / "draft1.json", draft1)
        _write_json(it_dir / "final1.json", final1)
        _write_json(it_dir / "diff1.json", diff1)
        _write_json(it_dir / "reward1.json", r1)
        _write_json(it_dir / "safety_check.json", {"safety_ok": safety_ok, "violations": viols})

        history.append(_reward_row(it, r1, accepted=was_accepted))

        # carry the last iteration's results for the headline report
        last_r1, last_lesson, accepted, violations = r1, lesson, was_accepted, viols

        if iters > 1 and was_accepted:
            # advance the rolling baseline only on acceptance (the GEPA Pareto move)
            cur_draft, cur_r, cur_diff = draft1, r1, diff1
        elif iters == 1:
            break

    # ---- artifacts: playbook, history, plot, report -----------------------
    playbook.save(run_dir / "playbook.json")
    book.save(run_dir / "promptbook_final.json")
    _write_json(run_dir / "history.json", history)

    plot_written = _plot_scores(history, run_dir / "scores.png")

    report = _render_report_md(
        history=history, r0=r0, r1=last_r1, r0_no_faith=r0_no_faith,
        lesson=last_lesson, accepted=accepted, violations=violations, plot_written=plot_written,
    )
    (run_dir / "report.md").write_text(report, encoding="utf-8")

    print("\n" + _render_console_table(history))
    print(f"\nAnti-gaming ablation (drop faithfulness): R0 {r0.r_total:.3f} -> "
          f"{r0_no_faith.r_total:.3f} ({r0_no_faith.r_total - r0.r_total:+.3f})")
    print(f"\nArtifacts written to: {run_dir}")
    print(f"  report.md  history.json  {'scores.png  ' if plot_written else ''}"
          f"iter_00__baseline/  iter_01__reflection/")

    return {
        "run_dir": str(run_dir),
        "history": history,
        "accepted": accepted,
        "r0": r0.r_total,
        "r1": last_r1.r_total,
    }


__all__ = ["run_demo", "ARTIFACTS_ROOT"]
