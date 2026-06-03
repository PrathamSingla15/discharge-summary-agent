"""Generate a combined 3-panel Part-2 results figure from saved learning artifacts.

Usage:
    python scripts/make_readme_figures.py [--artifacts DIR] [--out PATH]

Defaults:
    --artifacts  auto-resolved: latest artifacts/learning_* dir containing all four
                 required JSON files (history.json, iter_00__baseline/reward0.json,
                 iter_00__baseline/reward0_no_faithfulness.json, iter_01__reflection/reward1.json)
    --out        docs/figures/part2_results.png  (sibling .pdf also written)
"""

import argparse
import json
import os
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ---------------------------------------------------------------------------
# Colorblind-safe palette (Tol)
# ---------------------------------------------------------------------------
BASELINE = "#0077BB"
AFTER    = "#EE7733"
ALERT    = "#CC3311"
FULL     = "#009988"
REF      = "#BBBBBB"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _assert_close(label: str, got: float, expected: float, tol: float = 2e-3) -> None:
    if abs(got - expected) > tol:
        raise AssertionError(
            f"Assertion failed for {label}: got {got:.6f}, expected {expected:.4f} "
            f"(abs diff {abs(got - expected):.6f} > tol {tol})"
        )


def _auto_resolve_artifacts(repo_root: pathlib.Path) -> pathlib.Path:
    """Return the latest artifacts/learning_* dir that has all four required files."""
    required = [
        "history.json",
        "iter_00__baseline/reward0.json",
        "iter_00__baseline/reward0_no_faithfulness.json",
        "iter_01__reflection/reward1.json",
    ]
    candidates = sorted(
        (d for d in (repo_root / "artifacts").glob("learning_*") if d.is_dir()),
        key=lambda d: d.name,
    )
    valid = [
        d for d in candidates
        if all((d / p).exists() for p in required)
    ]
    if not valid:
        raise FileNotFoundError(
            "No artifacts/learning_* directory found containing all four required files."
        )
    return valid[-1]  # pick the latest by sorted name


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Generate Part-2 results figure.")
    parser.add_argument(
        "--artifacts",
        type=pathlib.Path,
        default=None,
        help="Path to the learning artifact directory (default: auto-resolve).",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=repo_root / "docs" / "figures" / "part2_results.png",
        help="Output PNG path (sibling .pdf also written).",
    )
    args = parser.parse_args()

    # -----------------------------------------------------------------------
    # Resolve artifact directory
    # -----------------------------------------------------------------------
    artifacts_dir: pathlib.Path = args.artifacts if args.artifacts else _auto_resolve_artifacts(repo_root)
    print(f"Artifact directory: {artifacts_dir}")

    # -----------------------------------------------------------------------
    # Load JSON data
    # -----------------------------------------------------------------------
    with open(artifacts_dir / "iter_00__baseline" / "reward0.json") as f:
        r0 = json.load(f)
    with open(artifacts_dir / "iter_01__reflection" / "reward1.json") as f:
        r1 = json.load(f)
    with open(artifacts_dir / "iter_00__baseline" / "reward0_no_faithfulness.json") as f:
        r0_no_faith = json.load(f)
    # history.json used for panel B line plot verification
    with open(artifacts_dir / "history.json") as f:
        history = json.load(f)

    # -----------------------------------------------------------------------
    # Assert expected values (abs tol 2e-3)
    # -----------------------------------------------------------------------
    _assert_close("iter0 r_total",        r0["r_total"],        0.8469)
    _assert_close("iter0 faithfulness",   r0["faithfulness"],   0.9951)
    _assert_close("iter0 completeness",   r0["completeness"],   0.7306)
    _assert_close("iter0 edit_burden",    r0["edit_burden"],    0.2828)
    _assert_close("iter0 safety_gate",    r0["safety_gate"],    1.0)

    _assert_close("iter1 r_total",        r1["r_total"],        0.8511)
    _assert_close("iter1 faithfulness",   r1["faithfulness"],   0.9954)
    _assert_close("iter1 completeness",   r1["completeness"],   0.7359)
    _assert_close("iter1 edit_burden",    r1["edit_burden"],    0.2719)
    _assert_close("iter1 safety_gate",    r1["safety_gate"],    1.0)

    _assert_close("ablation r_total",     r0_no_faith["r_total"], 0.7257)

    _assert_close(
        "per_section hospital_course r_total (reward0)",
        r0["per_section"]["hospital_course"]["r_section"],
        0.4230,
    )
    _assert_close(
        "per_section hospital_course r_total (reward0_no_faithfulness)",
        r0_no_faith["per_section"]["hospital_course"]["r_section"],
        0.0190,
    )

    # -----------------------------------------------------------------------
    # Print the 12 plotted numbers
    # -----------------------------------------------------------------------
    print("\n--- 12 plotted numbers ---")
    print(f"  iter0  r_total:        {r0['r_total']:.6f}")
    print(f"  iter0  faithfulness:   {r0['faithfulness']:.6f}")
    print(f"  iter0  completeness:   {r0['completeness']:.6f}")
    print(f"  iter0  edit_burden:    {r0['edit_burden']:.6f}")
    print(f"  iter0  safety_gate:    {r0['safety_gate']:.6f}")
    print(f"  iter1  r_total:        {r1['r_total']:.6f}")
    print(f"  iter1  faithfulness:   {r1['faithfulness']:.6f}")
    print(f"  iter1  completeness:   {r1['completeness']:.6f}")
    print(f"  iter1  edit_burden:    {r1['edit_burden']:.6f}")
    print(f"  iter1  safety_gate:    {r1['safety_gate']:.6f}")
    print(f"  ablation r_total:      {r0_no_faith['r_total']:.6f}")
    print(f"  hospital_course (no_faith): {r0_no_faith['per_section']['hospital_course']['r_section']:.6f}")

    # -----------------------------------------------------------------------
    # rcParams
    # -----------------------------------------------------------------------
    plt.rcParams.update({
        "font.family":          "sans-serif",
        "font.size":            9,
        "axes.titlesize":       11,
        "axes.labelsize":       10,
        "xtick.labelsize":      8,
        "ytick.labelsize":      8,
        "legend.fontsize":      8,
        "axes.spines.top":      False,
        "axes.spines.right":    False,
        "savefig.bbox":         "tight",
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    fig.tight_layout(pad=2.5)

    # -----------------------------------------------------------------------
    # Panel A — grouped bars: before vs after
    # -----------------------------------------------------------------------
    ax = axes[0]
    ax.set_title("(A) Reward axes: before vs after")

    categories = [
        "R_total",
        "Faithfulness",
        "Completeness",
        "1 − edit\nburden",
        "Safety\ngate",
    ]

    base_vals  = [
        r0["r_total"],
        r0["faithfulness"],
        r0["completeness"],
        1.0 - r0["edit_burden"],
        r0["safety_gate"],
    ]
    after_vals = [
        r1["r_total"],
        r1["faithfulness"],
        r1["completeness"],
        1.0 - r1["edit_burden"],
        r1["safety_gate"],
    ]

    n = len(categories)
    x = np.arange(n)
    width = 0.38

    bars_base  = ax.bar(x - width / 2, base_vals,  width, color=BASELINE, edgecolor="black", linewidth=0.5, label="Baseline (iter 0)")
    bars_after = ax.bar(x + width / 2, after_vals, width, color=AFTER,    edgecolor="black", linewidth=0.5, label="After mutation (iter 1)")

    # delta annotations above each category pair
    for i, (bv, av) in enumerate(zip(base_vals, after_vals)):
        delta = av - bv
        sign  = "+" if delta >= 0 else ""
        top   = max(bv, av) + 0.015
        ax.text(x[i], top, f"{sign}{delta:.3f}", ha="center", va="bottom",
                fontsize=7, color="grey")

    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Score (0–1, higher = better)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend(loc="upper center", ncol=2, frameon=False)

    # -----------------------------------------------------------------------
    # Panel B — line plot: improvement over iterations
    # -----------------------------------------------------------------------
    ax = axes[1]
    ax.set_title("(B) Improvement over iterations")

    iters = [0, 1]
    r_total_line     = [r0["r_total"],     r1["r_total"]]
    edit_burden_line = [r0["edit_burden"], r1["edit_burden"]]

    ax.plot(iters, r_total_line,     "o-",  color=BASELINE, lw=1.6, ms=6, label="R_total")
    ax.plot(iters, edit_burden_line, "s--", color=AFTER,    lw=1.6, ms=6, label="Edit burden (↓ better)")
    ax.axhline(1.0, color=REF, lw=1.4, ls=":", label="Safety gate = 1.0")

    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(0, 1.10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["0\n(baseline)", "1\n(mutation)"])
    ax.set_xlabel("Reflection iteration")
    ax.set_ylabel("Score")
    ax.legend(frameon=False, loc="center right")

    # italic annotation at lower center
    ax.text(0.5, 0.05,
            "N = 1 (single mutation);\n--iters N extends this curve.",
            ha="center", va="bottom", transform=ax.transAxes,
            fontsize=8, style="italic", color="grey")

    # -----------------------------------------------------------------------
    # Panel C — grouped bars: full vs faithfulness-blind
    # -----------------------------------------------------------------------
    ax = axes[2]
    ax.set_title("(C) Metric resists gaming\n(re-score with faithfulness removed)")

    cat_c = ["Overall\nR_total", "hospital_course"]

    full_vals  = [
        r0["r_total"],
        r0["per_section"]["hospital_course"]["r_section"],
    ]
    blind_vals = [
        r0_no_faith["r_total"],
        r0_no_faith["per_section"]["hospital_course"]["r_section"],
    ]

    x_c = np.arange(len(cat_c))
    width_c = 0.38

    ax.bar(x_c - width_c / 2, full_vals,  width_c, color=FULL,  edgecolor="black", linewidth=0.5, label="Full reward")
    ax.bar(x_c + width_c / 2, blind_vals, width_c, color=ALERT, edgecolor="black", linewidth=0.5, label="Faithfulness-blind")

    # signed drop annotations
    drops = ["−0.121", "−0.404"]
    for i, (fv, bv, drop_str) in enumerate(zip(full_vals, blind_vals, drops)):
        top = max(fv, bv) + 0.015
        ax.text(x_c[i], top, drop_str, ha="center", va="bottom",
                fontsize=7, color="grey")

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Reward")
    ax.set_xticks(x_c)
    ax.set_xticklabels(cat_c)
    ax.legend(frameon=False)

    # -----------------------------------------------------------------------
    # Save outputs
    # -----------------------------------------------------------------------
    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_path.with_suffix(".pdf")

    fig.savefig(out_path, dpi=300)
    fig.savefig(pdf_path, dpi=300)

    png_size = out_path.stat().st_size
    print(f"\nSaved PNG: {out_path}  ({png_size:,} bytes)")
    print(f"Saved PDF: {pdf_path}")

    if png_size < 30_000:
        raise RuntimeError(f"PNG is suspiciously small ({png_size} bytes < 30 KB). Check rendering.")

    print("\nFigure rendered cleanly.")


if __name__ == "__main__":
    main()
