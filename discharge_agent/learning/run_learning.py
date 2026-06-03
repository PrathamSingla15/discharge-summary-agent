"""CLI entry point: run the Part-2 learning loop (baseline + reflective mutation) on a patient.

    python -m discharge_agent.learning.run_learning [--patient "<file>.pdf"] [--patient-id ID]
                                                    [--iters N] [--from-existing BOOL]

Mirrors ``discharge_agent.run`` (the Part-1 CLI): same argparse shape, same default Patient-2
PDF, same ``asyncio.run`` dispatch. The default ``--iters 1`` is the credit-conscious
single-mutation before/after demo (design_part2.md §8); ``--iters N`` runs the wired-but-
deferred multi-iteration loop. ``--from-existing`` (default True) reuses the existing
``outputs/patient-2`` draft as iter-0 so the baseline costs zero agent calls.

Artifacts land under ``artifacts/learning_<ts>/`` (drafts, rewards, the lesson, the
PromptBook + Playbook, history.json, report.md, and scores.png) and a before/after table is
printed. The reflection + re-run need an OpenRouter key; without one the reflector degrades to
a no-op lesson (the loop still runs and reports).
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from discharge_agent.config import REPO_ROOT
from discharge_agent.learning.evaluate import run_demo
from discharge_agent.learning.schemas import DEFAULT_WEIGHTS

# The Patient-2 source PDF, bundled in the repo's data/ dir.
DEFAULT_PATIENT_PDF = str(REPO_ROOT / "data" / "patient2.pdf")


def _str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"1", "true", "t", "yes", "y"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="discharge_agent.learning.run_learning",
        description="Run the Part-2 learning loop: baseline reward -> one surgical prompt "
                    "mutation -> re-run once -> before/after table + artifacts.",
    )
    parser.add_argument("--patient", default=DEFAULT_PATIENT_PDF, metavar="PDF",
                        help="path to the patient's source-note PDF (defaults to Patient 2)")
    parser.add_argument("--patient-id", default="patient-2", metavar="ID",
                        help="identifier for output/baseline foldering (default: patient-2)")
    parser.add_argument("--iters", type=int, default=1,
                        help="number of reflective mutations after the baseline (default: 1)")
    parser.add_argument("--from-existing", type=_str2bool, default=True, metavar="BOOL",
                        help="reuse the existing outputs/<id> draft as iter-0 baseline (default: True)")
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    pdf_path = Path(args.patient)
    if not args.from_existing and not pdf_path.exists():
        # Only the fresh-baseline path needs the PDF on disk; --from-existing reuses outputs/.
        print(f"error: PDF not found: {pdf_path}", file=sys.stderr)
        return 2

    result = asyncio.run(run_demo(
        patient_pdf=str(pdf_path),
        patient_id=args.patient_id,
        iters=args.iters,
        from_existing=args.from_existing,
        weights=DEFAULT_WEIGHTS,
    ))

    print(f"\nResult: accepted={result['accepted']}  R0={result['r0']:.3f}  R1={result['r1']:.3f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
