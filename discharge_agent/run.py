"""CLI entry point: run the discharge-summary agent on one patient PDF.

    python -m discharge_agent.run --patient "<file>.pdf" [--patient-id ID] [--out DIR]

Patient-agnostic / multi-patient by design: outputs land under
``outputs/<patient-id or pdf-stem>/`` as discharge_summary.{json,md}, flags.md, and
trace.jsonl. A concise run summary is printed (status counts + top safety flags) so
the terminal alone shows whether the agent flagged rather than guessed.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from discharge_agent.agent.loop import run_agent
from discharge_agent.config import OUTPUT_DIR
from discharge_agent.output.render import _status_counts, write_outputs
from discharge_agent.schemas import RunState

_SEVERITY_ORDER = {"critical": 0, "high": 1, "moderate": 2, "low": 3, "info": 4}


def _print_summary(state: RunState, out_dir: Path) -> None:
    """Print a concise, human-readable run summary to stdout."""
    counts = _status_counts(state)
    flags = state.draft.flags
    print("\n" + "=" * 64)
    print(f"Discharge summary DRAFT for: {state.draft.patient_id}")
    print(f"Finished: {state.finished}  (reason: {state.finish_reason})")
    print(f"Steps taken: {state.step_count}/{state.max_steps}")
    print("-" * 64)
    print(f"Field status:  sourced={counts['sourced']}  missing={counts['missing']}  "
          f"pending={counts['pending']}  conflicting={counts['conflicting']}")
    print(f"Flags: {len(flags)}   Conflicts: {len(state.draft.conflicts)}")

    # Surface the most severe safety flags first — the do-not-bury principle.
    safety = sorted(
        [f for f in flags if f.severity in ("critical", "high")],
        key=lambda f: _SEVERITY_ORDER.get(f.severity, 99),
    )
    if safety:
        print("-" * 64)
        print("Top safety flags:")
        for f in safety[:8]:
            field = f" [{f.field}]" if f.field else ""
            print(f"  - ({f.severity}/{f.category}){field} {f.message[:100]}")
    print("-" * 64)
    print("Outputs written to:")
    for name in ("discharge_summary.json", "discharge_summary.md", "flags.md", "trace.jsonl"):
        print(f"  {out_dir / name}")
    print("=" * 64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="discharge_agent.run",
        description="Draft a clinically-safe discharge summary from a patient's source-note PDF.",
    )
    parser.add_argument("--patient", required=True, metavar="PDF",
                        help="path to the patient's source-note PDF")
    parser.add_argument("--patient-id", default="", metavar="ID",
                        help="identifier for output foldering (defaults to the PDF stem)")
    parser.add_argument("--out", default="", metavar="DIR",
                        help="output directory (defaults to outputs/<patient-id>)")
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose [COMPONENT] logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    pdf_path = Path(args.patient)
    if not pdf_path.exists():
        print(f"error: PDF not found: {pdf_path}", file=sys.stderr)
        return 2

    pid = args.patient_id or pdf_path.stem
    out_dir = Path(args.out) if args.out else (OUTPUT_DIR / pid)

    # The loop writes trace.jsonl into out_dir itself; we write the three rendered
    # documents after it returns.
    state = asyncio.run(run_agent(str(pdf_path), patient_id=pid, out_dir=out_dir))
    write_outputs(state, out_dir)
    _print_summary(state, out_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
