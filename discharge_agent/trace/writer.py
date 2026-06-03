"""TraceWriter: append-only JSONL step trace (Req 10 observability).

Every step of the agent loop is logged as one JSON line capturing the required
`reasoning -> action -> inputs -> result -> next_state` chain. The writer:
  * stamps each event with a wall-clock ISO-8601 timestamp at log time,
  * appends immediately (so a crash still leaves a partial, inspectable trace),
  * keeps an in-memory copy (`events()`) for tests and post-run summaries.

The file is JSONL — one event per line — so it streams and is trivially
greppable. Combined with the per-call response cache (llm/client.py) and the
serialized RunState, a run is replayable, not merely inspectable (design §5.7).
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from discharge_agent.schemas import TraceEvent

logger = logging.getLogger("discharge_agent.trace")


class TraceWriter:
    """Append-only JSONL trace writer. Never raises to the caller (best-effort I/O)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._events: list[TraceEvent] = []
        # Truncate any stale trace from a previous run so each run owns its file.
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")
        except OSError as e:  # pragma: no cover - disk errors are environmental
            logger.warning("[TRACE] could not initialize %s: %s", self.path, e)

    def log(self, event: TraceEvent) -> TraceEvent:
        """Stamp `event.ts`, append it to the JSONL file, and retain it in memory."""
        if not event.ts:
            event.ts = datetime.now().isoformat()
        self._events.append(event)
        try:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(event.model_dump_json() + "\n")
        except OSError as e:  # pragma: no cover - disk errors are environmental
            logger.warning("[TRACE] append failed: %s", e)
        # Mirror the project's [COMPONENT] logging convention for live observability.
        logger.info(
            "[TRACE] step=%d state=%s action=%s result=%s -> %s",
            event.step_idx, event.state, event.action or "-",
            event.result_status or "-", event.next_state or "-",
        )
        return event

    def events(self) -> list[TraceEvent]:
        """All events logged so far (in order)."""
        return list(self._events)
