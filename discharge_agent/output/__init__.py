"""Output renderers: structured JSON, human-readable markdown, and a flags report."""
from discharge_agent.output.render import (
    render_flags,
    render_json,
    render_markdown,
    write_outputs,
)

__all__ = ["render_flags", "render_json", "render_markdown", "write_outputs"]
