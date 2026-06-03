"""PromptBook: the versioned, overridable prompt registry that makes Part-1's prompts
*learnable* by Part 2 — WITHOUT changing Part-1 behavior by default.

Part-1 prompt sites call ``get_prompt(module_id, default)``. With no active PromptBook
(the default) this returns ``default`` verbatim, so Part 1 behaves EXACTLY as before —
the zero-risk default. Part 2 installs an active PromptBook (``set_active``) whose
``overrides`` map module-ids to improved prompt text; the agent then runs with the
learned prompts. A PromptBook is a plain versioned JSON artifact — diffable and
rollback-able like code; base model weights are never touched.

Tunable module-ids (the GEPA/Reflexion loci):
  ``extract.<section>``  for each section in ``tools.extract._SECTION_GUIDANCE``
  ``planner.system``     the planner prompt (``agent.planner.PLANNER_PROMPT``)
  ``guard.entailment``   the entailment-gate system prompt
  ``guard.omission``     the anti-omission system prompt

Defaults live at the call sites (Part 1). ``resolve_defaults()`` collects them *lazily*
(only when Part 2 needs the baseline text for a mutation), so importing this module never
imports Part 1 — there is no import cycle even though Part-1 modules import ``get_prompt``.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class PromptBook(BaseModel):
    """A versioned set of prompt overrides. Empty overrides ⇒ Part 1 unchanged."""

    version: int = 0
    overrides: dict[str, str] = Field(default_factory=dict)
    note: str = ""

    def get(self, module_id: str, default: str) -> str:
        return self.overrides.get(module_id, default)

    def with_override(self, module_id: str, text: str, note: str = "") -> "PromptBook":
        """Return a NEW PromptBook (version bumped) with one module's prompt replaced.

        Immutability keeps the previous version intact for rollback / diffing.
        """
        new_overrides = dict(self.overrides)
        new_overrides[module_id] = text
        return PromptBook(version=self.version + 1, overrides=new_overrides, note=note)

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path | str) -> "PromptBook":
        return cls.model_validate_json(Path(path).read_text())

    @classmethod
    def empty(cls) -> "PromptBook":
        return cls(version=0, overrides={})


# --------------------------------------------------------------------------- active registry (the shim)
_active: Optional[PromptBook] = None


def set_active(book: Optional[PromptBook]) -> None:
    """Install (or clear, with ``None``) the PromptBook the Part-1 prompt sites read through."""
    global _active
    _active = book


def get_active() -> Optional[PromptBook]:
    return _active


def get_prompt(module_id: str, default: str) -> str:
    """Part-1 prompt sites call this. Returns the active override if any, else ``default``."""
    book = _active
    if book is None:
        return default
    return book.get(module_id, default)


# --------------------------------------------------------------------------- defaults (lazy; for the reflector)
@lru_cache(maxsize=1)
def resolve_defaults() -> dict[str, str]:
    """Collect baseline prompt text for every module-id from the Part-1 call sites.

    Imported lazily (inside the function body) so this module has no import-time
    dependency on Part 1 — which avoids a cycle, since Part-1 modules import
    ``get_prompt`` from here at their own import time.
    """
    from discharge_agent.tools.extract import _SECTION_GUIDANCE
    from discharge_agent.agent.planner import PLANNER_PROMPT
    from discharge_agent.guardrails.entailment import _SYSTEM as ENTAILMENT_SYSTEM
    from discharge_agent.guardrails.omission import _SYSTEM as OMISSION_SYSTEM

    defaults: dict[str, str] = {f"extract.{section}": guidance for section, guidance in _SECTION_GUIDANCE.items()}
    defaults["planner.system"] = PLANNER_PROMPT
    defaults["guard.entailment"] = ENTAILMENT_SYSTEM
    defaults["guard.omission"] = OMISSION_SYSTEM
    return defaults


def module_ids() -> list[str]:
    """All tunable module-ids (sorted). Triggers lazy default resolution."""
    return sorted(resolve_defaults().keys())


def current_prompt(book: Optional[PromptBook], module_id: str) -> str:
    """The operative prompt text for a module = override (if any) else the Part-1 default."""
    default = resolve_defaults()[module_id]
    return default if book is None else book.get(module_id, default)
