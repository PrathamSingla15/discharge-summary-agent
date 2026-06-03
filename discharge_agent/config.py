"""Central configuration. Reads from environment / .env (keys never hard-coded)."""
from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_REPO_ROOT / ".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(_REPO_ROOT / ".env"), extra="ignore")

    # --- OpenRouter ---
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    vision_model: str = "anthropic/claude-haiku-4.5"   # ingestion / OCR-vision
    gen_model: str = "anthropic/claude-sonnet-4.6"     # planning / extraction / reasoning / verify
    # --- Part 2 (learning loop) ---
    reviewer_model: str = "google/gemini-3.1-flash-lite"  # simulated reviewer's LLM style edits (different family)
    reflector_model: str = "anthropic/claude-sonnet-4.6"  # reflector: surgical prompt mutation

    # --- Agent control caps (hard limits so the loop can never run forever) ---
    max_steps: int = 60          # counts LLM/tool calls; loop finalizes gracefully at the cap
    step_buffer: int = 3         # finalize early when within this many of max_steps
    max_step_retries: int = 2    # per-step retries on transient error
    max_regenerations: int = 2   # structured-output validation regenerations
    max_replans: int = 40

    # --- Timeouts (seconds) ---
    llm_timeout_s: float = 120.0
    vision_timeout_s: float = 120.0
    # MUST exceed llm_timeout_s (a tool's wrapper timeout has to outlast the LLM call it makes,
    # incl. one structured-output regeneration) or large extractions get killed mid-generation.
    tool_timeout_s: float = 300.0

    # --- Thresholds ---
    low_confidence_threshold: float = 0.5

    # --- Ingestion ---
    raster_dpi: int = 200


settings = Settings()

# Computed paths (not env-driven)
REPO_ROOT: Path = _REPO_ROOT
CACHE_DIR: Path = _REPO_ROOT / ".cache"
OUTPUT_DIR: Path = _REPO_ROOT / "outputs"
KNOWLEDGE_DIR: Path = Path(__file__).resolve().parent / "knowledge"
