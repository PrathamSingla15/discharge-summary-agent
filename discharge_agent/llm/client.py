"""OpenRouter LLM client: text, vision (image input), Pydantic-structured output.

Adapted from RosterIQ's OpenRouter/httpx client, with three additions for this project:
  1. vision (base64 image_url content)  -> ingestion uses VISION_MODEL (claude-haiku-4.5)
  2. retries with exponential backoff   -> robustness (Part-1 requirement #8)
  3. a disk response cache              -> cheap re-runs + faithful replay (observability)

All functions are async. Keys come from settings (env/.env) and are never logged.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from discharge_agent.config import CACHE_DIR, settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_CHAT_URL = f"{settings.openrouter_base_url}/chat/completions"
_HEADERS = {
    "Authorization": f"Bearer {settings.openrouter_api_key}",
    "Content-Type": "application/json",
    "HTTP-Referer": "https://github.com/discharge-summary-agent",
    "X-Title": "DischargeSummaryAgent",
}
_MAX_ATTEMPTS = 3


class LLMError(Exception):
    """Raised when an LLM call cannot be completed (after retries) or output cannot be parsed."""


# --------------------------------------------------------------------------- cache
class ResponseCache:
    """Tiny disk-backed JSON cache keyed by a hash of the request payload."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.mem: dict[str, Any] = {}
        if path.exists():
            try:
                self.mem = json.loads(path.read_text())
            except Exception:
                self.mem = {}

    @staticmethod
    def _key(payload: dict) -> str:
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, payload: dict) -> Any | None:
        return self.mem.get(self._key(payload))

    def put(self, payload: dict, value: Any) -> None:
        self.mem[self._key(payload)] = value
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.mem))
        except Exception as e:  # cache is best-effort
            logger.warning("[LLM] cache write failed: %s", e)


_cache = ResponseCache(CACHE_DIR / "llm_cache.json")


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = [ln for ln in s.split("\n") if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    return s


# --------------------------------------------------------------------------- core POST
async def _post(payload: dict, timeout: float, use_cache: bool = True) -> dict:
    """POST to OpenRouter with retries; return the assistant `message` dict. Cached on success."""
    if use_cache:
        hit = _cache.get(payload)
        if hit is not None:
            logger.info("[LLM] cache hit (%s)", payload.get("model"))
            return hit

    if not settings.openrouter_api_key:
        raise LLMError(
            "OPENROUTER_API_KEY is not set — cannot make live LLM calls. "
            "Add it to .env (see .env.example) or run with cached/mocked responses."
        )

    last_exc: Exception | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(_CHAT_URL, headers=_HEADERS, json=payload)
                resp.raise_for_status()
                data = resp.json()
            msg = data["choices"][0]["message"]
            if use_cache:
                _cache.put(payload, msg)
            return msg
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            last_exc = e
            if status < 500 and status != 429:  # client errors (except rate limit) are not retryable
                raise LLMError(f"OpenRouter returned {status}: {e.response.text[:300]}") from e
            backoff = 2 ** attempt
            logger.warning("[LLM] attempt %d got HTTP %s; retrying in %ds", attempt, status, backoff)
            await asyncio.sleep(backoff)
        except (httpx.TransportError, KeyError, json.JSONDecodeError) as e:
            last_exc = e
            backoff = 2 ** attempt
            logger.warning("[LLM] attempt %d failed (%s); retrying in %ds", attempt, e, backoff)
            await asyncio.sleep(backoff)

    raise LLMError(f"OpenRouter call failed after {_MAX_ATTEMPTS} attempts: {last_exc}")


# --------------------------------------------------------------------------- public API
async def call_messages(messages: list[dict], model: str | None = None, temperature: float = 0.2,
                        timeout: float | None = None, response_format: dict | None = None,
                        use_cache: bool = True) -> dict:
    payload: dict[str, Any] = {"model": model or settings.gen_model, "messages": messages, "temperature": temperature}
    if response_format:
        payload["response_format"] = response_format
    return await _post(payload, timeout or settings.llm_timeout_s, use_cache=use_cache)


async def call_text(prompt: str, system: str | None = None, model: str | None = None,
                    temperature: float = 0.2, timeout: float | None = None) -> str:
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    msg = await call_messages(messages, model=model, temperature=temperature, timeout=timeout)
    return msg.get("content", "") or ""


async def call_vision(image_b64: str, prompt: str, model: str | None = None, media_type: str = "image/png",
                      temperature: float = 0.0, timeout: float | None = None) -> str:
    """Send one page image (base64) + prompt to the vision model. Returns the model's text."""
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image_b64}"}},
    ]
    msg = await call_messages([{"role": "user", "content": content}], model=model or settings.vision_model,
                              temperature=temperature, timeout=timeout or settings.vision_timeout_s)
    return msg.get("content", "") or ""


async def call_json(prompt: str, system: str | None = None, model: str | None = None,
                    temperature: float = 0.0) -> dict:
    """Loose JSON call (no schema). Returns {} on parse failure."""
    msg = await call_messages(
        ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}],
        model=model, temperature=temperature, response_format={"type": "json_object"},
    )
    try:
        return json.loads(_strip_fences(msg.get("content", "") or ""))
    except json.JSONDecodeError:
        return {}


async def call_structured(prompt: str, schema: Type[T], system: str | None = None, model: str | None = None,
                          temperature: float = 0.0, max_retries: int | None = None) -> T:
    """Get output validated against a Pydantic model. JSON is requested, parsed, and validated;
    on validation failure the error is fed back and the call is retried (capped)."""
    max_retries = settings.max_regenerations if max_retries is None else max_retries
    schema_json = json.dumps(schema.model_json_schema())
    sys = ((system + "\n\n") if system else "") + (
        "You extract clinical information. Respond with ONLY one JSON object that validates against the "
        "given JSON Schema — no prose, no markdown fences. NEVER invent clinical facts: if the source does "
        "not state a value, use the schema's missing/pending conventions instead of guessing."
    )
    base = [
        {"role": "system", "content": sys},
        {"role": "user", "content": f"{prompt}\n\nJSON Schema:\n{schema_json}"},
    ]
    messages = list(base)
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        msg = await call_messages(messages, model=model, temperature=temperature,
                                  response_format={"type": "json_object"}, use_cache=(attempt == 0))
        raw = msg.get("content", "") or ""
        try:
            return schema.model_validate(json.loads(_strip_fences(raw)))
        except (json.JSONDecodeError, ValidationError) as e:
            last_err = e
            logger.warning("[LLM] structured parse failed (attempt %d): %s", attempt + 1, str(e)[:200])
            messages = base + [
                {"role": "assistant", "content": raw[:2000]},
                {"role": "user", "content": f"That output was invalid: {e}\nReturn ONLY a corrected JSON object matching the schema."},
            ]
    raise LLMError(f"structured output for {schema.__name__} failed after {max_retries + 1} attempts: {last_err}")
