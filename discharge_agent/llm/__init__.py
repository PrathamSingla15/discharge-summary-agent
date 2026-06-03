"""Provider-agnostic LLM access (OpenRouter under the hood)."""
from discharge_agent.llm.client import (
    LLMError,
    ResponseCache,
    call_json,
    call_messages,
    call_structured,
    call_text,
    call_vision,
)

__all__ = [
    "LLMError", "ResponseCache",
    "call_json", "call_messages", "call_structured", "call_text", "call_vision",
]
