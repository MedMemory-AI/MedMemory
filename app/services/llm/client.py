"""Official google-genai async client (client.aio) and request configs."""
from __future__ import annotations

import threading
from typing import Any, Optional

from app.services.llm.provider import (
    LLMProviderConfigError,
    llm_timeout_seconds,
    require_gemini_api_key,
)

_client: Any = None
_client_lock = threading.Lock()


def get_gemini_client() -> Any:
    """Return a process-wide google.genai.Client built with GEMINI_API_KEY."""
    global _client
    if _client is not None:
        return _client

    api_key = require_gemini_api_key()
    with _client_lock:
        if _client is None:
            _client = _build_client(api_key)
    return _client


def reset_gemini_client() -> None:
    """Drop the cached client. Used when configuration changes between calls."""
    global _client
    _client = None


def aio_models() -> Any:
    return get_gemini_client().aio.models


def chat_config(
    system: str,
    temperature: float,
    response_schema: Any = None,
) -> Any:
    types = _genai_types()
    kwargs: dict[str, Any] = {
        "system_instruction": system,
        "temperature": temperature,
        "http_options": types.HttpOptions(timeout=_timeout_ms()),
    }
    if response_schema is not None:
        kwargs["response_mime_type"] = "application/json"
        kwargs["response_schema"] = response_schema
    return types.GenerateContentConfig(**kwargs)


def embed_config(task_type: str, dimension: int) -> Any:
    types = _genai_types()
    return types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=dimension,
    )


def _build_client(api_key: str) -> Any:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise LLMProviderConfigError(
            "google-genai is required when LLM_PROVIDER=gemini. "
            "Install the official google-genai package."
        ) from exc

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=_timeout_ms()),
    )


def _genai_types() -> Any:
    try:
        from google.genai import types
    except ImportError as exc:
        raise LLMProviderConfigError(
            "google-genai is required when LLM_PROVIDER=gemini. "
            "Install the official google-genai package."
        ) from exc
    return types


def _timeout_ms() -> int:
    return max(1, int(llm_timeout_seconds() * 1000))
