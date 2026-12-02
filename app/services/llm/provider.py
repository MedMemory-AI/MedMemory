"""LLM provider selection and Gemini chain settings.

Reads process environment on each call so LLM_PROVIDER can be resolved
without importing or altering the existing Ollama settings object.
"""
from __future__ import annotations

import os
import re
from typing import Literal

from dotenv import load_dotenv

# Make LLM_PROVIDER and GEMINI_* visible to os.getenv when they live only in .env.
# override=False so a real process environment always wins.
load_dotenv(override=False)

LLMProviderName = Literal["ollama", "gemini"]
_ALLOWED_PROVIDERS = ("ollama", "gemini")

TASK_RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_RETRIEVAL_QUERY = "RETRIEVAL_QUERY"

_DEFAULT_CHAT_MODELS = "gemini-3.5-flash-lite,gemini-3.1-flash-lite"
_DEFAULT_EMBED_MODELS = "gemini-embedding-001,gemini-embedding-2"


class LLMProviderConfigError(RuntimeError):
    """Raised when LLM_PROVIDER or a Gemini chain setting is unusable."""


def get_llm_provider() -> LLMProviderName:
    """
    Normalize LLM_PROVIDER.

    Unset or blank values default to ``ollama``. Any other value that is not
    ``ollama`` or ``gemini`` raises LLMProviderConfigError.
    """
    raw = os.getenv("LLM_PROVIDER")
    if raw is None or raw.strip() == "":
        return "ollama"

    normalized = raw.strip().lower()
    if normalized not in _ALLOWED_PROVIDERS:
        raise LLMProviderConfigError(
            f"Invalid LLM_PROVIDER={raw!r}. Expected one of: 'ollama', 'gemini'."
        )
    return normalized  # type: ignore[return-value]


def require_gemini_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise LLMProviderConfigError(
            "GEMINI_API_KEY is required when LLM_PROVIDER=gemini."
        )
    return key


def llm_timeout_seconds() -> float:
    """Match the existing Ollama engines: invalid timeout values fall back to 60s."""
    raw = os.getenv("MEDMEMORY_LLM_TIMEOUT", "60.0").strip()
    try:
        value = float(raw)
    except ValueError:
        return 60.0
    if value <= 0:
        return 60.0
    return value


def chat_models() -> list[str]:
    """Ordered Gemini chat/extraction fallback chain."""
    return _model_chain("GEMINI_CHAT_MODELS", _DEFAULT_CHAT_MODELS)


def embed_models() -> list[str]:
    """Ordered Gemini embedding fallback chain."""
    return _model_chain("GEMINI_EMBED_MODELS", _DEFAULT_EMBED_MODELS)


def embed_dimension() -> int:
    return _non_negative_int(
        "GEMINI_EMBED_DIMENSIONALITY",
        "1024",
        minimum=1,
    )


def embed_batch_size() -> int:
    return _non_negative_int("GEMINI_EMBED_BATCH_SIZE", "100", minimum=1)


def max_retries() -> int:
    """Extra attempts per model after the first try. Zero means try once, then fall through."""
    return _non_negative_int("GEMINI_MAX_RETRIES", "2", minimum=0)


def retry_base_seconds() -> float:
    return _positive_float("GEMINI_RETRY_BASE_SECONDS", "0.5")


def retry_max_seconds() -> float:
    return _positive_float("GEMINI_RETRY_MAX_SECONDS", "8")


def collection_name_for(model: str, dimension: int) -> str:
    """
    Isolate a Gemini embedding space from Ollama and from other Gemini models.

    The Ollama collection stays ``clinical_documents``. Each Gemini model and
    output dimension gets its own collection so vectors that are not comparable
    are never written into the same space.
    """
    base = os.getenv("GEMINI_QDRANT_COLLECTION", "clinical_documents").strip()
    if not base:
        base = "clinical_documents"
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "-", model.strip()).strip("-").lower()
    if not safe_model:
        safe_model = "unknown-model"
    return f"{base}__gemini__{safe_model}__{int(dimension)}"


def _model_chain(env_name: str, default: str) -> list[str]:
    raw = os.getenv(env_name, default)
    models = [item.strip() for item in raw.split(",") if item.strip()]
    if not models:
        raise LLMProviderConfigError(
            f"{env_name} must list at least one Gemini model "
            f"(comma-separated). Received {raw!r}."
        )
    return models


def _non_negative_int(env_name: str, default: str, minimum: int) -> int:
    raw = os.getenv(env_name, default).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise LLMProviderConfigError(
            f"Invalid {env_name}={raw!r}. Expected an integer."
        ) from exc
    if value < minimum:
        raise LLMProviderConfigError(
            f"Invalid {env_name}={raw!r}. Expected an integer >= {minimum}."
        )
    return value


def _positive_float(env_name: str, default: str) -> float:
    raw = os.getenv(env_name, default).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise LLMProviderConfigError(
            f"Invalid {env_name}={raw!r}. Expected a positive number."
        ) from exc
    if value <= 0:
        raise LLMProviderConfigError(
            f"Invalid {env_name}={raw!r}. Expected a positive number."
        )
    return value
