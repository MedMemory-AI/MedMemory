"""Ordered multi-model attempts with bounded retries and exponential backoff."""
from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, TypeVar

from app.core.logger import logger
from app.services.llm.provider import (
    LLMProviderConfigError,
    max_retries,
    retry_base_seconds,
    retry_max_seconds,
)

T = TypeVar("T")

_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
_FATAL_STATUS_CODES = {401, 403}
_TRANSIENT_MARKERS = (
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "RATE LIMIT",
    "TOO MANY REQUESTS",
    "HTTP 429",
    "HTTP 503",
    " 429",
    " 503",
)
_FATAL_MARKERS = (
    "UNAUTHENTICATED",
    "PERMISSION_DENIED",
    "API_KEY_INVALID",
    "API KEY NOT VALID",
)


async def run_with_model_fallback(
    models: list[str],
    operation: str,
    call: Callable[[str], Awaitable[T]],
) -> T:
    """
    Try each model in order.

    Transient, timeout, and rate-limit errors (including HTTP 429 and 503)
    are retried on the same model with exponential backoff. After the retry
    budget is spent, the next model is attempted. Authentication failures abort
    the chain. The model that returns is logged as the success.
    """
    if not models:
        raise LLMProviderConfigError(
            f"No Gemini models are configured for operation '{operation}'."
        )

    attempts_per_model = max_retries() + 1
    base_delay = retry_base_seconds()
    max_delay = retry_max_seconds()
    last_error: BaseException | None = None

    for index, model in enumerate(models):
        for attempt in range(1, attempts_per_model + 1):
            try:
                result = await call(model)
            except Exception as exc:
                last_error = exc
                if _is_fatal(exc):
                    logger.error(
                        f"[LLM Router] provider=gemini model={model} operation={operation} "
                        f"authentication/configuration failure: {exc}"
                    )
                    raise

                can_retry = _is_retryable(exc) and attempt < attempts_per_model
                if can_retry:
                    delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
                    logger.warning(
                        f"[LLM Fallback] provider=gemini model={model} operation={operation} "
                        f"attempt={attempt}/{attempts_per_model} transient error: {exc}; "
                        f"retrying in {delay:.2f}s"
                    )
                    await asyncio.sleep(delay)
                    continue

                has_next = index < len(models) - 1
                if has_next:
                    logger.warning(
                        f"[LLM Fallback] provider=gemini model={model} operation={operation} "
                        f"triggered fallback after attempt={attempt}/{attempts_per_model}: {exc}"
                    )
                else:
                    logger.error(
                        f"[LLM Fallback] provider=gemini model={model} operation={operation} "
                        f"exhausted model chain after attempt={attempt}/{attempts_per_model}: {exc}"
                    )
                break
            else:
                logger.info(
                    f"[LLM Router] provider=gemini model={model} operation={operation} succeeded"
                )
                return result

    assert last_error is not None
    raise last_error


def _status_code(exc: BaseException) -> int | None:
    for attr in ("code", "status_code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    if response is not None:
        value = getattr(response, "status_code", None)
        if isinstance(value, int):
            return value
    return None


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    type_name = type(exc).__name__.lower()
    if "timeout" in type_name or "temporar" in type_name:
        return True
    code = _status_code(exc)
    if code in _TRANSIENT_STATUS_CODES:
        return True
    text = f" {exc}".upper()
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def _is_fatal(exc: BaseException) -> bool:
    code = _status_code(exc)
    if code in _FATAL_STATUS_CODES:
        return True
    text = str(exc).upper()
    return any(marker in text for marker in _FATAL_MARKERS)
