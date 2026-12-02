"""Collect a Gemini token stream before any caller observes it."""
from __future__ import annotations

import inspect
from typing import Any


async def collect_stream_text(stream: Any) -> list[str]:
    """
    Buffer one model stream to completion.

    Pre-stream and mid-stream exceptions propagate with nothing returned, so
    the caller can discard a partial buffer and try the next model before any
    token is written to an SSE response.
    """
    if inspect.isawaitable(stream) and not hasattr(stream, "__aiter__"):
        stream = await stream

    chunks: list[str] = []
    async for chunk in stream:
        text = chunk if isinstance(chunk, str) else getattr(chunk, "text", None)
        if text:
            chunks.append(text)

    if not chunks:
        raise RuntimeError("Gemini returned an empty stream")
    return chunks
