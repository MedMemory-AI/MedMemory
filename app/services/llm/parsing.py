"""Small helpers for Gemini text and JSON payloads."""
from __future__ import annotations

import json
import re
from typing import Any


def strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def response_text(response: Any) -> str:
    """Read concatenated text, then a parsed payload, from a Gemini response."""
    text = getattr(response, "text", None)
    parsed = getattr(response, "parsed", None)
    if isinstance(response, dict):
        if not isinstance(text, str):
            text = response.get("text")
        if parsed is None:
            parsed = response.get("parsed")

    if isinstance(text, str) and text.strip():
        return text.strip()
    if parsed is not None:
        if hasattr(parsed, "model_dump_json"):
            return parsed.model_dump_json()
        if isinstance(parsed, str) and parsed.strip():
            return parsed.strip()
        return json.dumps(parsed)
    raise RuntimeError("Gemini response did not include text")
