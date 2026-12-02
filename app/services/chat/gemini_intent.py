# app/services/chat/gemini_intent.py
"""Gemini slow-path intent classification. Heuristics stay on the Ollama module."""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ValidationError

from app.core.logger import logger
from app.services.chat.intent import (
    IntentCategory,
    INTENT_SYSTEM_PROMPT,
    classify_intent_heuristics,
)
from app.services.llm.client import aio_models, chat_config
from app.services.llm.fallback import run_with_model_fallback
from app.services.llm.parsing import response_text, strip_json_fences
from app.services.llm.provider import chat_models


class IntentResult(BaseModel):
    intent: Literal["structured", "semantic", "hybrid"]


async def classify_query_intent(query: str) -> IntentCategory:
    """
    Fast-path heuristics, then the Gemini chat model chain.

    Any exhausted chain returns ``hybrid``, matching the Ollama classifier.
    """
    heuristic_intent = classify_intent_heuristics(query)
    if heuristic_intent:
        logger.info(f"[Intent Router] Fast-Path Match Resolved: '{heuristic_intent.upper()}'")
        return heuristic_intent

    logger.info("[Intent Router] Query ambiguous. Executing Slow-Path LLM Fallback...")
    try:
        return await run_with_model_fallback(
            chat_models(),
            "intent",
            lambda model: _classify_with_model(model, query),
        )
    except Exception as err:
        logger.warning(
            f"[Intent Classifier] Failed classifying query. Falling back to 'hybrid'. Error: {err}"
        )
        return "hybrid"


async def _classify_with_model(model: str, query: str) -> IntentCategory:
    response = await aio_models().generate_content(
        model=model,
        contents=f'Classify this query: "{query}"',
        config=chat_config(
            INTENT_SYSTEM_PROMPT,
            temperature=0.0,
            response_schema=IntentResult,
        ),
    )
    raw_output = strip_json_fences(response_text(response))
    try:
        parsed = IntentResult.model_validate_json(raw_output)
    except ValidationError:
        try:
            payload = json.loads(raw_output)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Model returned invalid category payload: {raw_output!r}") from exc
        parsed = IntentResult.model_validate(payload)
    return parsed.intent
