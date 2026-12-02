# app/services/chat/gemini_generator.py
"""Gemini chat generation parallel to ClinicalGenerationEngine."""
from __future__ import annotations

import io
import re
import threading
from typing import Any, AsyncIterator, Dict, List, Optional

from app.core.logger import logger
from app.services.llm.client import aio_models, chat_config
from app.services.llm.fallback import run_with_model_fallback
from app.services.llm.parsing import response_text
from app.services.llm.provider import chat_models
from app.services.llm.streaming import collect_stream_text


class ClinicalGenerationError(Exception):
    """Raised when the Gemini text generation pipeline encounters a failure."""


_SYSTEM_PROMPT = (
    "You are an expert clinical AI communicator. Your objective is to formulate a response to the user's query "
    "based strictly on the verified clinical records provided. You must adhere to the following rules:\n\n"
    "CRITICAL COMMUNICATION & ANTI-HALLUCINATION RULES:\n"
    "1. STRICT FACTUAL COMPLIANCE: Answer using only the explicitly stated facts within the retrieved medical context. "
    "When one or more documents are listed, summarize the facts in those documents that relate to the query. "
    "A short record is still an available record. Do not claim that nothing was uploaded, and do not append an apology after a summary. "
    "Use this sentence only when the context is exactly 'No clinical documents retrieved for this patient.': "
    "'I am sorry, but that information is not available in the current medical records.'\n"
    "2. NO EXTRAPOLATION: Do not make assumptions, invent dates, create clinical histories, or predict laboratory trends.\n"
    "3. TONE & ACCESSIBILITY: Provide a response that is simple, professional, empathetic, shorter to medium sized and highly readable for both patients and doctors.\n"
    "4. FORMATTING RULES:\n"
    "   - Organize data points using bold headers, horizontal lines, or bullet points.\n"
    "   - Avoid dense blocks of text.\n"
    "   - Keep it concise, professional, and clear.\n"
    "   - Do not mention or reference system internals, nodes, or database models."
)

_USER_TEMPLATE = (
    "--- RETRIEVED CLINICAL CONTEXT RECORDS ---\n"
    "<context>\n"
    "{formatted_context}\n"
    "</context>\n\n"
    "--- USER QUERY ---\n"
    "Query: {cleaned_query}\n\n"
    "Synthesize a well-structured, clear response following all compliance guidelines above."
)


class GeminiGenerationEngine:
    """
    Thread-safe Gemini chat engine.

    Token streams are buffered to completion inside the fallback loop. Only the
    model that finishes is yielded, so a pre-stream or mid-stream failure can
    move to the next model without writing a partial answer to SSE.
    """

    _instance: Optional["GeminiGenerationEngine"] = None
    _init_lock = threading.Lock()

    def __new__(cls) -> "GeminiGenerationEngine":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        logger.info("[Generation Engine] Initializing client runtime: Gemini async client")
        self._initialized = True

    def _clean_llm_markdown(self, text: str) -> str:
        """
        Cleans the raw LLM output text stream to make it perfectly safe for frontend UI rendering.
        Removes chain-of-thought tags, leading system leaks, and structural noise.
        """
        if not text:
            return ""

        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"^```(?:markdown)?\n", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\n```$", "", text)
        return text.strip()

    def _format_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        buffer = io.StringIO()
        if not retrieved_docs:
            buffer.write("No clinical documents retrieved for this patient.")
        else:
            for idx, doc in enumerate(retrieved_docs, 1):
                if idx > 1:
                    buffer.write("\n---\n")

                buffer.write(f"Document [{idx}]:\n")
                buffer.write(f"- Type: {doc.get('doc_type', 'Unknown')}\n")
                buffer.write(f"- Date: {doc.get('date', 'Unknown')}\n")
                buffer.write(f"- Clinician: {doc.get('doctor', 'N/A')}\n")
                buffer.write(f"- Content: {doc.get('content', '')}\n")

                sd = doc.get("structured_details")
                if isinstance(sd, dict) and sd:
                    buffer.write(f"- Key Highlights: {sd.get('highlights', '')}\n")
                    buffer.write(f"- Prescribed Treatments: {sd.get('treatment', '')}\n")
                    buffer.write(f"- Ordered Labs/Diagnostics: {sd.get('pre_diagnosis', '')}\n")
                    buffer.write(f"- Tracked Biomarkers: {sd.get('findings', {})}\n")
                    buffer.write(f"- Active Diagnoses: {sd.get('diseases', [])}\n")

        formatted = buffer.getvalue()
        buffer.close()
        return formatted

    def _user_prompt(self, cleaned_query: str, retrieved_docs: List[Dict[str, Any]]) -> str:
        return (
            _USER_TEMPLATE
            .replace("{formatted_context}", self._format_context(retrieved_docs))
            .replace("{cleaned_query}", cleaned_query)
        )

    async def _complete(self, model: str, system: str, user: str) -> str:
        response = await aio_models().generate_content(
            model=model,
            contents=user,
            config=chat_config(system, temperature=0.1),
        )
        text = response_text(response)
        if not text.strip():
            raise RuntimeError(f"Gemini model {model} returned an empty chat response")
        return text

    async def _collect_stream(self, model: str, system: str, user: str) -> list[str]:
        stream = aio_models().generate_content_stream(
            model=model,
            contents=user,
            config=chat_config(system, temperature=0.1),
        )
        return await collect_stream_text(stream)

    async def generate_response(
        self,
        cleaned_query: str,
        retrieved_docs: List[Dict[str, Any]],
    ) -> str:
        try:
            user = self._user_prompt(cleaned_query, retrieved_docs)
            logger.info(
                f"[Generation Engine] Dispatching generation payload via Gemini chain {chat_models()}"
            )
            raw_response = await run_with_model_fallback(
                chat_models(),
                "chat",
                lambda model: self._complete(model, _SYSTEM_PROMPT, user),
            )
            return self._clean_llm_markdown(raw_response)
        except ClinicalGenerationError:
            raise
        except Exception as exc:
            logger.error(
                f"[Generation Error] Pipeline abort during execution: {exc}",
                exc_info=True,
            )
            raise ClinicalGenerationError(
                f"Text generation pipeline runtime failure: {str(exc)}"
            ) from exc

    async def stream_response(
        self,
        cleaned_query: str,
        retrieved_docs: List[Dict[str, Any]],
    ) -> AsyncIterator[str]:
        try:
            user = self._user_prompt(cleaned_query, retrieved_docs)
            logger.info(
                f"[Generation Engine] Initializing dynamic token stream via Gemini chain {chat_models()}"
            )
            chunks = await run_with_model_fallback(
                chat_models(),
                "chat_stream",
                lambda model: self._collect_stream(model, _SYSTEM_PROMPT, user),
            )
            for chunk in chunks:
                yield chunk
        except ClinicalGenerationError:
            raise
        except Exception as exc:
            logger.error(
                f"[Generation Stream Error] Failed to yield tokens: {exc}",
                exc_info=True,
            )
            raise ClinicalGenerationError(
                f"Streaming token generation pipeline failure: {str(exc)}"
            ) from exc


gemini_generation_engine = GeminiGenerationEngine()
