# app/services/llm/router.py
"""
Provider routing entry points.

Existing Ollama pipelines keep their current imports and behavior.
These coroutines are the parallel entry points:

* LLM_PROVIDER=ollama delegates to the existing Ollama implementations.
* LLM_PROVIDER=gemini uses the Gemini modules and their model chains.
"""
from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Literal

from app.core.logger import logger
from app.services.llm.provider import get_llm_provider


def _ollama_generation_engine():
    from app.services.chat.generator import generation_engine
    return generation_engine


def _ollama_classify():
    from app.services.chat.intent import classify_query_intent
    return classify_query_intent


def _ollama_extract():
    from app.services.ingestion.extraction import extract_structured_clinical_data
    return extract_structured_clinical_data


def _ollama_save_qdrant():
    from app.services.ingestion.store_qdrant import save_extracted_data_to_qdrant
    return save_extracted_data_to_qdrant


def _ollama_retrieve():
    from app.services.chat.retriever import execute_retrieval_engine
    return execute_retrieval_engine


def _ollama_embed_document():
    from app.services.ingestion.store_qdrant import generate_ollama_embeddings
    return generate_ollama_embeddings


async def generate_response(
    cleaned_query: str,
    retrieved_docs: List[Dict[str, Any]],
) -> str:
    provider = get_llm_provider()
    if provider == "ollama":
        logger.info(
            "[LLM Router] provider=ollama operation=chat "
            "delegating to existing Ollama implementation"
        )
        return await _ollama_generation_engine().generate_response(
            cleaned_query,
            retrieved_docs,
        )

    logger.info("[LLM Router] provider=gemini operation=chat routing to Gemini fallback chain")
    from app.services.chat.gemini_generator import gemini_generation_engine
    return await gemini_generation_engine.generate_response(cleaned_query, retrieved_docs)


async def stream_response(
    cleaned_query: str,
    retrieved_docs: List[Dict[str, Any]],
) -> AsyncIterator[str]:
    provider = get_llm_provider()
    if provider == "ollama":
        logger.info(
            "[LLM Router] provider=ollama operation=chat_stream "
            "delegating to existing Ollama implementation"
        )
        async for token in _ollama_generation_engine().stream_response(
            cleaned_query,
            retrieved_docs,
        ):
            yield token
        return

    logger.info(
        "[LLM Router] provider=gemini operation=chat_stream routing to Gemini fallback chain"
    )
    from app.services.chat.gemini_generator import gemini_generation_engine
    async for token in gemini_generation_engine.stream_response(cleaned_query, retrieved_docs):
        yield token


async def classify_query_intent(query: str) -> Literal["structured", "semantic", "hybrid"]:
    provider = get_llm_provider()
    if provider == "ollama":
        logger.info(
            "[LLM Router] provider=ollama operation=intent "
            "delegating to existing Ollama implementation"
        )
        return await _ollama_classify()(query)

    logger.info("[LLM Router] provider=gemini operation=intent routing to Gemini fallback chain")
    from app.services.chat.gemini_intent import classify_query_intent as classify_with_gemini
    return await classify_with_gemini(query)


async def extract_structured_clinical_data(state: Dict[str, Any]) -> Dict[str, Any]:
    provider = get_llm_provider()
    if provider == "ollama":
        logger.info(
            "[LLM Router] provider=ollama operation=extraction "
            "delegating to existing Ollama implementation"
        )
        return await _ollama_extract()(state)

    logger.info(
        "[LLM Router] provider=gemini operation=extraction routing to Gemini fallback chain"
    )
    from app.services.ingestion.gemini_extraction import (
        extract_structured_clinical_data as extract_with_gemini,
    )
    return await extract_with_gemini(state)


async def save_extracted_data_to_qdrant(state: Dict[str, Any]) -> Dict[str, Any]:
    provider = get_llm_provider()
    if provider == "ollama":
        logger.info(
            "[LLM Router] provider=ollama operation=qdrant_upsert "
            "delegating to existing Ollama implementation"
        )
        return await _ollama_save_qdrant()(state)

    logger.info(
        "[LLM Router] provider=gemini operation=qdrant_upsert routing to Gemini embeddings"
    )
    from app.services.ingestion.gemini_store_qdrant import (
        save_extracted_data_to_qdrant as save_with_gemini,
    )
    return await save_with_gemini(state)


async def execute_retrieval_engine(
    patient_id: str,
    query: str,
    intent: Literal["structured", "semantic", "hybrid"],
) -> Dict[str, Any]:
    provider = get_llm_provider()
    if provider == "ollama":
        logger.info(
            "[LLM Router] provider=ollama operation=retrieve "
            "delegating to existing Ollama implementation"
        )
        return await _ollama_retrieve()(patient_id, query, intent)

    logger.info(
        "[LLM Router] provider=gemini operation=retrieve routing to Gemini embeddings"
    )
    from app.services.chat.gemini_retriever import (
        execute_retrieval_engine as retrieve_with_gemini,
    )
    return await retrieve_with_gemini(patient_id, query, intent)


def clean_generated_markdown(text: str) -> str:
    """Clean a finished answer with the active provider's existing cleaner."""
    if get_llm_provider() == "ollama":
        return _ollama_generation_engine()._clean_llm_markdown(text)
    from app.services.chat.gemini_generator import gemini_generation_engine
    return gemini_generation_engine._clean_llm_markdown(text)


async def generate_embeddings(text: str) -> List[float]:
    """Document embedding. Ollama delegates to generate_ollama_embeddings."""
    provider = get_llm_provider()
    if provider == "ollama":
        logger.info(
            "[LLM Router] provider=ollama operation=embed "
            "delegating to existing Ollama implementation"
        )
        return await _ollama_embed_document()(text)

    logger.info("[LLM Router] provider=gemini operation=embed routing to Gemini embeddings")
    from app.services.llm.embeddings import embed_texts
    from app.services.llm.provider import TASK_RETRIEVAL_DOCUMENT

    embedded = await embed_texts([text], TASK_RETRIEVAL_DOCUMENT)
    if len(embedded.vectors) != 1:
        raise RuntimeError("Gemini document embedding did not return a vector")
    return embedded.vectors[0]
