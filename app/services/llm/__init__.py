"""Dual-provider routing. Existing Ollama modules are not imported from here at load time."""
from app.services.llm.provider import LLMProviderConfigError, get_llm_provider
from app.services.llm.router import (
    classify_query_intent,
    execute_retrieval_engine,
    extract_structured_clinical_data,
    generate_embeddings,
    generate_response,
    save_extracted_data_to_qdrant,
    stream_response,
)

__all__ = [
    "LLMProviderConfigError",
    "classify_query_intent",
    "execute_retrieval_engine",
    "extract_structured_clinical_data",
    "generate_embeddings",
    "generate_response",
    "get_llm_provider",
    "save_extracted_data_to_qdrant",
    "stream_response",
]
