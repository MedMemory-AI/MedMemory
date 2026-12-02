"""Gemini embedding batches with stable chunk order and L2 normalization."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from app.services.llm.client import aio_models, embed_config
from app.services.llm.fallback import run_with_model_fallback
from app.services.llm.provider import (
    TASK_RETRIEVAL_DOCUMENT,
    TASK_RETRIEVAL_QUERY,
    collection_name_for,
    embed_batch_size,
    embed_dimension,
    embed_models,
    LLMProviderConfigError,
)


@dataclass(frozen=True)
class EmbeddingBatch:
    vectors: list[list[float]]
    model: str
    dimension: int
    collection_name: str
    task_type: str


def is_gemini_embedding_001(model: str) -> bool:
    token = model.strip().lower().split("/")[-1]
    return token == "gemini-embedding-001" or token.startswith("gemini-embedding-001@")


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(component * component for component in vector))
    if norm == 0.0:
        return list(vector)
    return [component / norm for component in vector]


def maybe_l2_normalize(model: str, dimension: int, vector: list[float]) -> list[float]:
    """
    gemini-embedding-001 documents require L2 normalization when the requested
    output dimensionality is below the native 3072 dimensions.
    """
    if dimension < 3072 and is_gemini_embedding_001(model):
        return l2_normalize(vector)
    return list(vector)


async def embed_texts(
    texts: list[str],
    task_type: str,
    models: list[str] | None = None,
) -> EmbeddingBatch:
    """
    Embed every text with one successful model.

    Batches are concatenated in input order. A failure in any batch discards
    that attempt so a later model never inherits a partial vector list.

    ``models`` locks the attempt to that chain. Retrieval uses this so document
    vectors are written with the same model that embedded the query.
    """
    if task_type not in {TASK_RETRIEVAL_DOCUMENT, TASK_RETRIEVAL_QUERY}:
        raise LLMProviderConfigError(
            f"Invalid embedding task_type={task_type!r}. "
            "Expected 'RETRIEVAL_DOCUMENT' or 'RETRIEVAL_QUERY'."
        )

    dimension = embed_dimension()
    if models is None:
        model_chain = embed_models()
    else:
        model_chain = [item.strip() for item in models if item and item.strip()]
        if not model_chain:
            raise LLMProviderConfigError(
                "embed_texts requires at least one model when models is provided."
            )
    if not texts:
        model = model_chain[0]
        return EmbeddingBatch(
            vectors=[],
            model=model,
            dimension=dimension,
            collection_name=collection_name_for(model, dimension),
            task_type=task_type,
        )

    async def _call(model: str) -> EmbeddingBatch:
        vectors: list[list[float]] = []
        batch_size = embed_batch_size()
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            embedded = await _embed_batch(model, batch, task_type, dimension)
            if len(embedded) != len(batch):
                raise RuntimeError(
                    f"Gemini model {model} returned {len(embedded)} embeddings "
                    f"for {len(batch)} inputs"
                )
            vectors.extend(embedded)
        return EmbeddingBatch(
            vectors=vectors,
            model=model,
            dimension=dimension,
            collection_name=collection_name_for(model, dimension),
            task_type=task_type,
        )

    return await run_with_model_fallback(model_chain, "embed", _call)


async def _embed_batch(
    model: str,
    batch: list[str],
    task_type: str,
    dimension: int,
) -> list[list[float]]:
    response = await aio_models().embed_content(
        model=model,
        contents=list(batch),
        config=embed_config(task_type, dimension),
    )
    raw_embeddings = getattr(response, "embeddings", None)
    if raw_embeddings is None and isinstance(response, dict):
        raw_embeddings = response.get("embeddings")
    if raw_embeddings is None:
        raise RuntimeError(f"Gemini model {model} returned no embeddings")

    vectors: list[list[float]] = []
    for item in raw_embeddings:
        values = item["values"] if isinstance(item, dict) else getattr(item, "values", None)
        if values is None:
            raise RuntimeError(
                f"Gemini model {model} returned an embedding without values"
            )
        vector = [float(component) for component in values]
        if len(vector) != dimension:
            raise RuntimeError(
                f"Gemini model {model} returned dimension {len(vector)}; "
                f"expected {dimension}"
            )
        vectors.append(maybe_l2_normalize(model, dimension, vector))
    return vectors
