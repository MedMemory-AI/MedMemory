"""Create and check Gemini-specific Qdrant collections."""
from __future__ import annotations

from typing import Any, Optional

from app.core.exception import DatabaseError
from app.core.logger import logger


async def ensure_gemini_collection(
    collection_name: str,
    dimension: int,
    client: Optional[Any] = None,
) -> None:
    """
    Ensure ``collection_name`` exists and stores vectors of ``dimension``.

    An existing collection with a different size is left untouched and the
    write/search is refused, so two embedding spaces cannot share a collection.
    """
    if client is None:
        from app.core.db import get_qdrant_client

        client = get_qdrant_client()

    from qdrant_client.http.models import Distance, VectorParams

    exists = await client.collection_exists(collection_name)
    if not exists:
        logger.info(
            f"[Qdrant Init] Creating Gemini collection '{collection_name}' "
            f"(dimension={dimension})..."
        )
        try:
            await client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=dimension,
                    distance=Distance.COSINE,
                ),
            )
        except Exception as exc:
            if "already exists" not in str(exc).lower():
                raise DatabaseError(
                    f"Unable to create Qdrant collection '{collection_name}': {exc}"
                ) from exc
        else:
            logger.info(
                f"[Qdrant Init] Collection '{collection_name}' initialized successfully."
            )
            return

    info = await client.get_collection(collection_name)
    size = _vector_size(info)
    if size is None:
        raise DatabaseError(
            f"Qdrant collection '{collection_name}' does not expose a vector size. "
            "Refusing to mix an unknown embedding space with Gemini vectors."
        )
    if size != dimension:
        raise DatabaseError(
            f"Qdrant collection '{collection_name}' has dimension {size}, "
            f"which does not match Gemini embedding dimension {dimension}. "
            "Refusing to mix incompatible embedding spaces."
        )


def _vector_size(info: Any) -> Optional[int]:
    config = getattr(info, "config", None)
    params = getattr(config, "params", None)
    vectors = getattr(params, "vectors", None)
    if vectors is None and isinstance(info, dict):
        vectors = info.get("config", {}).get("params", {}).get("vectors")
    return _size_of(vectors)


def _size_of(vectors: Any) -> Optional[int]:
    if vectors is None:
        return None
    if hasattr(vectors, "size"):
        return int(vectors.size)
    if isinstance(vectors, dict):
        if "size" in vectors:
            return int(vectors["size"])
        first = next(iter(vectors.values()), None)
        if hasattr(first, "size"):
            return int(first.size)
        if isinstance(first, dict) and "size" in first:
            return int(first["size"])
    return None
