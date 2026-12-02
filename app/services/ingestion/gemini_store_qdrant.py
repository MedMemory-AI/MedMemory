# app/services/ingestion/gemini_store_qdrant.py
"""Index clinical summaries with Gemini document embeddings."""
from __future__ import annotations

import uuid
from typing import Any, Dict

from qdrant_client.http.models import PointStruct

from app.core.exception import DatabaseError
from app.core.logger import logger
from app.services.llm.embeddings import embed_texts
from app.services.llm.provider import TASK_RETRIEVAL_DOCUMENT
from app.services.llm.qdrant_collection import ensure_gemini_collection


async def save_extracted_data_to_qdrant(
    state: Dict[str, Any],
    client: Any = None,
) -> Dict[str, Any]:
    """
    Step 7 indexing task.

    Uses RETRIEVAL_DOCUMENT and writes into the collection named for the
    embedding model and dimension that produced the vector.
    """
    patient_id = state.get("patient_id")
    doc_type = state.get("doc_type")
    db_record_id = state.get("db_record_id")
    clinical_metadata = state.get("clinical_metadata") or {}

    summary_text = clinical_metadata.get("summary", "").strip()
    if not summary_text:
        logger.warning(
            "[Step 7/8 Aborted] Skipping vector search indexing: No 'summary' attribute present."
        )
        return state

    if client is None:
        from app.core.db import get_qdrant_client

        try:
            client = get_qdrant_client()
        except RuntimeError as r_err:
            raise DatabaseError(str(r_err)) from r_err

    logger.info(f"[Step 7/8 Started] Target indexing: Patient '[REDACTED]' - DocType '{doc_type}'")

    raw_date = clinical_metadata.get("date") or "1970-01-01"
    doctor_name = clinical_metadata.get("doctor") or "Unknown Clinician"

    try:
        embedded = await embed_texts([summary_text], TASK_RETRIEVAL_DOCUMENT)
    except Exception as err:
        logger.error(f"[Embeddings Engine] Failed fetching vectors from Gemini: {err}")
        raise DatabaseError(f"Embedding generation service failure: {str(err)}") from err

    if len(embedded.vectors) != 1:
        raise DatabaseError(
            "Embedding generation service failure: document embedding count did not match the summary"
        )

    dense_vector = embedded.vectors[0]
    await ensure_gemini_collection(embedded.collection_name, embedded.dimension, client=client)

    point_payload = {
        "patient_id": patient_id,
        "doc_type": doc_type,
        "date": raw_date,
        "doctor": doctor_name,
        "postgres_id": db_record_id,
        "page_content": summary_text,
    }

    try:
        point_id = str(uuid.uuid4())
        await client.upsert(
            collection_name=embedded.collection_name,
            wait=True,
            points=[
                PointStruct(
                    id=point_id,
                    vector=dense_vector,
                    payload=point_payload,
                )
            ],
        )
        state["qdrant_point_id"] = point_id
        logger.info(
            f"[Step 7/8 Completed] Vector stored successfully inside Qdrant point '{point_id}' "
            f"(provider=gemini model={embedded.model} collection={embedded.collection_name})."
        )
    except Exception as exc:
        logger.error(
            f"[Qdrant Write Error] Failed writing embeddings point into storage layout: {exc}",
            exc_info=True,
        )
        raise DatabaseError(f"Vector engine execution failure: {str(exc)}") from exc

    return state
