# app/services/chat/gemini_retriever.py
"""Gemini query embeddings and Qdrant retrieval parallel to the Ollama retriever."""
from __future__ import annotations

import asyncio
import uuid
from typing import Any, Dict, List, Literal

from qdrant_client.http.models import FieldCondition, Filter, MatchValue, PointStruct

from app.core.logger import logger
from app.services.llm.embeddings import embed_texts
from app.services.llm.provider import TASK_RETRIEVAL_DOCUMENT, TASK_RETRIEVAL_QUERY
from app.services.llm.qdrant_collection import ensure_gemini_collection


async def retrieve_qdrant_docs(
    patient_id: str,
    query_vector: List[float],
    collection_name: str,
    limit: int = 10,
    client: Any = None,
) -> List[Dict[str, Any]]:
    """Vector search filtered by patient_id against one Gemini collection."""
    if client is None:
        from app.core.db import get_qdrant_client
        client = get_qdrant_client()

    try:
        qdrant_client = client
        response = await qdrant_client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter={
                "must": [
                    {"key": "patient_id", "match": {"value": patient_id}}
                ]
            },
            limit=limit,
        )

        retrieved_chunks = []
        for hit in response.points:
            payload = hit.payload or {}
            retrieved_chunks.append({
                "score": round(hit.score, 4),
                "postgres_id": payload.get("postgres_id"),
                "doc_type": payload.get("doc_type"),
                "date": str(payload.get("date")),
                "doctor": payload.get("doctor"),
                "content": payload.get("page_content", ""),
            })
        return retrieved_chunks
    except Exception as exc:
        logger.error(f"[Qdrant Retriever] Failed to execute vector search: {exc}", exc_info=True)
        return []


def _patient_filter(patient_id: str) -> Filter:
    return Filter(
        must=[FieldCondition(key="patient_id", match=MatchValue(value=patient_id))]
    )


def _payload_dict(record: Any) -> Dict[str, Any]:
    payload = getattr(record, "payload", None)
    if payload is None and isinstance(record, dict):
        payload = record.get("payload")
    return dict(payload or {})


def _row_dict(record: Any) -> Dict[str, Any]:
    if isinstance(record, dict):
        return record
    if hasattr(record, "model_dump"):
        return record.model_dump()
    if hasattr(record, "dict"):
        return record.dict()
    return dict(getattr(record, "__dict__", {}))


def _text_from_row(row: Dict[str, Any]) -> str:
    """Build search text for a Postgres document that has no stored summary."""
    findings = row.get("findings") or {}
    if isinstance(findings, dict):
        finding_text = ", ".join(f"{key}: {value}" for key, value in findings.items())
    else:
        finding_text = str(findings or "")
    diseases = row.get("diseases") or []
    disease_text = ", ".join(str(item) for item in diseases) if isinstance(diseases, list) else str(diseases)
    lines = [
        f"Type: {row.get('docType') or row.get('doc_type') or ''}".rstrip(),
        f"Date: {row.get('date') or ''}".rstrip(),
        f"Clinician: {row.get('doctor') or ''}".rstrip(),
        f"Highlights: {row.get('highlights') or ''}".rstrip(),
        f"Treatment: {row.get('treatment') or ''}".rstrip(),
        f"Diagnostics: {row.get('preDiagnosis') or row.get('pre_diagnosis') or ''}".rstrip(),
        f"Findings: {finding_text}".rstrip(),
        f"Diseases: {disease_text}".rstrip(),
    ]
    return "\n".join(line for line in lines if not line.endswith(":"))


async def _scroll_patient_points(client: Any, collection_name: str, patient_id: str) -> List[Any]:
    points: List[Any] = []
    offset = None
    while True:
        batch, offset = await client.scroll(
            collection_name=collection_name,
            scroll_filter=_patient_filter(patient_id),
            limit=64,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(batch or [])
        if offset is None:
            break
    return points


async def _postgres_rows(patient_id: str) -> List[Dict[str, Any]]:
    """Documents already saved for this patient. Failure leaves the Qdrant texts in place."""
    try:
        from app.core.db import connect_db, db

        await connect_db()
        records = await asyncio.wait_for(
            db.document.find_many(where={"patientId": patient_id}),
            timeout=3,
        )
    except Exception as exc:
        logger.warning(
            f"[Retrieval Engine] Could not read Postgres documents for Gemini indexing: {exc}"
        )
        return []
    return [_row_dict(record) for record in records or []]


async def index_missing_patient_vectors(
    patient_id: str,
    model: str,
    dimension: int,
    collection_name: str,
    client: Any = None,
) -> None:
    """
    Copy this patient's existing document text into the active Gemini collection.

    Ollama vectors live in ``clinical_documents`` and cannot be searched with a
    Gemini query vector. The stored text is embedded with ``model`` and written
    into ``collection_name``. Documents already present there are left as they are.
    """
    if client is None:
        from app.core.db import get_qdrant_client
        client = get_qdrant_client()

    try:
        listing = await client.get_collections()
        collection_names = [item.name for item in getattr(listing, "collections", [])]
    except Exception as exc:
        logger.warning(f"[Retrieval Engine] Could not list Qdrant collections: {exc}")
        collection_names = []

    documents: Dict[str, Dict[str, Any]] = {}
    for name in collection_names:
        if name == collection_name:
            continue
        try:
            points = await _scroll_patient_points(client, name, patient_id)
        except Exception as exc:
            logger.warning(
                f"[Retrieval Engine] Skipping collection '{name}' while collecting documents: {exc}"
            )
            continue
        for point in points:
            payload = _payload_dict(point)
            postgres_id = str(payload.get("postgres_id") or "").strip()
            text = str(payload.get("page_content") or "").strip()
            if not postgres_id or not text or postgres_id in documents:
                continue
            documents[postgres_id] = {
                "patient_id": payload.get("patient_id") or patient_id,
                "doc_type": payload.get("doc_type"),
                "date": payload.get("date") or "1970-01-01",
                "doctor": payload.get("doctor") or "Unknown Clinician",
                "postgres_id": postgres_id,
                "page_content": text,
            }

    for row in await _postgres_rows(patient_id):
        postgres_id = str(row.get("id") or "").strip()
        if not postgres_id or postgres_id in documents:
            continue
        text = _text_from_row(row)
        if not text:
            continue
        documents[postgres_id] = {
            "patient_id": patient_id,
            "doc_type": row.get("docType") or row.get("doc_type"),
            "date": str(row.get("date") or "1970-01-01"),
            "doctor": row.get("doctor") or "Unknown Clinician",
            "postgres_id": postgres_id,
            "page_content": text,
        }

    if not documents:
        return

    try:
        existing_points = await _scroll_patient_points(client, collection_name, patient_id)
    except Exception as exc:
        logger.warning(
            f"[Retrieval Engine] Could not read '{collection_name}' before indexing: {exc}"
        )
        existing_points = []
    already_indexed = {
        str(_payload_dict(point).get("postgres_id") or "").strip()
        for point in existing_points
    }
    missing = [
        item for postgres_id, item in documents.items()
        if postgres_id not in already_indexed
    ]
    if not missing:
        return

    logger.info(
        f"[Retrieval Engine] Indexing {len(missing)} existing document(s) into "
        f"'{collection_name}' with {model}"
    )
    try:
        embedded = await embed_texts(
            [item["page_content"] for item in missing],
            TASK_RETRIEVAL_DOCUMENT,
            models=[model],
        )
    except Exception as exc:
        logger.error(
            f"[Retrieval Engine] Failed to embed existing documents for Gemini search: {exc}",
            exc_info=True,
        )
        return

    if embedded.model != model or len(embedded.vectors) != len(missing):
        logger.error(
            "[Retrieval Engine] Existing-document embedding did not match the query model. "
            f"Expected {model} x {len(missing)}, got {embedded.model} x {len(embedded.vectors)}."
        )
        return
    if embedded.dimension != dimension:
        logger.error(
            f"[Retrieval Engine] Existing-document embedding dimension {embedded.dimension} "
            f"does not match collection dimension {dimension}."
        )
        return

    points = []
    for item, vector in zip(missing, embedded.vectors):
        points.append(
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection_name}:{item['postgres_id']}")),
                vector=vector,
                payload=item,
            )
        )
    try:
        await client.upsert(collection_name=collection_name, wait=True, points=points)
    except Exception as exc:
        logger.error(
            f"[Retrieval Engine] Failed to store existing documents in '{collection_name}': {exc}",
            exc_info=True,
        )
        return
    logger.info(
        f"[Retrieval Engine] Stored {len(points)} document vector(s) in '{collection_name}'."
    )


async def execute_retrieval_engine(
    patient_id: str,
    query: str,
    intent: Literal["structured", "semantic", "hybrid"],
) -> Dict[str, Any]:
    """
    Same hybrid retrieval flow as the Ollama engine, using RETRIEVAL_QUERY
    embeddings and the collection for the model that produced them.
    """
    logger.info(f"[Retrieval Engine] Embedding query: '{query}'")
    try:
        embedded = await embed_texts([query], TASK_RETRIEVAL_QUERY)
    except Exception as exc:
        logger.error(f"[Embeddings Service] Gemini generation failed: {exc}")
        raise RuntimeError("Failed to generate vector representation of user query.") from exc

    if not embedded.vectors:
        raise RuntimeError("Failed to generate vector representation of user query.")

    logger.info(
        f"[Retrieval Engine] provider=gemini model={embedded.model} "
        f"collection={embedded.collection_name} task={embedded.task_type}"
    )
    await ensure_gemini_collection(embedded.collection_name, embedded.dimension)

    logger.info("[Retrieval Engine] Fetching Qdrant matches for current patient context.")
    await index_missing_patient_vectors(
        patient_id=patient_id,
        model=embedded.model,
        dimension=embedded.dimension,
        collection_name=embedded.collection_name,
    )
    semantic_chunks = await retrieve_qdrant_docs(
        patient_id,
        embedded.vectors[0],
        embedded.collection_name,
        limit=10,
    )
    if not semantic_chunks:
        return {"docs": []}

    # Every intent gets the structured record. Semantic used to return the short
    # vector summary only, so the model treated real lab results as missing.
    logger.info(f"[Retrieval Engine] Intent is '{intent.upper()}'. Activating Postgres fetch...")
    from app.services.chat.retriever import retrieve_postgres_docs

    postgres_ids = list({
        chunk["postgres_id"]
        for chunk in semantic_chunks
        if chunk.get("postgres_id")
    })
    structured_map = await retrieve_postgres_docs(postgres_ids)

    enriched_docs = []
    for chunk in semantic_chunks:
        p_id = chunk.get("postgres_id")
        doc_item = {
            "score": chunk["score"],
            "postgres_id": p_id,
            "doc_type": chunk["doc_type"],
            "date": chunk["date"],
            "doctor": chunk["doctor"],
            "content": chunk["content"],
        }
        if p_id and p_id in structured_map:
            doc_item["structured_details"] = structured_map[p_id]
        enriched_docs.append(doc_item)
    return {"docs": enriched_docs}
