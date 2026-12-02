"""Routing, fallback, streaming, and embedding behavior for the Gemini path."""
from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.core.exception import DatabaseError
from app.schemas.ingestion import ClinicalExtractionSchema
from app.services.ingestion.gemini_extraction import (
    GeminiExtractionResponse,
    LLMClinicalDocumentSchema,
    to_clinical_schema,
)
from app.services.llm.embeddings import (
    EmbeddingBatch,
    is_gemini_embedding_001,
    l2_normalize,
    maybe_l2_normalize,
)
from app.services.llm.provider import (
    LLMProviderConfigError,
    collection_name_for,
    get_llm_provider,
)


class _EnvCase(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = os.environ.copy()

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved)


class ProviderTests(_EnvCase):
    def test_default_and_normalization(self) -> None:
        os.environ.pop("LLM_PROVIDER", None)
        self.assertEqual(get_llm_provider(), "ollama")

        os.environ["LLM_PROVIDER"] = "  Gemini  "
        self.assertEqual(get_llm_provider(), "gemini")

        os.environ["LLM_PROVIDER"] = "OLLAMA"
        self.assertEqual(get_llm_provider(), "ollama")

    def test_invalid_provider_raises(self) -> None:
        os.environ["LLM_PROVIDER"] = "openai"
        with self.assertRaises(LLMProviderConfigError) as caught:
            get_llm_provider()
        self.assertIn("openai", str(caught.exception))
        self.assertIn("gemini", str(caught.exception))

    def test_collection_names_isolate_model_and_dimension(self) -> None:
        first = collection_name_for("gemini-embedding-001", 1024)
        second = collection_name_for("gemini-embedding-2", 1024)
        third = collection_name_for("gemini-embedding-001", 768)
        self.assertNotEqual(first, second)
        self.assertNotEqual(first, third)
        self.assertNotEqual(first, "clinical_documents")
        self.assertIn("gemini", first)
        self.assertIn("1024", first)

    def test_l2_normalize_only_for_reduced_embedding_001(self) -> None:
        raw = [3.0, 4.0]
        normalized = l2_normalize(raw)
        self.assertAlmostEqual(normalized[0], 0.6)
        self.assertAlmostEqual(normalized[1], 0.8)
        self.assertEqual(l2_normalize([0.0, 0.0]), [0.0, 0.0])

        self.assertTrue(is_gemini_embedding_001("models/gemini-embedding-001"))
        self.assertEqual(
            maybe_l2_normalize("gemini-embedding-001", 1024, raw)[0],
            normalized[0],
        )
        self.assertEqual(maybe_l2_normalize("gemini-embedding-001", 3072, raw), raw)
        self.assertEqual(maybe_l2_normalize("gemini-embedding-2", 1024, raw), raw)


class _StatusError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class FallbackTests(_EnvCase):
    def test_retries_then_falls_through(self) -> None:
        os.environ["GEMINI_MAX_RETRIES"] = "1"
        os.environ["GEMINI_RETRY_BASE_SECONDS"] = "0.5"
        os.environ["GEMINI_RETRY_MAX_SECONDS"] = "8"

        calls: list[str] = []

        async def _call(model: str) -> str:
            calls.append(model)
            if model == "first" and calls.count("first") < 2:
                raise _StatusError(503, "unavailable")
            if model == "first":
                raise _StatusError(429, "rate limit")
            return "ok"

        async def _run() -> tuple[str, list[float]]:
            from app.services.llm.fallback import run_with_model_fallback

            delays: list[float] = []

            async def _sleep(delay: float) -> None:
                delays.append(delay)

            with patch("app.services.llm.fallback.asyncio.sleep", new=_sleep):
                result = await run_with_model_fallback(["first", "second"], "chat", _call)
            return result, delays

        result, delays = _run_async(_run())
        self.assertEqual(result, "ok")
        self.assertEqual(calls, ["first", "first", "second"])
        self.assertEqual(delays, [0.5])

    def test_non_retryable_skips_retries_and_fatal_stops(self) -> None:
        os.environ["GEMINI_MAX_RETRIES"] = "5"
        calls: list[str] = []

        async def _call(model: str) -> str:
            calls.append(model)
            if model == "bad":
                raise _StatusError(400, "invalid argument")
            return model

        async def _run_bad() -> None:
            from app.services.llm.fallback import run_with_model_fallback

            with patch("app.services.llm.fallback.asyncio.sleep", new=AsyncMock()):
                return await run_with_model_fallback(["bad", "good"], "chat", _call)

        self.assertEqual(_run_async(_run_bad()), "good")
        self.assertEqual(calls, ["bad", "good"])

        calls.clear()

        async def _fatal(model: str) -> str:
            calls.append(model)
            raise _StatusError(401, "unauthenticated")

        async def _run_fatal() -> None:
            from app.services.llm.fallback import run_with_model_fallback

            with patch("app.services.llm.fallback.asyncio.sleep", new=AsyncMock()):
                await run_with_model_fallback(["bad", "good"], "chat", _fatal)

        with self.assertRaises(_StatusError):
            _run_async(_run_fatal())
        self.assertEqual(calls, ["bad"])


class StreamAndExtractionTests(_EnvCase):
    def _gemini_env(self) -> None:
        os.environ["LLM_PROVIDER"] = "gemini"
        os.environ["GEMINI_API_KEY"] = "test-key"
        os.environ["GEMINI_CHAT_MODELS"] = "pre,bad,good"
        os.environ["GEMINI_MAX_RETRIES"] = "0"

    def test_stream_discards_partial_tokens_before_sse(self) -> None:
        self._gemini_env()
        seen: list[str] = []

        class _Models:
            async def generate_content_stream(self, model, contents, config):
                seen.append(model)
                if model == "pre":
                    raise _StatusError(503, "before stream")

                async def _bad():
                    yield SimpleNamespace(text="PARTIAL")
                    raise _StatusError(503, "mid stream")

                async def _good():
                    yield SimpleNamespace(text="Hello")
                    yield SimpleNamespace(text=" world")

                return _bad() if model == "bad" else _good()

        async def _collect() -> list[str]:
            from app.services.chat.gemini_generator import gemini_generation_engine

            with patch(
                "app.services.chat.gemini_generator.aio_models",
                return_value=_Models(),
            ), patch(
                "app.services.chat.gemini_generator.chat_config",
                return_value={},
            ):
                return [
                    token
                    async for token in gemini_generation_engine.stream_response("headache", [])
                ]

        tokens = _run_async(_collect())
        self.assertEqual(tokens, ["Hello", " world"])
        self.assertNotIn("PARTIAL", tokens)
        self.assertEqual(seen, ["pre", "bad", "good"])

    def test_extraction_enforces_schema_across_fallback_models(self) -> None:
        self._gemini_env()
        os.environ["GEMINI_CHAT_MODELS"] = "bad,good"
        recorded: list[tuple] = []

        payload = {
            "date": "2026-03-29",
            "doctor": "Dr. Jane Smith",
            "highlights": "",
            "treatment": "aspirin 81mg daily",
            "pre_diagnosis": "CBC",
            "findings": {"HbA1c": "6.4%"},
            "diseases": ["anemia"],
            "summary": "Aspirin prescribed. HbA1c is 6.4%. CBC ordered.",
        }

        class _Models:
            async def generate_content(self, model, contents, config):
                if model == "bad":
                    return SimpleNamespace(text="not json")
                return SimpleNamespace(text=json.dumps(payload))

        def _config(system, temperature, response_schema=None):
            recorded.append((temperature, response_schema))
            return {}

        async def _extract():
            from app.services.ingestion.gemini_extraction import gemini_extraction_engine

            with patch(
                "app.services.ingestion.gemini_extraction.aio_models",
                return_value=_Models(),
            ), patch(
                "app.services.ingestion.gemini_extraction.chat_config",
                side_effect=_config,
            ):
                return await gemini_extraction_engine.extract("report", "raw", "context")

        result = _run_async(_extract())
        self.assertIsInstance(result, ClinicalExtractionSchema)
        self.assertIsNone(result.highlights)
        self.assertEqual(result.findings, {"HbA1c": "6.4%"})
        self.assertEqual(result.summary, payload["summary"])
        self.assertTrue(all(schema is GeminiExtractionResponse for _, schema in recorded))
        self.assertTrue(all(temperature == 0.0 for temperature, _ in recorded))
        self.assertEqual(
            set(LLMClinicalDocumentSchema.model_fields),
            set(ClinicalExtractionSchema.model_fields),
        )

    def test_empty_highlights_map_like_the_ollama_engine(self) -> None:
        raw = LLMClinicalDocumentSchema(
            date=None,
            doctor=None,
            highlights="",
            treatment="",
            pre_diagnosis="",
            findings={},
            diseases=[],
            summary="Summary only.",
        )
        mapped = to_clinical_schema(raw)
        self.assertIsNone(mapped.highlights)
        self.assertIsNone(mapped.treatment)
        self.assertEqual(mapped.summary, "Summary only.")


class EmbeddingTests(_EnvCase):
    def test_batch_order_task_type_and_normalization(self) -> None:
        os.environ["GEMINI_EMBED_MODELS"] = "gemini-embedding-001,gemini-embedding-2"
        os.environ["GEMINI_EMBED_DIMENSIONALITY"] = "2"
        os.environ["GEMINI_EMBED_BATCH_SIZE"] = "2"
        os.environ["GEMINI_MAX_RETRIES"] = "0"
        texts = ["a", "b", "c", "d", "e"]
        seen_batches: list[list[str]] = []
        seen_tasks: list[str] = []

        class _Models:
            async def embed_content(self, model, contents, config):
                seen_batches.append(list(contents))
                seen_tasks.append(config["task_type"])
                if model == "gemini-embedding-001":
                    raise _StatusError(503, "embed unavailable")
                vectors = []
                for index, _text in enumerate(contents):
                    vectors.append(SimpleNamespace(values=[float(index + 1), 0.0]))
                return SimpleNamespace(embeddings=vectors)

        def _config(task_type, dimension):
            self.assertEqual(dimension, 2)
            return {"task_type": task_type, "output_dimensionality": dimension}

        async def _embed(task_type: str):
            from app.services.llm.embeddings import embed_texts

            with patch(
                "app.services.llm.embeddings.aio_models",
                return_value=_Models(),
            ), patch(
                "app.services.llm.embeddings.embed_config",
                side_effect=_config,
            ):
                return await embed_texts(texts, task_type)

        document = _run_async(_embed("RETRIEVAL_DOCUMENT"))
        self.assertEqual(document.model, "gemini-embedding-2")
        self.assertEqual(seen_tasks, ["RETRIEVAL_DOCUMENT"] * 4)
        self.assertEqual(
            seen_batches,
            [["a", "b"], ["a", "b"], ["c", "d"], ["e"]],
        )
        self.assertEqual([vector[0] for vector in document.vectors], [1.0, 2.0, 1.0, 2.0, 1.0])
        self.assertIn("gemini-embedding-2", document.collection_name)
        self.assertIn("2", document.collection_name)
        self.assertNotIn("gemini-embedding-001", document.collection_name)

        seen_batches.clear()
        seen_tasks.clear()

        class _NormalizeModels:
            async def embed_content(self, model, contents, config):
                return SimpleNamespace(
                    embeddings=[SimpleNamespace(values=[3.0, 4.0]) for _ in contents]
                )

        async def _normalized():
            from app.services.llm.embeddings import embed_texts

            with patch(
                "app.services.llm.embeddings.aio_models",
                return_value=_NormalizeModels(),
            ), patch(
                "app.services.llm.embeddings.embed_config",
                side_effect=_config,
            ):
                os.environ["GEMINI_EMBED_MODELS"] = "gemini-embedding-001"
                return await embed_texts(["only"], "RETRIEVAL_QUERY")

        normalized = _run_async(_normalized())
        self.assertAlmostEqual(normalized.vectors[0][0], 0.6)
        self.assertAlmostEqual(normalized.vectors[0][1], 0.8)
        self.assertEqual(normalized.task_type, "RETRIEVAL_QUERY")


class QdrantAndRouterTests(_EnvCase):
    def test_existing_collection_dimension_mismatch_is_refused(self) -> None:
        from app.services.llm.qdrant_collection import ensure_gemini_collection

        class _Client:
            async def collection_exists(self, name):
                return True

            async def get_collection(self, name):
                return SimpleNamespace(
                    config=SimpleNamespace(
                        params=SimpleNamespace(vectors=SimpleNamespace(size=768))
                    )
                )

        async def _check():
            await ensure_gemini_collection("clinical_documents__gemini__m__1024", 1024, client=_Client())

        with self.assertRaises(DatabaseError):
            _run_async(_check())

    def test_ollama_router_delegates_without_calling_gemini(self) -> None:
        os.environ["LLM_PROVIDER"] = "ollama"
        os.environ.pop("GEMINI_API_KEY", None)

        async def _classify(query: str) -> str:
            return "semantic"

        async def _run():
            from app.services.llm.router import classify_query_intent

            with patch("app.services.llm.router._ollama_classify", return_value=_classify), patch(
                "app.services.chat.gemini_intent.classify_query_intent",
                new=AsyncMock(side_effect=AssertionError("gemini intent was called")),
            ):
                return await classify_query_intent("unmatched query")

        self.assertEqual(_run_async(_run()), "semantic")

    def test_missing_gemini_key_is_a_configuration_error(self) -> None:
        os.environ.pop("GEMINI_API_KEY", None)
        from app.services.llm.client import reset_gemini_client
        from app.services.llm.provider import require_gemini_api_key

        reset_gemini_client()
        with self.assertRaises(LLMProviderConfigError):
            require_gemini_api_key()

    def test_store_writes_the_successful_model_collection(self) -> None:
        os.environ["LLM_PROVIDER"] = "gemini"

        class _Client:
            def __init__(self) -> None:
                self.points = None
                self.collection = None

            async def collection_exists(self, name):
                return False

            async def create_collection(self, collection_name, vectors_config):
                self.collection = (collection_name, vectors_config.size)

            async def upsert(self, collection_name, wait, points):
                self.points = points
                self.upsert_collection = collection_name

        client = _Client()
        batch = EmbeddingBatch(
            vectors=[[0.6, 0.8]],
            model="gemini-embedding-001",
            dimension=2,
            collection_name="clinical_documents__gemini__gemini-embedding-001__2",
            task_type="RETRIEVAL_DOCUMENT",
        )

        async def _save():
            from app.services.ingestion.gemini_store_qdrant import save_extracted_data_to_qdrant

            with patch(
                "app.services.ingestion.gemini_store_qdrant.embed_texts",
                new=AsyncMock(return_value=batch),
            ) as embed:
                state = await save_extracted_data_to_qdrant(
                    {
                        "patient_id": "p1",
                        "doc_type": "report",
                        "db_record_id": "row-1",
                        "clinical_metadata": {"summary": "Aspirin prescribed.", "doctor": "Dr. A"},
                    },
                    client=client,
                )
                return state, embed.await_args

        state, await_args = _run_async(_save())
        self.assertEqual(await_args.args[1], "RETRIEVAL_DOCUMENT")
        self.assertEqual(client.upsert_collection, batch.collection_name)
        self.assertEqual(client.points[0].vector, [0.6, 0.8])
        self.assertEqual(client.collection[0], batch.collection_name)
        self.assertTrue(state["qdrant_point_id"])


class GeminiBackfillTests(_EnvCase):
    def test_existing_ollama_text_is_embedded_into_the_gemini_collection(self) -> None:
        from types import SimpleNamespace

        class _Client:
            def __init__(self) -> None:
                self.target_ids: set[str] = set()
                self.upserts: list = []

            async def get_collections(self):
                return SimpleNamespace(collections=[
                    SimpleNamespace(name="clinical_documents"),
                    SimpleNamespace(name="target"),
                ])

            async def scroll(self, collection_name, scroll_filter, limit, offset, with_payload, with_vectors):
                if collection_name == "clinical_documents":
                    return [SimpleNamespace(payload={
                        "patient_id": "p1",
                        "postgres_id": "doc-ollama",
                        "doc_type": "report",
                        "date": "2026-01-01",
                        "doctor": "Dr A",
                        "page_content": "Ollama summary",
                    })], None
                if collection_name == "target":
                    return [
                        SimpleNamespace(payload={"postgres_id": postgres_id})
                        for postgres_id in self.target_ids
                    ], None
                return [], None

            async def upsert(self, collection_name, wait, points):
                self.upserts.append((collection_name, points))
                for point in points:
                    self.target_ids.add(point.payload["postgres_id"])

        client = _Client()
        seen_models: list = []

        async def _embed(texts, task_type, models=None):
            seen_models.append((task_type, models, list(texts)))
            return EmbeddingBatch(
                vectors=[[0.6, 0.8] for _ in texts],
                model="gemini-embedding-001",
                dimension=2,
                collection_name="target",
                task_type=task_type,
            )

        async def _rows(patient_id):
            return [{
                "id": "doc-sql",
                "docType": "prescription",
                "date": "2026-02-02",
                "doctor": "Dr B",
                "highlights": "fever",
                "treatment": "",
                "preDiagnosis": "",
                "findings": {},
                "diseases": [],
            }]

        async def _run():
            from app.services.chat.gemini_retriever import index_missing_patient_vectors

            with patch(
                "app.services.chat.gemini_retriever.embed_texts",
                new=_embed,
            ), patch(
                "app.services.chat.gemini_retriever._postgres_rows",
                new=_rows,
            ):
                await index_missing_patient_vectors(
                    "p1",
                    "gemini-embedding-001",
                    2,
                    "target",
                    client=client,
                )
                await index_missing_patient_vectors(
                    "p1",
                    "gemini-embedding-001",
                    2,
                    "target",
                    client=client,
                )

        _run_async(_run())
        self.assertEqual(len(client.upserts), 1)
        collection_name, points = client.upserts[0]
        self.assertEqual(collection_name, "target")
        self.assertEqual(
            {point.payload["postgres_id"]: point.payload["page_content"] for point in points},
            {"doc-ollama": "Ollama summary", "doc-sql": "Type: prescription\nDate: 2026-02-02\nClinician: Dr B\nHighlights: fever"},
        )
        self.assertTrue(all(point.vector == [0.6, 0.8] for point in points))
        self.assertEqual(seen_models, [(
            "RETRIEVAL_DOCUMENT",
            ["gemini-embedding-001"],
            ["Ollama summary", "Type: prescription\nDate: 2026-02-02\nClinician: Dr B\nHighlights: fever"],
        )])


def _run_async(coro):
    import asyncio

    return asyncio.run(coro)


if __name__ == "__main__":
    unittest.main()
