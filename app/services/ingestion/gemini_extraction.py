# app/services/ingestion/gemini_extraction.py
"""Gemini structured extraction that validates the existing clinical schema."""
from __future__ import annotations

import json
import threading
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError

from app.core.exception import ClinicalExtractionError
from app.core.logger import logger
from app.schemas.ingestion import ClinicalExtractionSchema
from app.services.llm.client import aio_models, chat_config
from app.services.llm.fallback import run_with_model_fallback
from app.services.llm.parsing import response_text, strip_json_fences
from app.services.llm.provider import chat_models


class LLMClinicalDocumentSchema(BaseModel):
    """
    Same field contract as the Ollama extraction schema.

    Defined here so importing this module does not construct the Ollama engine.
    """

    date: Optional[str] = Field(
        None,
        description="The official date written on the document. Standardize strictly to YYYY-MM-DD if present.",
    )
    doctor: Optional[str] = Field(
        None,
        description="Full name, medical registry title, or identifier of the clinician (e.g., 'Dr. Jane Smith').",
    )
    highlights: Optional[str] = Field(
        "",
        description="Capture of chief complaints, physical findings, or clinical symptoms.",
    )
    treatment: Optional[str] = Field(
        "",
        description="Comprehensive list of prescribed drugs, dosages, frequencies, routes, or therapy plans.",
    )
    pre_diagnosis: Optional[str] = Field(
        "",
        description="Planned clinical diagnostics, ordered laboratory panels, imaging studies, or screening exams.",
    )
    findings: Optional[Dict[str, str]] = Field(
        default_factory=dict,
        description="Raw lab results mapping biomarker names to exact raw numerical metrics and units (e.g., {'Serum Chloride': '104 mmol/L'}).",
    )
    diseases: Optional[List[str]] = Field(
        default_factory=list,
        description="List of detected or confirmed conditions, metabolic abnormalities, or active diseases.",
    )
    summary: str = Field(
        ...,
        description="A highly concise, dense 2-3 sentence clinical summary containing solely active treatments, biomarker findings, and ordered diagnostics. Optimized for search.",
    )


class FindingItem(BaseModel):
    """One lab result. Gemini rejects a free-form object schema for findings."""

    name: str = Field(description="Biomarker or vital name, for example HbA1c.")
    value: str = Field(description="Exact raw measurement and unit, for example 6.4%.")


class GeminiExtractionResponse(BaseModel):
    """Structured clinical extraction. Findings are name/value pairs."""

    date: Optional[str] = Field(
        None,
        description="The official date written on the document. Standardize strictly to YYYY-MM-DD if present.",
    )
    doctor: Optional[str] = Field(
        None,
        description="Full name, medical registry title, or identifier of the clinician (e.g., 'Dr. Jane Smith').",
    )
    highlights: Optional[str] = Field(
        "",
        description="Capture of chief complaints, physical findings, or clinical symptoms.",
    )
    treatment: Optional[str] = Field(
        "",
        description="Comprehensive list of prescribed drugs, dosages, frequencies, routes, or therapy plans.",
    )
    pre_diagnosis: Optional[str] = Field(
        "",
        description="Planned clinical diagnostics, ordered laboratory panels, imaging studies, or screening exams.",
    )
    findings: List[FindingItem] = Field(
        default_factory=list,
        description="Lab results as a list of name/value items. Use an empty list when none are present.",
    )
    diseases: List[str] = Field(
        default_factory=list,
        description="List of detected or confirmed conditions, metabolic abnormalities, or active diseases.",
    )
    summary: str = Field(
        ...,
        description="A highly concise, dense 2-3 sentence clinical summary containing solely active treatments, biomarker findings, and ordered diagnostics. Optimized for search.",
    )


_SYSTEM_PROMPT = (
    "You are an elite clinical NLP system designed to convert raw clinical texts into structured JSON metadata.\n"
    "Your task is to extract all present medical entities and synthesize them into the specified schema parameters.\n\n"
    "CRITICAL EXTRACTION RULEBOOK:\n"
    "1. Extract ONLY information directly supported by the raw text or clinical context. Never assume or extrapolate.\n"
    "2. If a field has no evidence or is absent in the clinical text, output the exact default fallback value specified below. Do not omit the field keys.\n\n"
    "FIELD-SPECIFIC RULES & FALLBACKS:\n"
    "- 'date': Standardize strictly to 'YYYY-MM-DD' (e.g., '2026-03-29'). Fallback: null\n"
    "- 'doctor': Name of the prescribing or validating clinician. Fallback: null\n"
    "- 'highlights': Dense text capturing chief complaints, symptoms, or physical observations. Fallback: \"\"\n"
    "- 'treatment': Prescribed drugs, exact dosages, frequencies, or therapy guidelines. Fallback: \"\"\n"
    "- 'pre_diagnosis': Planned/ordered diagnostics, labs, or imaging (e.g., 'CBC', 'Chest X-Ray'). Fallback: \"\"\n"
    "- 'findings': A list of objects with 'name' and 'value' "
    "(e.g., [{\"name\": \"Serum Creatine\", \"value\": \"138 U/L\"}, {\"name\": \"HbA1c\", \"value\": \"6.4%\"}]). Fallback: []\n"
    "- 'diseases': A list of active chronic conditions, pathologic abnormalities, or diagnoses. Fallback: []\n"
    "- 'summary': Synthesize all extracted facts into a highly concise, objective 2-3 sentence summary optimized for vector search embeddings. Omit any introductory filler or conversational fluff.\n\n"
    "Remember: Even if the document is a 'prescription', actively look for laboratory 'findings' or 'diseases' and extract them if found."
)

_USER_TEMPLATE = (
    "--- RAW MEDICAL DOCUMENT TEXT ---\n"
    "<raw_text>\n"
    "{cleaned_text}\n"
    "</raw_text>\n\n"
    "--- SEGMENTED CLINICAL SENTENCES & LINKED ENTITIES ---\n"
    "<clinical_context>\n"
    "{clinical_context}\n"
    "</clinical_context>"
)


def findings_to_dict(value: Any) -> Dict[str, str]:
    """Accept the Gemini name/value list and the older object form."""
    if not value:
        return {}
    if isinstance(value, dict):
        return {str(key): "" if item is None else str(item) for key, item in value.items()}

    mapped: Dict[str, str] = {}
    for item in value:
        if isinstance(item, dict):
            name, raw_value = item.get("name"), item.get("value")
        else:
            name, raw_value = getattr(item, "name", None), getattr(item, "value", None)
        if name:
            mapped[str(name)] = "" if raw_value is None else str(raw_value)
    return mapped


def parse_extraction_payload(raw_output: str) -> LLMClinicalDocumentSchema:
    payload = json.loads(raw_output)
    if isinstance(payload, dict):
        payload["findings"] = findings_to_dict(payload.get("findings"))
    return LLMClinicalDocumentSchema.model_validate(payload)


def to_clinical_schema(raw: LLMClinicalDocumentSchema) -> ClinicalExtractionSchema:
    """Map the LLM object onto ClinicalExtractionSchema the same way the Ollama engine does."""
    return ClinicalExtractionSchema(
        date=raw.date or None,
        doctor=raw.doctor or None,
        highlights=raw.highlights or None,
        treatment=raw.treatment or None,
        pre_diagnosis=raw.pre_diagnosis or None,
        findings=raw.findings,
        diseases=raw.diseases,
        summary=raw.summary,
    )


class GeminiExtractionEngine:
    """Thread-safe Gemini extraction engine using the shared chat model chain."""

    _instance: Optional["GeminiExtractionEngine"] = None
    _init_lock = threading.Lock()

    def __new__(cls) -> "GeminiExtractionEngine":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        logger.info("[Extraction Engine] Initializing client runtime: Gemini async client")
        self._initialized = True

    async def _invoke(
        self,
        model: str,
        cleaned_text: str,
        clinical_context: str,
    ) -> LLMClinicalDocumentSchema:
        user = (
            _USER_TEMPLATE
            .replace("{cleaned_text}", cleaned_text)
            .replace("{clinical_context}", clinical_context)
        )
        response = await aio_models().generate_content(
            model=model,
            contents=user,
            config=chat_config(
                _SYSTEM_PROMPT,
                temperature=0.0,
                response_schema=GeminiExtractionResponse,
            ),
        )
        raw_output = strip_json_fences(response_text(response))
        return parse_extraction_payload(raw_output)

    async def extract(
        self,
        doc_type: str,
        cleaned_text: str,
        clinical_context: str,
    ) -> ClinicalExtractionSchema:
        try:
            logger.info(
                "[Extraction] Invoking Unified Medical Extraction Engine "
                f"via Gemini chain {chat_models()} for doc_type={doc_type}"
            )
            raw_extracted = await run_with_model_fallback(
                chat_models(),
                "extraction",
                lambda model: self._invoke(model, cleaned_text, clinical_context),
            )
            return to_clinical_schema(raw_extracted)
        except ClinicalExtractionError:
            raise
        except ValidationError as val_err:
            logger.error(f"[Extraction Error] Structural schema divergence detected: {val_err}")
            raise ClinicalExtractionError(
                f"LLM validation alignment failure: {str(val_err)}"
            ) from val_err
        except Exception as exc:
            logger.error(
                f"[Extraction Error] Pipeline abort on Gemini instance configuration: {exc}",
                exc_info=True,
            )
            raise ClinicalExtractionError(
                f"Structured execution pipeline failure: {str(exc)}"
            ) from exc


gemini_extraction_engine = GeminiExtractionEngine()


def build_clinical_context(state: Dict[str, Any]) -> str:
    """Pack NER sentences the same way the Ollama extraction stage does."""
    cleaned_text = state.get("cleaned_text", "")
    ner_data = state.get("ner", {})

    clinical_sentences = []
    clinical_entities = []

    if ner_data:
        if hasattr(ner_data, "clinical_sentences"):
            clinical_sentences = [
                {"index": s.index, "text": s.text} for s in ner_data.clinical_sentences
            ]
            raw_entities = getattr(ner_data, "clinical_entities", None)
            if raw_entities is None:
                raw_entities = getattr(ner_data, "entities", None)
            raw_entities = raw_entities or []
            clinical_entities = [
                {
                    "text": entity.text,
                    "label": entity.label,
                    "sentence_index": entity.sentence_index,
                    "concepts": [
                        {"canonical_name": concept.canonical_name}
                        for concept in getattr(entity, "concepts", [])
                    ],
                }
                for entity in raw_entities
            ]
        elif isinstance(ner_data, dict):
            clinical_sentences = ner_data.get("clinical_sentences", [])
            clinical_entities = ner_data.get("clinical_entities", [])

    context_builder = []
    if clinical_sentences:
        context_builder.append("### Segmented Sentences:")
        for sentence in clinical_sentences:
            idx = sentence.get("index", 0)
            text = sentence.get("text", "").strip()
            context_builder.append(f"Sentence {idx}: {text}")

            related_entities = [
                entity for entity in clinical_entities if entity.get("sentence_index") == idx
            ]
            if related_entities:
                ent_strings = []
                for related in related_entities:
                    concepts = related.get("concepts", [])
                    canonical_names = [
                        concept.get("canonical_name")
                        for concept in concepts
                        if concept.get("canonical_name")
                    ]
                    concept_lbl = f" (UMLS: {', '.join(canonical_names)})" if canonical_names else ""
                    ent_strings.append(f"'{related.get('text')}' [{related.get('label')}{concept_lbl}]")
                context_builder.append(f"  └─ Linked Identifiers: {', '.join(ent_strings)}")
    else:
        context_builder.append("### Raw Cleaned Text Lines:")
        context_builder.extend(
            [
                f"Line {idx}: {line.strip()}"
                for idx, line in enumerate(cleaned_text.split("\n"))
                if line.strip()
            ]
        )

    return "\n".join(context_builder)


async def extract_structured_clinical_data(state: Dict[str, Any]) -> Dict[str, Any]:
    """Step 5 extraction task routed through the Gemini chat model chain."""
    doc_type = state.get("doc_type", "report")
    cleaned_text = state.get("cleaned_text", "")
    extracted_model = await gemini_extraction_engine.extract(
        doc_type=doc_type,
        cleaned_text=cleaned_text,
        clinical_context=build_clinical_context(state),
    )
    state["clinical_metadata"] = extracted_model.model_dump()
    logger.info(
        "[Step 5/8 Completed] Unified data maps and embeddings-optimized summary committed to state."
    )
    return state
