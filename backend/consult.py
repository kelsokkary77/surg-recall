"""Consult orchestration: prompt formatting, OpenAI-compatible LLM client, retrieval floor, and verification."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional, Protocol, Sequence, TypeVar

from pydantic import BaseModel, ValidationError

from backend.config import Settings
from backend.ingest import EmbeddingClient
from backend.models import (
    ConsultLLMOutput,
    ConsultResponse,
    SearchHit,
    VerificationSummary,
)
from backend.rag import VectorIndexCache, consult_retrieve
from backend.verify import save_consult_history, verify_consult_output


CONSULT_SYSTEM_PROMPT = """You are a disciplined consultant general surgeon advising on a de-identified acute or perioperative surgical case.

CRITICAL GROUNDING RULES:
1. Use ONLY the provided guideline <chunk> passages for clinical thresholds, drug doses, grading/staging systems, diagnostic criteria, and management recommendations.
2. Every item in ranked_differential, discriminating_workup, management_algorithm, and surgical_pearls_and_pitfalls MUST list evidence_chunk_ids referencing the exact id attributes from the provided <chunk id="..."> tags that support that item.
3. If you include clinical reasoning or standard teaching that the provided chunks do NOT support, leave evidence_chunk_ids as an empty array []. Those items will be marked "Not in your guidelines". Do NOT invent or guess chunk IDs.
4. Citations MUST be objects {"chunk_id": "...", "exact_excerpt": "..."} where exact_excerpt is copied VERBATIM from the body text of that chunk (NOT from the header line), between 8 and 60 words long. Include at least one citation for each chunk_id referenced in evidence_chunk_ids.
5. Never invent page numbers, guideline titles, or chunk IDs; downstream verification populates provenance directly from the database by chunk_id.
6. Distinguish core guideline coverage from secondary mimics: set insufficient_evidence to true ONLY when the retrieved chunks fail to cover the primary suspected surgical presentation or its core diagnosis/management (or come mostly from unrelated organs). When retrieved chunks DO support the primary surgical diagnosis and management, set insufficient_evidence to false and list secondary non-surgical/cross-specialty differentials or safety checks (e.g., urologic/gynecologic alternatives) with evidence_chunk_ids: [] so they display as "Not in your guidelines".
7. Prioritize discriminating_workup clinically using exact urgency definitions:
   - "STAT": Immediate bedside/minutes-critical interventions for life-, limb-, or organ-threatening emergencies (e.g., bedside FAST/POCUS in instability, ABG/serum lactate in shock/ischemia, point-of-care urine/serum beta-hCG before CT/OR in childbearing age, emergent scrotal Doppler/surgical exploration when testicular torsion is suspected, type & crossmatch in active hemorrhage). NEVER mark routine/acute labs like CBC, CRP, BMP, LFTs, or urinalysis as "STAT" in a stable patient.
   - "Urgent": Same-ED-visit acute workup within ~1-4 hours (CBC, CRP, BMP, LFTs, lipase, urinalysis, diagnostic ultrasound or contrast CT abdomen/pelvis).
   - "Routine": Non-urgent baseline, delayed, or follow-up testing (culture finalization, histopathology, interval staging). Do NOT list clinical risk scores (e.g., Alvarado/AIR) as ordered Urgent tests in discriminating_workup; integrate scores in ranked_differential or surgical_pearls_and_pitfalls.

OUTPUT FORMAT:
Return strictly valid JSON (no markdown fences or commentary) matching this exact JSON schema:
{
  "ranked_differential": [
    {
      "condition": "string",
      "probability_tier": "High" | "Moderate" | "Must-Rule-Out",
      "discriminating_features": "string",
      "evidence_chunk_ids": ["chunk_id"]
    }
  ],
  "discriminating_workup": [
    {
      "test": "string",
      "target_finding": "string",
      "priority": "STAT" | "Urgent" | "Routine",
      "evidence_chunk_ids": ["chunk_id"]
    }
  ],
  "management_algorithm": {
    "unstable_patient": "string",
    "stable_patient": "string",
    "operative_trigger": "string",
    "evidence_chunk_ids": ["chunk_id"]
  },
  "surgical_pearls_and_pitfalls": [
    {
      "text": "string",
      "evidence_chunk_ids": ["chunk_id"]
    }
  ],
  "citations": [
    {
      "chunk_id": "string",
      "exact_excerpt": "verbatim 8-60 word excerpt copied from inside that chunk"
    }
  ],
  "insufficient_evidence": false,
  "evidence_gap_note": null
}"""


_ModelT = TypeVar("_ModelT", bound=BaseModel)


class ConsultLLMClient(Protocol):
    """Protocol for structured consult LLM completion providers."""

    def generate_consult(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
    ) -> ConsultLLMOutput:
        ...


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*\n?", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


class OpenAIConsultLLMClient:
    """OpenAI-compatible JSON-mode client for DeepSeek, OpenAI, Gemini, etc."""

    def __init__(self, api_key: str | Sequence[str], base_url: str | None = None) -> None:
        raw_items = [api_key] if isinstance(api_key, str) else list(api_key)
        keys: list[str] = []
        for item in raw_items:
            for part in str(item).replace("\n", ",").split(","):
                k = part.strip()
                if k and k not in keys:
                    keys.append(k)
        if not keys:
            raise ValueError(
                "No LLM API key configured. Set LLM_API_KEY in .env before running consults."
            )
        from openai import OpenAI

        kwargs: dict[str, Any] = {"timeout": 30.0, "max_retries": 1}
        if base_url:
            kwargs["base_url"] = base_url
        self._clients = [OpenAI(api_key=k, **kwargs) for k in keys]
        self._client = self._clients[0]

    def _call_completion(
        self,
        messages: list[dict[str, str]],
        model: str,
        use_json_object_mode: bool = True,
        temperature: float = 0.1,
    ) -> str:
        from openai import APITimeoutError, AuthenticationError, InternalServerError, PermissionDeniedError, RateLimitError

        clients = getattr(self, "_clients", None) or [self._client]
        candidate_models = [model]
        if "gemini" in model.lower():
            for fb_model in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"):
                if fb_model not in candidate_models:
                    candidate_models.append(fb_model)

        last_exc: Exception | None = None
        for active_model in candidate_models:
            kwargs: dict[str, Any] = {
                "model": active_model,
                "messages": messages,
                "temperature": temperature,
            }
            if use_json_object_mode:
                kwargs["response_format"] = {"type": "json_object"}
            for client in clients:
                try:
                    response = client.chat.completions.create(**kwargs)
                    content = response.choices[0].message.content or ""
                    return _strip_json_fences(content)
                except (
                    RateLimitError,
                    InternalServerError,
                    APITimeoutError,
                    AuthenticationError,
                    PermissionDeniedError,
                ) as exc:
                    last_exc = exc
                    continue
        assert last_exc is not None
        raise last_exc

    def generate_structured_json(
        self,
        response_model: type[_ModelT],
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float = 0.1,
    ) -> _ModelT:
        """Call chat completion in JSON mode with retry and Pydantic v2 validation."""
        from openai import BadRequestError, RateLimitError

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        use_json_mode = True
        last_error: Exception | None = None

        for attempt in range(3):
            try:
                raw_json = self._call_completion(
                    messages,
                    model=model,
                    use_json_object_mode=use_json_mode,
                    temperature=temperature,
                )
                return response_model.model_validate_json(raw_json)
            except BadRequestError as exc:
                if use_json_mode and "response_format" in str(exc).lower():
                    use_json_mode = False
                    last_error = exc
                    continue
                raise
            except RateLimitError as exc:
                last_error = exc
                if attempt >= 2:
                    raise
                time.sleep(2.0 * (attempt + 1))
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                if attempt >= 2:
                    raise
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous JSON output failed schema validation ({exc}). "
                            "Return ONLY valid JSON matching the exact requested keys and enum values."
                        ),
                    }
                )

        assert last_error is not None
        raise last_error

    def generate_consult(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
    ) -> ConsultLLMOutput:
        return self.generate_structured_json(
            response_model=ConsultLLMOutput,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            temperature=0.1,
        )


def call_structured_json(
    llm_client: Any,
    response_model: type[_ModelT],
    system_prompt: str,
    user_prompt: str,
    model: str,
    temperature: float = 0.2,
) -> _ModelT:
    """Invoke generate_structured_json on configured LLM client cleanly."""
    if hasattr(llm_client, "generate_structured_json"):
        return llm_client.generate_structured_json(
            response_model=response_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            temperature=temperature,
        )
    raise ValueError("Configured LLM client does not support structured JSON generation.")


def format_chunks_context(chunks: Sequence[SearchHit]) -> str:
    """Wrap each retrieved chunk as <chunk id="..."> with provenance header and body text."""
    blocks: list[str] = []
    for chunk in chunks:
        section_text = chunk.section_header.strip() if chunk.section_header else "None"
        if chunk.kind == "manual_note":
            if "(your note)" not in section_text.lower():
                section_text = f"{section_text} (your note)" if section_text != "None" else "(your note)"
        header_line = (
            f"Guideline: {chunk.guideline_title} | Page: {chunk.page_number} | Section: {section_text}"
        )
        blocks.append(f'<chunk id="{chunk.chunk_id}">\n{header_line}\n{chunk.content}\n</chunk>')
    return "\n\n".join(blocks)


def build_consult_user_prompt(vignette: str, chunks: Sequence[SearchHit]) -> str:
    """Build the user message containing the de-identified vignette and formatted <chunk> blocks."""
    context_xml = format_chunks_context(chunks)
    return (
        f"CLINICAL VIGNETTE (de-identified):\n{vignette.strip()}\n\n"
        f"RETRIEVED GUIDELINE CHUNKS ({len(chunks)}):\n{context_xml}\n\n"
        "Respond strictly with JSON following the schema."
    )


def run_consult(
    conn: sqlite3.Connection,
    *,
    index_cache: VectorIndexCache,
    vignette: str,
    settings: Settings,
    embedding_client: Optional[EmbeddingClient],
    llm_client: Optional[ConsultLLMClient],
    specialty_filter: Optional[str] = None,
    save_history: bool = True,
) -> ConsultResponse:
    """Execute Phase 2 consult: hybrid retrieval, cosine floor guard, LLM call, and verification."""
    clean_vignette = vignette.strip()
    if not clean_vignette:
        raise ValueError("Vignette is required.")

    clean_specialty = specialty_filter.strip() if specialty_filter else None
    if clean_specialty and clean_specialty.lower() == "all":
        clean_specialty = None

    retrieval = consult_retrieve(
        conn=conn,
        index_cache=index_cache,
        query=clean_vignette,
        settings=settings,
        embedding_client=embedding_client,
        specialty=clean_specialty,
    )
    retrieved_chunks = retrieval.retrieved_chunks
    retrieved_ids = [chunk.chunk_id for chunk in retrieved_chunks]
    consult_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    below_cosine_floor = (
        retrieval.retrieval_warning is None
        and settings.min_cosine > 0.0
        and (retrieval.best_cosine is None or retrieval.best_cosine < settings.min_cosine)
    )
    no_chunks = len(retrieved_chunks) == 0

    if no_chunks or below_cosine_floor:
        if no_chunks:
            if clean_specialty:
                gap_note = (
                    f"No matching guideline chunks were found for specialty \"{clean_specialty}\". "
                    "Try switching specialty filter to All or upload a relevant guideline."
                )
            else:
                gap_note = (
                    "No matching guideline chunks were found in your library. "
                    "Upload relevant surgical guidelines in the Library tab first."
                )
        elif retrieval.re_index_needed_guidelines and retrieval.best_cosine == 0.0:
            gap_note = (
                "Semantic vector search could not match guidelines because stored embeddings use a different "
                f"model (MIN_COSINE {settings.min_cosine:.2f} floor not met). Re-upload affected guidelines or inspect Library."
            )
        else:
            best_display = f"{retrieval.best_cosine:.3f}" if retrieval.best_cosine is not None else "N/A"
            gap_note = (
                f"Insufficient guideline match: best semantic similarity ({best_display}) is below "
                f"MIN_COSINE ({settings.min_cosine:.2f}). LLM synthesis was skipped to prevent ungrounded advice."
            )

        response = ConsultResponse(
            consult_id=consult_id,
            vignette=clean_vignette,
            specialty_filter=clean_specialty,
            ranked_differential=[],
            discriminating_workup=[],
            management_algorithm=None,
            surgical_pearls_and_pitfalls=[],
            citations=[],
            insufficient_evidence=True,
            evidence_gap_note=gap_note,
            verification=VerificationSummary(
                citations_returned=0,
                citations_verified=0,
                items_ungrounded=0,
            ),
            retrieved_chunks=retrieved_chunks,
            re_index_needed_guidelines=retrieval.re_index_needed_guidelines,
            retrieval_warning=retrieval.retrieval_warning,
            best_cosine=retrieval.best_cosine,
            min_cosine=settings.min_cosine,
            llm_skipped=True,
            active_embedding_model=settings.embedding_model,
            active_llm_model=settings.llm_model,
            created_at=created_at,
        )
        if save_history:
            save_consult_history(conn, response=response, retrieved_chunk_ids=retrieved_ids)
        return response

    if llm_client is None:
        raise ValueError(
            "No LLM API key configured. Set LLM_API_KEY in .env before running consults."
        )

    user_prompt = build_consult_user_prompt(clean_vignette, retrieved_chunks)
    raw_output = llm_client.generate_consult(
        system_prompt=CONSULT_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        model=settings.llm_model,
    )
    verified = verify_consult_output(
        conn=conn,
        raw_output=raw_output,
        retrieved_chunk_ids=retrieved_ids,
    )

    response = ConsultResponse(
        consult_id=consult_id,
        vignette=clean_vignette,
        specialty_filter=clean_specialty,
        ranked_differential=verified.ranked_differential,
        discriminating_workup=verified.discriminating_workup,
        management_algorithm=verified.management_algorithm,
        surgical_pearls_and_pitfalls=verified.surgical_pearls_and_pitfalls,
        citations=verified.citations,
        insufficient_evidence=verified.insufficient_evidence,
        evidence_gap_note=verified.evidence_gap_note,
        verification=verified.verification,
        retrieved_chunks=retrieved_chunks,
        re_index_needed_guidelines=retrieval.re_index_needed_guidelines,
        retrieval_warning=retrieval.retrieval_warning,
        best_cosine=retrieval.best_cosine,
        min_cosine=settings.min_cosine,
        llm_skipped=False,
        active_embedding_model=settings.embedding_model,
        active_llm_model=settings.llm_model,
        created_at=created_at,
    )
    if save_history:
        save_consult_history(conn, response=response, retrieved_chunk_ids=retrieved_ids)
    return response
