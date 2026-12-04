"""FastAPI application serving SurgRecall API endpoints and built PWA frontend."""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pymupdf
from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from backend.cases import (
    create_surgical_case,
    delete_surgical_case,
    get_or_generate_case_checklist,
    list_surgical_cases,
)
from backend.config import Settings, get_settings
from backend.consult import ConsultLLMClient, OpenAIConsultLLMClient, run_consult
from backend.db import db_session, init_db, verify_fts5
from backend.ingest import EmbeddingClient, OpenAIEmbeddingClient, add_manual_note_with_status, ingest_guideline
from backend.models import (
    AnswerCheckRequest,
    AnswerCheckResponse,
    CardMCQRequest,
    CardMCQResponse,
    CardReviewRequest,
    CardReviewResponse,
    CardUpdateRequest,
    CaseChecklistResponse,
    CasePhase,
    ChunkOut,
    ConsultRequest,
    ConsultResponse,
    EmbedPendingResponse,
    GenerateScenarioRequest,
    GenerateScenarioResponse,
    GuidelineListResponse,
    GuidelineMetadataUpdate,
    GuidelineReport,
    GuidelineSummary,
    HealthResponse,
    IllnessScriptListResponse,
    ManualNoteRequest,
    ManualNoteResponse,
    NotionScriptsImportRequest,
    NotionScriptsImportResponse,
    PageInspectResponse,
    PageReport,
    RecallCardOut,
    SearchResponse,
    SeedScriptsResponse,
    SurgicalCaseCreateRequest,
    SurgicalCaseListResponse,
    SurgicalCaseOut,
    TrainQueueResponse,
    TrainSummaryResponse,
)
from backend.notion_scripts import (
    embed_pending_chunks,
    import_notion_illness_scripts,
    list_illness_scripts,
)
from backend.rag import VectorIndexCache, hybrid_search
from backend.scenario_gen import (
    create_card_from_consult,
    evaluate_free_text_answer,
    generate_card_mcq,
    generate_scenario_cards,
    get_train_summary,
    list_train_queue,
    mutate_card_scenario,
    seed_cards_from_illness_scripts,
    submit_card_review,
    update_recall_card,
)


def get_app_settings(request: Request) -> Settings:
    """Return active Settings from app.state or refresh from environment."""
    settings: Optional[Settings] = getattr(request.app.state, "settings", None)
    return settings if settings is not None else get_settings()


def get_vector_cache(request: Request) -> VectorIndexCache:
    """Return shared VectorIndexCache stored on app.state."""
    return request.app.state.vector_cache


def _get_or_create_embedding_client(
    request: Request,
    settings: Settings,
) -> Optional[EmbeddingClient]:
    """Return a shared embedding client for the active settings, reusing per-key cooldown state."""
    keys = settings.effective_embedding_api_keys
    if not keys:
        return None
    base_url = settings.effective_embedding_base_url or None
    cache_key = (base_url, keys)
    cached_key = getattr(request.app.state, "embedding_client_cache_key", None)
    cached_client = getattr(request.app.state, "embedding_client", None)
    if cached_client is not None and cached_key == cache_key:
        return cached_client
    client = OpenAIEmbeddingClient(
        api_key=keys,
        base_url=base_url,
    )
    request.app.state.embedding_client_cache_key = cache_key
    request.app.state.embedding_client = client
    return client


def get_embedding_client(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> EmbeddingClient:
    """Default dependency producing an OpenAI-compatible embedding client."""
    client = _get_or_create_embedding_client(request, settings)
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "No embedding API key configured. Set EMBEDDING_API_KEY (or LLM_API_KEY) "
                "in .env before uploading guidelines or running vector search."
            ),
        )
    return client


def get_optional_embedding_client(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> Optional[EmbeddingClient]:
    """Return an embedding client if EMBEDDING_API_KEY or LLM_API_KEY is configured, else None."""
    return _get_or_create_embedding_client(request, settings)


def get_optional_llm_client(settings: Settings = Depends(get_app_settings)) -> Optional[ConsultLLMClient]:
    """Return an OpenAI-compatible consult LLM client if LLM_API_KEY is configured, else None."""
    if not settings.llm_api_key:
        return None
    return OpenAIConsultLLMClient(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url or None,
    )


def require_app_token(
    x_app_token: Optional[str] = Header(default=None, alias="X-App-Token"),
    settings: Settings = Depends(get_app_settings),
) -> None:
    """Enforce X-App-Token on every /api route using constant-time comparison."""
    expected = settings.app_token
    if not expected or not x_app_token or not hmac.compare_digest(x_app_token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-App-Token header.",
        )


def _row_to_guideline_summary(
    row: sqlite3.Row,
    active_embedding_model: str,
    pending_embedding_count: int = 0,
) -> GuidelineSummary:
    report = GuidelineReport.model_validate(json.loads(row["report_json"]))
    stored_model = str(row["embedding_model"])
    return GuidelineSummary(
        id=row["id"],
        title=row["title"],
        specialty=row["specialty"],
        year=int(row["year"]),
        filename=row["filename"],
        page_count=int(row["page_count"]),
        chunk_count=int(row["chunk_count"]),
        embedding_model=stored_model,
        re_index_needed=(stored_model != active_embedding_model),
        pending_embedding_count=pending_embedding_count,
        flagged_page_count=report.flagged_page_count,
        report=report,
        created_at=row["created_at"],
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = getattr(app.state, "settings", None) or get_settings()
    app.state.settings = settings
    app.state.vector_cache = VectorIndexCache()
    init_db(settings.db_path)
    yield


def create_app(settings_override: Optional[Settings] = None) -> FastAPI:
    """Construct the SurgRecall FastAPI application."""
    app = FastAPI(title="SurgRecall", version="0.1.0", lifespan=lifespan)
    if settings_override is not None:
        app.state.settings = settings_override

    api = APIRouter(prefix="/api", dependencies=[Depends(require_app_token)])

    @api.get("/health", response_model=HealthResponse)
    def health(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
        with db_session(settings.db_path) as conn:
            fts_ok = verify_fts5(conn)
            guideline_count = int(conn.execute("SELECT COUNT(*) FROM guidelines").fetchone()[0])
            chunk_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            reindex_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM guidelines WHERE embedding_model != ?",
                    (settings.embedding_model,),
                ).fetchone()[0]
            )
            pending_embedding_count = int(
                conn.execute(
                    """
                    SELECT COUNT(*)
                    FROM chunks c
                    JOIN guidelines g ON g.id = c.guideline_id
                    WHERE c.embedding IS NULL AND g.embedding_model = ?
                    """,
                    (settings.embedding_model,),
                ).fetchone()[0]
            )
        return HealthResponse(
            status="ok",
            fts5=fts_ok,
            sqlite_version=sqlite3.sqlite_version,
            embedding_model=settings.embedding_model,
            guideline_count=guideline_count,
            chunk_count=chunk_count,
            re_index_needed_count=reindex_count,
            pending_embedding_count=pending_embedding_count,
        )

    @api.get("/guidelines", response_model=GuidelineListResponse)
    def list_guidelines(settings: Settings = Depends(get_app_settings)) -> GuidelineListResponse:
        with db_session(settings.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM guidelines ORDER BY created_at DESC"
            ).fetchall()
            pending_rows = conn.execute(
                """
                SELECT guideline_id, COUNT(*) AS cnt
                FROM chunks
                WHERE embedding IS NULL
                GROUP BY guideline_id
                """
            ).fetchall()
        pending_map = {str(r["guideline_id"]): int(r["cnt"]) for r in pending_rows}
        items = [
            _row_to_guideline_summary(
                r,
                settings.embedding_model,
                pending_embedding_count=pending_map.get(str(r["id"]), 0),
            )
            for r in rows
        ]
        return GuidelineListResponse(embedding_model=settings.embedding_model, guidelines=items)

    @api.post("/guidelines/upload", response_model=GuidelineSummary, status_code=status.HTTP_201_CREATED)
    async def upload_guideline(
        file: UploadFile = File(...),
        title: str = Form(...),
        specialty: str = Form(...),
        year: int = Form(...),
        settings: Settings = Depends(get_app_settings),
        vector_cache: VectorIndexCache = Depends(get_vector_cache),
        embedding_client: EmbeddingClient = Depends(get_embedding_client),
    ) -> GuidelineSummary:
        if not title.strip():
            raise HTTPException(status_code=400, detail="Title is required.")
        if not specialty.strip():
            raise HTTPException(status_code=400, detail="Specialty is required.")
        if year < 1950 or year > 2100:
            raise HTTPException(status_code=400, detail="Year must be between 1950 and 2100.")

        filename = file.filename or "guideline.pdf"
        if not filename.lower().endswith(".pdf") and file.content_type not in (
            "application/pdf",
            "application/octet-stream",
            None,
        ):
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")

        pdf_bytes = await file.read()
        if not pdf_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        def _ingest_in_worker() -> GuidelineSummary:
            upload_sha = hashlib.sha256(pdf_bytes).hexdigest()
            with db_session(settings.db_path) as conn:
                for existing_row in conn.execute("SELECT id, title FROM guidelines").fetchall():
                    existing_pdf = settings.pdfs_dir / f"{existing_row['id']}.pdf"
                    if existing_pdf.exists() and hashlib.sha256(existing_pdf.read_bytes()).hexdigest() == upload_sha:
                        raise HTTPException(
                            status_code=status.HTTP_409_CONFLICT,
                            detail=f'This PDF is already uploaded as "{existing_row["title"]}".',
                        )

                guideline_id, _pages, _chunks, _report = ingest_guideline(
                    conn=conn,
                    settings=settings,
                    pdf_bytes=pdf_bytes,
                    filename=filename,
                    title=title,
                    specialty=specialty,
                    year=year,
                    embedding_client=embedding_client,
                )
                row = conn.execute("SELECT * FROM guidelines WHERE id = ?", (guideline_id,)).fetchone()
                pending_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE guideline_id = ? AND embedding IS NULL",
                        (guideline_id,),
                    ).fetchone()[0]
                )
            assert row is not None
            return _row_to_guideline_summary(
                row,
                settings.embedding_model,
                pending_embedding_count=pending_count,
            )

        try:
            summary = await run_in_threadpool(_ingest_in_worker)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except pymupdf.FileDataError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid PDF file: {exc}") from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Ingestion failed: {type(exc).__name__}: {exc}",
            ) from exc

        vector_cache.invalidate()
        return summary

    @api.post("/guidelines/embed-pending", response_model=EmbedPendingResponse)
    def embed_pending(
        settings: Settings = Depends(get_app_settings),
        vector_cache: VectorIndexCache = Depends(get_vector_cache),
        embedding_client: EmbeddingClient = Depends(get_embedding_client),
    ) -> EmbedPendingResponse:
        try:
            with db_session(settings.db_path) as conn:
                result = embed_pending_chunks(
                    conn=conn,
                    settings=settings,
                    embedding_client=embedding_client,
                )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Pending embedding backfill failed: {type(exc).__name__}: {exc}",
            ) from exc
        if result.embedded_now > 0:
            vector_cache.invalidate()
        return result

    @api.get("/illness-scripts", response_model=IllnessScriptListResponse)
    def get_illness_scripts(
        settings: Settings = Depends(get_app_settings),
    ) -> IllnessScriptListResponse:
        with db_session(settings.db_path) as conn:
            return list_illness_scripts(conn)

    @api.post(
        "/illness-scripts/import",
        response_model=NotionScriptsImportResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def import_illness_scripts(
        payload: NotionScriptsImportRequest,
        settings: Settings = Depends(get_app_settings),
        vector_cache: VectorIndexCache = Depends(get_vector_cache),
        embedding_client: Optional[EmbeddingClient] = Depends(get_optional_embedding_client),
    ) -> NotionScriptsImportResponse:
        try:
            with db_session(settings.db_path) as conn:
                result = import_notion_illness_scripts(
                    conn=conn,
                    settings=settings,
                    raw_scripts=payload.scripts,
                    embedding_client=embedding_client,
                    guideline_title=payload.guideline_title,
                    specialty=payload.specialty,
                    year=payload.year,
                    embed_chunks=payload.embed_chunks,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Notion Illness Scripts import failed: {type(exc).__name__}: {exc}",
            ) from exc

        vector_cache.invalidate()
        return result

    @api.patch("/guidelines/{guideline_id}", response_model=GuidelineSummary)
    def update_guideline_metadata(
        guideline_id: str,
        payload: GuidelineMetadataUpdate,
        settings: Settings = Depends(get_app_settings),
        vector_cache: VectorIndexCache = Depends(get_vector_cache),
    ) -> GuidelineSummary:
        updates: list[str] = []
        values: list[Any] = []
        if payload.title is not None:
            clean_title = payload.title.strip()
            if not clean_title:
                raise HTTPException(status_code=400, detail="Title cannot be empty.")
            updates.append("title = ?")
            values.append(clean_title)
        if payload.specialty is not None:
            clean_specialty = payload.specialty.strip()
            if not clean_specialty:
                raise HTTPException(status_code=400, detail="Specialty cannot be empty.")
            updates.append("specialty = ?")
            values.append(clean_specialty)
        if payload.year is not None:
            updates.append("year = ?")
            values.append(payload.year)

        with db_session(settings.db_path) as conn:
            existing = conn.execute("SELECT * FROM guidelines WHERE id = ?", (guideline_id,)).fetchone()
            if existing is None:
                raise HTTPException(status_code=404, detail="Guideline not found.")
            if updates:
                values.append(guideline_id)
                conn.execute(f"UPDATE guidelines SET {', '.join(updates)} WHERE id = ?", values)
            row = conn.execute("SELECT * FROM guidelines WHERE id = ?", (guideline_id,)).fetchone()
            pending_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE guideline_id = ? AND embedding IS NULL",
                    (guideline_id,),
                ).fetchone()[0]
            )

        vector_cache.invalidate()
        assert row is not None
        return _row_to_guideline_summary(
            row,
            settings.embedding_model,
            pending_embedding_count=pending_count,
        )

    @api.delete("/guidelines/{guideline_id}")
    def delete_guideline(
        guideline_id: str,
        settings: Settings = Depends(get_app_settings),
        vector_cache: VectorIndexCache = Depends(get_vector_cache),
    ) -> dict[str, Any]:
        with db_session(settings.db_path) as conn:
            existing = conn.execute(
                "SELECT id FROM guidelines WHERE id = ?",
                (guideline_id,),
            ).fetchone()
            if existing is None:
                raise HTTPException(status_code=404, detail="Guideline not found.")

            chunk_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM chunks WHERE guideline_id = ?",
                    (guideline_id,),
                ).fetchall()
            ]
            if chunk_ids:
                placeholders = ",".join("?" for _ in chunk_ids)
                conn.execute(f"DELETE FROM chunks_fts WHERE chunk_id IN ({placeholders})", chunk_ids)

            conn.execute(
                "UPDATE illness_scripts SET page_number = NULL WHERE guideline_id = ?",
                (guideline_id,),
            )
            conn.execute("DELETE FROM guidelines WHERE id = ?", (guideline_id,))

        pdf_path = settings.pdfs_dir / f"{guideline_id}.pdf"
        if pdf_path.exists():
            pdf_path.unlink()

        vector_cache.invalidate()
        return {"deleted": True, "id": guideline_id}

    @api.get("/guidelines/{guideline_id}/pages/{page_number}", response_model=PageInspectResponse)
    def inspect_page(
        guideline_id: str,
        page_number: int,
        settings: Settings = Depends(get_app_settings),
    ) -> PageInspectResponse:
        with db_session(settings.db_path) as conn:
            g_row = conn.execute("SELECT * FROM guidelines WHERE id = ?", (guideline_id,)).fetchone()
            if g_row is None:
                raise HTTPException(status_code=404, detail="Guideline not found.")

            page_count = int(g_row["page_count"])
            if page_number < 1 or page_number > page_count:
                raise HTTPException(
                    status_code=404,
                    detail=f"Page {page_number} out of range (1..{page_count}).",
                )

            p_row = conn.execute(
                "SELECT text_content FROM guideline_pages WHERE guideline_id = ? AND page_number = ?",
                (guideline_id, page_number),
            ).fetchone()
            chunk_rows = conn.execute(
                """
                SELECT id, guideline_id, page_number, section_header, kind, content
                FROM chunks
                WHERE guideline_id = ? AND page_number = ?
                ORDER BY rowid ASC
                """,
                (guideline_id, page_number),
            ).fetchall()

        report = GuidelineReport.model_validate(json.loads(g_row["report_json"]))
        page_report: Optional[PageReport] = next(
            (p for p in report.pages if p.page_number == page_number),
            None,
        )
        chunks = [
            ChunkOut(
                id=r["id"],
                guideline_id=r["guideline_id"],
                page_number=int(r["page_number"]),
                section_header=r["section_header"],
                kind=r["kind"],
                content=r["content"],
            )
            for r in chunk_rows
        ]
        return PageInspectResponse(
            guideline_id=guideline_id,
            guideline_title=g_row["title"],
            page_number=page_number,
            page_count=page_count,
            text=p_row["text_content"] if p_row else "",
            report=page_report,
            chunks=chunks,
        )

    @api.get("/guidelines/{guideline_id}/pages/{page_number}/image")
    def get_page_image(
        guideline_id: str,
        page_number: int,
        settings: Settings = Depends(get_app_settings),
    ) -> Response:
        with db_session(settings.db_path) as conn:
            g_row = conn.execute(
                "SELECT page_count FROM guidelines WHERE id = ?",
                (guideline_id,),
            ).fetchone()
            if g_row is None:
                raise HTTPException(status_code=404, detail="Guideline not found.")
            page_count = int(g_row["page_count"])
            if page_number < 1 or page_number > page_count:
                raise HTTPException(
                    status_code=404,
                    detail=f"Page {page_number} out of range (1..{page_count}).",
                )

        pdf_path = settings.pdfs_dir / f"{guideline_id}.pdf"
        if not pdf_path.exists():
            raise HTTPException(status_code=404, detail="Stored PDF file missing.")

        doc = pymupdf.open(str(pdf_path))
        try:
            page = doc.load_page(page_number - 1)
            pix = page.get_pixmap(dpi=110)
            png_bytes = pix.tobytes("png")
        finally:
            doc.close()

        return Response(content=png_bytes, media_type="image/png")

    @api.post("/guidelines/{guideline_id}/notes", response_model=ManualNoteResponse, status_code=status.HTTP_201_CREATED)
    def create_manual_note(
        guideline_id: str,
        payload: ManualNoteRequest,
        settings: Settings = Depends(get_app_settings),
        vector_cache: VectorIndexCache = Depends(get_vector_cache),
        embedding_client: Optional[EmbeddingClient] = Depends(get_optional_embedding_client),
    ) -> ManualNoteResponse:
        try:
            with db_session(settings.db_path) as conn:
                chunk, embedded, warning = add_manual_note_with_status(
                    conn=conn,
                    guideline_id=guideline_id,
                    page_number=payload.page,
                    text=payload.text,
                    embedding_model=settings.embedding_model,
                    embedding_client=embedding_client,
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to create manual note: {type(exc).__name__}: {exc}",
            ) from exc

        vector_cache.invalidate()
        return ManualNoteResponse(
            chunk=chunk,
            embedding_model=settings.embedding_model,
            embedded=embedded,
            warning=warning,
        )

    @api.get("/search", response_model=SearchResponse)
    def search(
        q: str = Query(default=""),
        specialty: Optional[str] = Query(default=None),
        top_k: Optional[int] = Query(default=None, ge=1, le=50),
        settings: Settings = Depends(get_app_settings),
        vector_cache: VectorIndexCache = Depends(get_vector_cache),
        embedding_client: Optional[EmbeddingClient] = Depends(get_optional_embedding_client),
    ) -> SearchResponse:
        with db_session(settings.db_path) as conn:
            cached = vector_cache.get_or_build(conn, settings.embedding_model)
            if q.strip() and cached.matrix.size > 0 and embedding_client is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="EMBEDDING_API_KEY (or LLM_API_KEY) is not configured; cannot embed search query for vector search.",
                )
            try:
                return hybrid_search(
                    conn=conn,
                    index_cache=vector_cache,
                    query=q,
                    settings=settings,
                    embedding_client=embedding_client,
                    specialty=specialty,
                    top_k=top_k,
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Search failed: {type(exc).__name__}: {exc}",
                ) from exc

    @api.post("/consult", response_model=ConsultResponse)
    def consult(
        payload: ConsultRequest,
        settings: Settings = Depends(get_app_settings),
        vector_cache: VectorIndexCache = Depends(get_vector_cache),
        embedding_client: Optional[EmbeddingClient] = Depends(get_optional_embedding_client),
        llm_client: Optional[ConsultLLMClient] = Depends(get_optional_llm_client),
    ) -> ConsultResponse:
        clean_vignette = payload.vignette.strip()
        if not clean_vignette:
            raise HTTPException(status_code=400, detail="Vignette is required.")

        with db_session(settings.db_path) as conn:
            cached = vector_cache.get_or_build(conn, settings.embedding_model)
            if cached.matrix.size > 0 and embedding_client is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="EMBEDDING_API_KEY (or LLM_API_KEY) is not configured; cannot embed vignette for vector search.",
                )
            try:
                return run_consult(
                    conn=conn,
                    index_cache=vector_cache,
                    vignette=clean_vignette,
                    settings=settings,
                    embedding_client=embedding_client,
                    llm_client=llm_client,
                    specialty_filter=payload.specialty_filter,
                )
            except ValueError as exc:
                msg = str(exc)
                if "API key" in msg:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=msg,
                    ) from exc
                raise HTTPException(status_code=400, detail=msg) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Consult failed: {type(exc).__name__}: {exc}",
                ) from exc

    @api.get("/train/summary", response_model=TrainSummaryResponse)
    def train_summary(
        settings: Settings = Depends(get_app_settings),
    ) -> TrainSummaryResponse:
        with db_session(settings.db_path) as conn:
            return get_train_summary(conn)

    @api.get("/train/queue", response_model=TrainQueueResponse)
    def train_queue(
        filter_mode: str = Query(default="due"),
        system: Optional[str] = Query(default=None),
        card_mode: Optional[str] = Query(default=None),
        source: Optional[str] = Query(default=None),
        randomize: Optional[bool] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        settings: Settings = Depends(get_app_settings),
    ) -> TrainQueueResponse:
        try:
            with db_session(settings.db_path) as conn:
                return list_train_queue(
                    conn=conn,
                    filter_mode=filter_mode,
                    system=system,
                    card_mode=card_mode,
                    source=source,
                    randomize=randomize,
                    limit=limit,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/train/seed-scripts", response_model=SeedScriptsResponse)
    def train_seed_scripts(
        settings: Settings = Depends(get_app_settings),
    ) -> SeedScriptsResponse:
        try:
            with db_session(settings.db_path) as conn:
                return seed_cards_from_illness_scripts(conn)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/train/generate", response_model=GenerateScenarioResponse, status_code=status.HTTP_201_CREATED)
    def train_generate(
        payload: GenerateScenarioRequest,
        settings: Settings = Depends(get_app_settings),
        llm_client: Optional[ConsultLLMClient] = Depends(get_optional_llm_client),
    ) -> GenerateScenarioResponse:
        try:
            with db_session(settings.db_path) as conn:
                return generate_scenario_cards(
                    conn=conn,
                    settings=settings,
                    llm_client=llm_client,
                    req=payload,
                )
        except ValueError as exc:
            msg = str(exc)
            if "API key" in msg:
                raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=msg) from exc
            if "not found" in msg.lower():
                raise HTTPException(status_code=404, detail=msg) from exc
            raise HTTPException(status_code=400, detail=msg) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Scenario generation failed: {type(exc).__name__}: {exc}",
            ) from exc

    @api.post("/train/from-consult/{consult_id}", response_model=RecallCardOut, status_code=status.HTTP_201_CREATED)
    def train_from_consult(
        consult_id: str,
        settings: Settings = Depends(get_app_settings),
    ) -> RecallCardOut:
        try:
            with db_session(settings.db_path) as conn:
                return create_card_from_consult(conn=conn, consult_id=consult_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/train/cards/{card_id}/mutate", response_model=RecallCardOut)
    def train_mutate_card(
        card_id: str,
        settings: Settings = Depends(get_app_settings),
        llm_client: Optional[ConsultLLMClient] = Depends(get_optional_llm_client),
    ) -> RecallCardOut:
        if llm_client is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="LLM_API_KEY is not configured; cannot mutate scenario.",
            )
        try:
            with db_session(settings.db_path) as conn:
                return mutate_card_scenario(
                    conn=conn,
                    settings=settings,
                    llm_client=llm_client,
                    card_id=card_id,
                )
        except ValueError as exc:
            msg = str(exc)
            if "not found" in msg.lower():
                raise HTTPException(status_code=404, detail=msg) from exc
            raise HTTPException(status_code=400, detail=msg) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Card mutation failed: {type(exc).__name__}: {exc}",
            ) from exc

    @api.post("/train/cards/{card_id}/check-answer", response_model=AnswerCheckResponse)
    def train_check_answer(
        card_id: str,
        payload: AnswerCheckRequest,
        settings: Settings = Depends(get_app_settings),
        llm_client: Optional[ConsultLLMClient] = Depends(get_optional_llm_client),
    ) -> AnswerCheckResponse:
        if llm_client is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="LLM_API_KEY is not configured; cannot check free-text answer.",
            )
        try:
            with db_session(settings.db_path) as conn:
                return evaluate_free_text_answer(
                    conn=conn,
                    settings=settings,
                    llm_client=llm_client,
                    card_id=card_id,
                    user_answer=payload.user_answer,
                    use_variant=payload.use_variant,
                )
        except ValueError as exc:
            msg = str(exc)
            if "not found" in msg.lower():
                raise HTTPException(status_code=404, detail=msg) from exc
            raise HTTPException(status_code=400, detail=msg) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Answer check failed: {type(exc).__name__}: {exc}",
            ) from exc

    @api.post("/train/cards/{card_id}/mcq", response_model=CardMCQResponse)
    def train_card_mcq(
        card_id: str,
        payload: CardMCQRequest,
        settings: Settings = Depends(get_app_settings),
        llm_client: Optional[ConsultLLMClient] = Depends(get_optional_llm_client),
    ) -> CardMCQResponse:
        try:
            with db_session(settings.db_path) as conn:
                return generate_card_mcq(
                    conn=conn,
                    settings=settings,
                    llm_client=llm_client,
                    card_id=card_id,
                    use_variant=payload.use_variant,
                    force_refresh=payload.force_refresh,
                )
        except ValueError as exc:
            msg = str(exc)
            if "not found" in msg.lower():
                raise HTTPException(status_code=404, detail=msg) from exc
            if "not configured" in msg.lower():
                raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=msg) from exc
            raise HTTPException(status_code=400, detail=msg) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"MCQ generation failed: {type(exc).__name__}: {exc}",
            ) from exc

    @api.post("/train/cards/{card_id}/review", response_model=CardReviewResponse)
    def train_review_card(
        card_id: str,
        payload: CardReviewRequest,
        settings: Settings = Depends(get_app_settings),
    ) -> CardReviewResponse:
        try:
            with db_session(settings.db_path) as conn:
                return submit_card_review(conn=conn, card_id=card_id, req=payload)
        except ValueError as exc:
            msg = str(exc)
            if "not found" in msg.lower():
                raise HTTPException(status_code=404, detail=msg) from exc
            raise HTTPException(status_code=400, detail=msg) from exc

    @api.patch("/train/cards/{card_id}", response_model=RecallCardOut)
    def train_update_card(
        card_id: str,
        payload: CardUpdateRequest,
        settings: Settings = Depends(get_app_settings),
    ) -> RecallCardOut:
        try:
            with db_session(settings.db_path) as conn:
                return update_recall_card(conn=conn, card_id=card_id, payload=payload)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.delete("/train/cards/{card_id}")
    def train_delete_card(
        card_id: str,
        settings: Settings = Depends(get_app_settings),
    ) -> dict[str, Any]:
        with db_session(settings.db_path) as conn:
            existing = conn.execute(
                "SELECT id FROM recall_cards WHERE id = ? AND deleted_at IS NULL",
                (card_id,),
            ).fetchone()
            if existing is None:
                raise HTTPException(status_code=404, detail="Recall card not found.")
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "UPDATE recall_cards SET deleted_at = ?, updated_at = ? WHERE id = ?",
                (now, now, card_id),
            )
        return {"deleted": True, "id": card_id}

    @api.get("/cases", response_model=SurgicalCaseListResponse)
    def cases_list(
        settings: Settings = Depends(get_app_settings),
    ) -> SurgicalCaseListResponse:
        with db_session(settings.db_path) as conn:
            return list_surgical_cases(conn, settings=settings)

    @api.post("/cases", response_model=SurgicalCaseOut, status_code=status.HTTP_201_CREATED)
    def cases_create(
        payload: SurgicalCaseCreateRequest,
        settings: Settings = Depends(get_app_settings),
    ) -> SurgicalCaseOut:
        try:
            with db_session(settings.db_path) as conn:
                return create_surgical_case(conn, payload)
        except ValueError as exc:
            msg = str(exc)
            if "already exists" in msg.lower():
                raise HTTPException(status_code=409, detail=msg) from exc
            raise HTTPException(status_code=400, detail=msg) from exc

    @api.delete("/cases/{case_id}")
    def cases_delete(
        case_id: str,
        settings: Settings = Depends(get_app_settings),
    ) -> dict[str, Any]:
        try:
            with db_session(settings.db_path) as conn:
                delete_surgical_case(conn, case_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"deleted": True, "id": case_id}

    @api.get("/cases/{case_id}/checklist", response_model=CaseChecklistResponse)
    def cases_checklist(
        case_id: str,
        phase: CasePhase = Query(...),
        refresh: bool = Query(default=False),
        settings: Settings = Depends(get_app_settings),
        vector_cache: VectorIndexCache = Depends(get_vector_cache),
        embedding_client: Optional[EmbeddingClient] = Depends(get_optional_embedding_client),
        llm_client: Optional[ConsultLLMClient] = Depends(get_optional_llm_client),
    ) -> CaseChecklistResponse:
        try:
            with db_session(settings.db_path) as conn:
                return get_or_generate_case_checklist(
                    conn=conn,
                    index_cache=vector_cache,
                    settings=settings,
                    embedding_client=embedding_client,
                    llm_client=llm_client,
                    case_id=case_id,
                    phase=phase,
                    refresh=refresh,
                )
        except ValueError as exc:
            msg = str(exc)
            if "not found" in msg.lower():
                raise HTTPException(status_code=404, detail=msg) from exc
            if "API key" in msg:
                raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=msg) from exc
            raise HTTPException(status_code=400, detail=msg) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Case checklist generation failed: {type(exc).__name__}: {exc}",
            ) from exc

    app.include_router(api)

    @app.get("/healthz", include_in_schema=False)
    def liveness() -> dict[str, str]:
        return {"status": "ok"}

    # Serve built React PWA at / with SPA fallback (never intercept /api/*)
    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str, settings: Settings = Depends(get_app_settings)):
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")

        dist_dir = settings.frontend_dist.resolve()
        if not dist_dir.exists():
            raise HTTPException(
                status_code=404,
                detail="Frontend build not found at frontend/dist. Run ./start.sh --rebuild or npm run build.",
            )

        if full_path:
            candidate = (dist_dir / full_path).resolve()
            if candidate.is_relative_to(dist_dir) and candidate.is_file():
                return FileResponse(candidate)

        index_file = dist_dir / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        raise HTTPException(status_code=404, detail="index.html not found in frontend/dist.")

    return app


app = create_app()
