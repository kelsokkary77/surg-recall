"""Pydantic v2 request and response schemas."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


ChunkKind = Literal["text", "table", "manual_note", "figure_summary"]


class PageReport(BaseModel):
    """Ingestion quality metrics and flags for a single PDF page."""

    page_number: int
    char_count: int
    image_count: int
    image_coverage: float = Field(ge=0.0, le=1.0)
    table_count: int
    flags: list[str] = Field(default_factory=list)


class GuidelineReport(BaseModel):
    """Document-level ingestion report stored as report_json."""

    pages: list[PageReport] = Field(default_factory=list)
    flagged_page_count: int = 0
    total_tables: int = 0
    total_images: int = 0


class GuidelineSummary(BaseModel):
    """Metadata and ingestion summary for a stored guideline."""

    id: str
    title: str
    specialty: str
    year: int
    filename: str
    page_count: int
    chunk_count: int
    embedding_model: str
    re_index_needed: bool = False
    flagged_page_count: int = 0
    report: GuidelineReport
    created_at: str


class GuidelineListResponse(BaseModel):
    """List of uploaded guidelines and active embedding model."""

    embedding_model: str
    guidelines: list[GuidelineSummary]


class ChunkOut(BaseModel):
    """Serialized chunk record without raw embedding bytes."""

    id: str
    guideline_id: str
    page_number: int
    section_header: str
    kind: ChunkKind
    content: str


class PageInspectResponse(BaseModel):
    """Extracted text, ingestion flags, and chunks for a single guideline page."""

    guideline_id: str
    guideline_title: str
    page_number: int
    page_count: int
    text: str
    report: Optional[PageReport] = None
    chunks: list[ChunkOut] = Field(default_factory=list)


class ManualNoteRequest(BaseModel):
    """Request body for adding a manual note chunk to a guideline page."""

    page: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=20000)


class ManualNoteResponse(BaseModel):
    """Response after creating and indexing a manual note chunk."""

    chunk: ChunkOut
    embedding_model: str


class SearchHit(BaseModel):
    """Single ranked hit from BM25, vector search, or RRF fusion."""

    chunk_id: str
    guideline_id: str
    guideline_title: str
    specialty: str
    year: int
    page_number: int
    section_header: str
    kind: ChunkKind
    content: str
    bm25_score: Optional[float] = None
    cosine_score: Optional[float] = None
    rrf_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None


class ReindexNotice(BaseModel):
    """Guideline excluded from vector search due to embedding model mismatch."""

    id: str
    title: str
    stored_embedding_model: str
    active_embedding_model: str


class SearchResponse(BaseModel):
    """Diagnostic search response showing BM25, vector, and fused RRF rankings."""

    query: str
    specialty: Optional[str] = None
    sanitized_fts_query: str
    active_embedding_model: str
    bm25_hits: list[SearchHit] = Field(default_factory=list)
    vector_hits: list[SearchHit] = Field(default_factory=list)
    fused_hits: list[SearchHit] = Field(default_factory=list)
    re_index_needed_guidelines: list[ReindexNotice] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Backend health and storage diagnostics."""

    status: str
    fts5: bool
    sqlite_version: str
    embedding_model: str
    guideline_count: int
    chunk_count: int
    re_index_needed_count: int


class GuidelineMetadataUpdate(BaseModel):
    """Editable metadata fields for an already-ingested guideline."""

    title: Optional[str] = Field(default=None, min_length=1, max_length=300)
    specialty: Optional[str] = Field(default=None, min_length=1, max_length=120)
    year: Optional[int] = Field(default=None, ge=1950, le=2100)
