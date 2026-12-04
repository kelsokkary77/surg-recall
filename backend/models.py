"""Pydantic v2 request and response schemas."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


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
    pending_embedding_count: int = 0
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
    embedded: bool = True
    warning: Optional[str] = None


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
    highlight_terms: list[str] = Field(default_factory=list)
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
    pending_embedding_count: int = 0


class GuidelineMetadataUpdate(BaseModel):
    """Editable metadata fields for an already-ingested guideline."""

    title: Optional[str] = Field(default=None, min_length=1, max_length=300)
    specialty: Optional[str] = Field(default=None, min_length=1, max_length=120)
    year: Optional[int] = Field(default=None, ge=1950, le=2100)


ProbabilityTier = Literal["High", "Moderate", "Must-Rule-Out"]
WorkupPriority = Literal["STAT", "Urgent", "Routine"]


class ConsultRequest(BaseModel):
    """Request body for Phase 2 consult endpoint."""

    vignette: str = Field(min_length=1, max_length=12000)
    specialty_filter: Optional[str] = Field(default=None, max_length=120)


class DifferentialItemInput(BaseModel):
    """Unverified differential diagnosis entry produced by the LLM."""

    model_config = ConfigDict(extra="ignore")

    condition: str
    probability_tier: ProbabilityTier
    discriminating_features: str
    evidence_chunk_ids: list[str] = Field(default_factory=list)


class WorkupItemInput(BaseModel):
    """Unverified diagnostic workup entry produced by the LLM."""

    model_config = ConfigDict(extra="ignore")

    test: str
    target_finding: str
    priority: WorkupPriority
    evidence_chunk_ids: list[str] = Field(default_factory=list)


class ManagementAlgorithmInput(BaseModel):
    """Unverified management algorithm produced by the LLM."""

    model_config = ConfigDict(extra="ignore")

    unstable_patient: str
    stable_patient: str
    operative_trigger: str
    evidence_chunk_ids: list[str] = Field(default_factory=list)


class PearlItemInput(BaseModel):
    """Unverified surgical pearl or pitfall produced by the LLM."""

    model_config = ConfigDict(extra="ignore")

    text: str
    evidence_chunk_ids: list[str] = Field(default_factory=list)


class CitationInput(BaseModel):
    """Unverified verbatim citation produced by the LLM (no provenance fields trusted)."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: str
    exact_excerpt: str

    @model_validator(mode="before")
    @classmethod
    def _coerce_excerpt_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "exact_excerpt" not in data:
            for alt in ("excerpt", "quote", "text", "verbatim_excerpt"):
                if isinstance(data.get(alt), str):
                    data = dict(data)
                    data["exact_excerpt"] = data[alt]
                    break
        return data


class ConsultLLMOutput(BaseModel):
    """Structured consult output expected from the LLM prior to deterministic verification."""

    model_config = ConfigDict(extra="ignore")

    ranked_differential: list[DifferentialItemInput] = Field(default_factory=list)
    discriminating_workup: list[WorkupItemInput] = Field(default_factory=list)
    management_algorithm: ManagementAlgorithmInput
    surgical_pearls_and_pitfalls: list[PearlItemInput] = Field(default_factory=list)
    citations: list[CitationInput] = Field(default_factory=list)
    insufficient_evidence: bool
    evidence_gap_note: Optional[str] = None


class VerifiedDifferentialItem(DifferentialItemInput):
    """Verified differential diagnosis item with deterministic grounding flag."""

    ungrounded: bool = False


class VerifiedWorkupItem(WorkupItemInput):
    """Verified diagnostic workup item with deterministic grounding flag."""

    ungrounded: bool = False


class VerifiedManagementAlgorithm(ManagementAlgorithmInput):
    """Verified management algorithm with deterministic grounding flag."""

    ungrounded: bool = False


class VerifiedPearlItem(PearlItemInput):
    """Verified surgical pearl/pitfall with deterministic grounding flag."""

    ungrounded: bool = False


class VerifiedCitation(BaseModel):
    """Verified verbatim citation enriched exclusively from SQLite provenance."""

    chunk_id: str
    exact_excerpt: str
    guideline_id: str
    guideline_title: str
    page_number: int
    section: str
    kind: ChunkKind
    is_manual_note: bool = False


class VerificationSummary(BaseModel):
    """Summary counts from deterministic post-LLM verification."""

    citations_returned: int
    citations_verified: int
    items_ungrounded: int


class ConsultResponse(BaseModel):
    """Full verified response returned by POST /api/consult and saved to consult_history."""

    consult_id: str
    vignette: str
    specialty_filter: Optional[str] = None
    ranked_differential: list[VerifiedDifferentialItem] = Field(default_factory=list)
    discriminating_workup: list[VerifiedWorkupItem] = Field(default_factory=list)
    management_algorithm: Optional[VerifiedManagementAlgorithm] = None
    surgical_pearls_and_pitfalls: list[VerifiedPearlItem] = Field(default_factory=list)
    citations: list[VerifiedCitation] = Field(default_factory=list)
    insufficient_evidence: bool
    evidence_gap_note: Optional[str] = None
    verification: VerificationSummary
    retrieved_chunks: list[SearchHit] = Field(default_factory=list)
    re_index_needed_guidelines: list[ReindexNotice] = Field(default_factory=list)
    retrieval_warning: Optional[str] = None
    best_cosine: Optional[float] = None
    min_cosine: float = 0.0
    llm_skipped: bool = False
    active_embedding_model: str = ""
    active_llm_model: str = ""
    created_at: str = ""


class IllnessScriptPrompt(BaseModel):
    """Structured cold-recall or follow-up prompt attached to an illness script."""

    title: str
    prompt: str
    answer: Optional[str] = None


class NotionScriptRawPayload(BaseModel):
    """Raw page payload returned by Notion fetch MCP tool."""

    title: str = ""
    url: str = ""
    text: str


class NotionScriptsImportRequest(BaseModel):
    """Request body for importing Notion illness scripts into Knowledge + Phase 3 storage."""

    scripts: list[NotionScriptRawPayload] = Field(..., min_length=1)
    guideline_title: str = Field(default="Notion Illness Scripts", min_length=1, max_length=300)
    specialty: str = Field(default="General Surgery", min_length=1, max_length=120)
    year: int = Field(default=2026, ge=1950, le=2100)
    embed_chunks: bool = True


class IllnessScriptItem(BaseModel):
    """Structured Illness Script record ready for Search, Consult, and Phase 3 Active Recall."""

    id: str
    notion_url: Optional[str] = None
    condition: str
    system: str
    script_type: str
    priority: str
    guideline_source: str
    status: str
    times_tested: int = 0
    last_reviewed: Optional[str] = None
    guideline_id: Optional[str] = None
    page_number: Optional[int] = None
    summary_60s: str = ""
    prompts: list[IllnessScriptPrompt] = Field(default_factory=list)
    updated_at: str = ""


class IllnessScriptListResponse(BaseModel):
    """List of synced Illness Scripts stored for Consult provenance and Phase 3 recall."""

    count: int
    scripts: list[IllnessScriptItem] = Field(default_factory=list)


class NotionScriptsImportResponse(BaseModel):
    """Result returned after importing Notion Illness Scripts."""

    guideline: GuidelineSummary
    scripts_imported: int
    chunks_created: int
    embedded_chunks: int
    pending_embedding_chunks: int
    warning: Optional[str] = None
    scripts: list[IllnessScriptItem] = Field(default_factory=list)


class EmbedPendingResponse(BaseModel):
    """Result returned after backfilling NULL chunk embeddings."""

    embedding_model: str
    embedded_now: int
    remaining_pending: int
    warning: Optional[str] = None


CardMode = Literal[
    "cold_recall",
    "standard",
    "trap_breaker",
    "dual_source",
    "escalation",
    "rapid_fire",
    "consult_derived",
]
CardStatus = Literal["draft", "approved", "archived"]


class EscalationStep2(BaseModel):
    """Second clinical step revealed during 2 AM Escalation scenarios."""

    finding: str
    question: str
    expected_decision: str


class ScenarioVariant(BaseModel):
    """Mutated surface vignette preserving the same underlying guideline rule."""

    scenario: str
    prompt_question: str
    key_mutation: str
    escalation_step2: Optional[EscalationStep2] = None
    citations: list[VerifiedCitation] = Field(default_factory=list)
    generated_at_reps: int = 0
    updated_at: str = ""


class ScenarioDraftLLMCard(BaseModel):
    """Raw structured scenario produced by LLM prior to deterministic citation verification."""

    model_config = ConfigDict(extra="ignore")

    base_scenario: str
    prompt_question: str
    target_diagnosis: str
    management_threshold: str
    rationale_and_citation: str
    escalation_step2: Optional[EscalationStep2] = None
    citations: list[CitationInput] = Field(default_factory=list)


class ScenarioBatchLLMOutput(BaseModel):
    """Batch of LLM-generated surgical recall scenarios."""

    model_config = ConfigDict(extra="ignore")

    cards: list[ScenarioDraftLLMCard] = Field(default_factory=list)


class ScenarioMutateLLMOutput(BaseModel):
    """Mutated clinical scenario output from LLM prior to citation verification."""

    model_config = ConfigDict(extra="ignore")

    scenario: str
    prompt_question: str
    key_mutation: str
    escalation_step2: Optional[EscalationStep2] = None
    citations: list[CitationInput] = Field(default_factory=list)


class AnswerCheckResponse(BaseModel):
    """Quick structured feedback comparing user's typed recall against guideline thresholds."""

    model_config = ConfigDict(extra="ignore")

    verdict: Literal["Strong", "Partial", "Missed Trap/Threshold"]
    what_you_nailed: str
    what_you_missed: str
    critical_rule: str


class RecallCardOut(BaseModel):
    """Serialized Phase 3 recall card with FSRS schedule, citations, and variant state."""

    id: str
    source_consult_id: Optional[str] = None
    script_id: Optional[str] = None
    guideline_id: Optional[str] = None
    specialty: str
    card_mode: CardMode
    priority_tag: str
    base_scenario: str
    prompt_question: str
    target_diagnosis: str
    management_threshold: str
    rationale_and_citation: str
    citations: list[VerifiedCitation] = Field(default_factory=list)
    escalation_step2: Optional[EscalationStep2] = None
    active_variant: Optional[ScenarioVariant] = None
    status: CardStatus
    grounded: bool
    mutation_count: int = 0
    fsrs_state: dict[str, Any] = Field(default_factory=dict)
    interval_previews: dict[str, str] = Field(default_factory=dict)
    needs_auto_mutation: bool = False
    due_date: str
    updated_at: str


class TrainSummaryResponse(BaseModel):
    """High-level Phase 3 queue counters and knowledge counts."""

    due_count: int
    approved_count: int
    draft_count: int
    archived_count: int
    total_reviews: int
    personal_miss_due: int
    script_count: int
    guideline_count: int


class TrainQueueResponse(BaseModel):
    """Ordered list of training/browsing cards."""

    cards: list[RecallCardOut] = Field(default_factory=list)
    due_count: int
    total_matching: int


class SeedScriptsResponse(BaseModel):
    """Result from seeding recall cards from synced Notion Illness Scripts."""

    created_count: int
    skipped_existing: int
    cards: list[RecallCardOut] = Field(default_factory=list)


class GenerateScenarioRequest(BaseModel):
    """Parameters for on-demand AI or offline Rapid-Fire scenario generation."""

    script_id: Optional[str] = None
    guideline_id: Optional[str] = None
    system: Optional[str] = None
    mode: CardMode = "standard"
    count: int = Field(default=3, ge=1, le=5)
    auto_approve_if_grounded: bool = True


class GenerateScenarioResponse(BaseModel):
    """Result from generating grounded surgical training scenarios."""

    created_count: int
    auto_approved_count: int
    draft_count: int
    cards: list[RecallCardOut] = Field(default_factory=list)
    warning: Optional[str] = None


class CardReviewRequest(BaseModel):
    """Submit a 1..4 FSRS rating after reviewing a recall card."""

    rating: Literal[1, 2, 3, 4]
    response_text: Optional[str] = Field(default=None, max_length=4000)
    card_mutated: bool = False


class CardReviewResponse(BaseModel):
    """Updated card schedule after submitting a review rating."""

    card: RecallCardOut
    interval_label: str
    next_due: str
    script_times_tested: Optional[int] = None


class CardUpdateRequest(BaseModel):
    """Edit card text, change status, or reset active mutation."""

    status: Optional[CardStatus] = None
    base_scenario: Optional[str] = Field(default=None, min_length=1, max_length=6000)
    prompt_question: Optional[str] = Field(default=None, min_length=1, max_length=2000)
    target_diagnosis: Optional[str] = Field(default=None, min_length=1, max_length=1000)
    management_threshold: Optional[str] = Field(default=None, min_length=1, max_length=3000)
    rationale_and_citation: Optional[str] = Field(default=None, min_length=1, max_length=4000)
    clear_variant: bool = False


class AnswerCheckRequest(BaseModel):
    """Request quick AI feedback on user's recalled answer before revealing."""

    user_answer: str = Field(..., min_length=1, max_length=4000)
    use_variant: bool = True


class MCQOptionDraft(BaseModel):
    """One LLM-authored MCQ option before server-side shuffling."""

    text: str = Field(..., min_length=3, max_length=360)
    is_correct: bool
    explanation: str = Field(..., min_length=3, max_length=400)


class CardMCQLLMOutput(BaseModel):
    """Structured 4-choice surgical board MCQ generated from a recall card."""

    model_config = ConfigDict(extra="ignore")

    options: list[MCQOptionDraft] = Field(..., min_length=4, max_length=4)


class CardMCQOption(BaseModel):
    """Serialized MCQ option returned to the client."""

    text: str
    is_correct: bool
    explanation: str


class CardMCQRequest(BaseModel):
    """Request 4-option MCQ choices for a recall card."""

    use_variant: bool = True
    force_refresh: bool = False


class CardMCQResponse(BaseModel):
    """Shuffled 4-choice MCQ payload for an active recall card."""

    card_id: str
    question: str
    options: list[CardMCQOption]
    correct_index: int
    source: Literal["ai", "deck_fallback"]
    cached: bool = False


CasePhase = Literal["preop", "postop"]


class SurgicalCaseOut(BaseModel):
    """Surgical case entry selectable in the Cases / Peri-Op tab."""

    id: str
    title: str
    system: str
    search_keywords: str
    is_custom: bool = False
    has_preop_cache: bool = False
    has_postop_cache: bool = False
    preop_cache_stale: bool = False
    postop_cache_stale: bool = False
    created_at: str


class SurgicalCaseListResponse(BaseModel):
    """Ordered directory of surgical cases."""

    count: int
    cases: list[SurgicalCaseOut] = Field(default_factory=list)


class SurgicalCaseCreateRequest(BaseModel):
    """Create a custom surgical procedure / case in the directory."""

    title: str = Field(..., min_length=2, max_length=160)
    system: str = Field(default="General Surgery", min_length=1, max_length=80)
    search_keywords: str = Field(default="", max_length=500)


class CaseChecklistItemLLM(BaseModel):
    """Raw checklist item generated by LLM prior to strict citation verification."""

    model_config = ConfigDict(extra="ignore")

    title: str
    detail: str
    timing_or_trigger: str = ""
    critical: bool = False
    evidence_chunk_ids: list[str] = Field(default_factory=list)


class CaseChecklistSectionLLM(BaseModel):
    """Raw checklist section generated by LLM."""

    model_config = ConfigDict(extra="ignore")

    id: str
    title: str
    items: list[CaseChecklistItemLLM] = Field(default_factory=list)


class CaseChecklistLLMOutput(BaseModel):
    """Structured pre-op or post-op checklist payload from LLM prior to verification."""

    model_config = ConfigDict(extra="ignore")

    sections: list[CaseChecklistSectionLLM] = Field(default_factory=list)
    citations: list[CitationInput] = Field(default_factory=list)
    insufficient_evidence: bool = False
    evidence_gap_note: Optional[str] = None
    missing_guidelines_note: Optional[str] = None


class CaseChecklistItemOut(BaseModel):
    """Verified guideline-only item rendered as a bedside checklist row."""

    id: str
    title: str
    detail: str
    timing_or_trigger: str = ""
    critical: bool = False
    evidence_chunk_ids: list[str] = Field(default_factory=list)


class CaseChecklistSectionOut(BaseModel):
    """Verified section in a pre-op or post-op surgical case guide."""

    id: str
    title: str
    items: list[CaseChecklistItemOut] = Field(default_factory=list)


class CaseChecklistResponse(BaseModel):
    """Strict guideline-only pre-op or post-op checklist with verification & gap reporting."""

    case_id: str
    case_title: str
    system: str
    phase: CasePhase
    sections: list[CaseChecklistSectionOut] = Field(default_factory=list)
    missing_guidelines_note: Optional[str] = None
    citations: list[VerifiedCitation] = Field(default_factory=list)
    insufficient_evidence: bool = False
    evidence_gap_note: Optional[str] = None
    items_omitted_ungrounded: int = 0
    verification: VerificationSummary
    retrieved_chunks: list[SearchHit] = Field(default_factory=list)
    best_cosine: Optional[float] = None
    retrieval_warning: Optional[str] = None
    active_llm_model: Optional[str] = None
    cached: bool = False
    cache_stale: bool = False
    generated_at: str
