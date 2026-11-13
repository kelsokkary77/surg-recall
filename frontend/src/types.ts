export type ChunkKind = "text" | "table" | "manual_note" | "figure_summary";

export interface PageReport {
  page_number: number;
  char_count: number;
  image_count: number;
  image_coverage: number;
  table_count: number;
  flags: string[];
}

export interface GuidelineReport {
  pages: PageReport[];
  flagged_page_count: number;
  total_tables: number;
  total_images: number;
}

export interface GuidelineSummary {
  id: string;
  title: string;
  specialty: string;
  year: number;
  filename: string;
  page_count: number;
  chunk_count: number;
  embedding_model: string;
  re_index_needed: boolean;
  pending_embedding_count?: number;
  flagged_page_count: number;
  report: GuidelineReport;
  created_at: string;
}

export interface GuidelineListResponse {
  embedding_model: string;
  guidelines: GuidelineSummary[];
}

export interface ChunkOut {
  id: string;
  guideline_id: string;
  page_number: number;
  section_header: string;
  kind: ChunkKind;
  content: string;
}

export interface PageInspectResponse {
  guideline_id: string;
  guideline_title: string;
  page_number: number;
  page_count: number;
  text: string;
  report: PageReport | null;
  chunks: ChunkOut[];
}

export interface ManualNoteResponse {
  chunk: ChunkOut;
  embedding_model: string;
}

export interface SearchHit {
  chunk_id: string;
  guideline_id: string;
  guideline_title: string;
  specialty: string;
  year: number;
  page_number: number;
  section_header: string;
  kind: ChunkKind;
  content: string;
  bm25_score: number | null;
  cosine_score: number | null;
  rrf_score: number | null;
  bm25_rank: number | null;
  vector_rank: number | null;
}

export interface ReindexNotice {
  id: string;
  title: string;
  stored_embedding_model: string;
  active_embedding_model: string;
}

export interface SearchResponse {
  query: string;
  specialty: string | null;
  sanitized_fts_query: string;
  active_embedding_model: string;
  bm25_hits: SearchHit[];
  vector_hits: SearchHit[];
  fused_hits: SearchHit[];
  re_index_needed_guidelines: ReindexNotice[];
}

export interface HealthResponse {
  status: string;
  fts5: boolean;
  sqlite_version: string;
  embedding_model: string;
  guideline_count: number;
  chunk_count: number;
  re_index_needed_count: number;
  pending_embedding_count?: number;
}

export type ProbabilityTier = "High" | "Moderate" | "Must-Rule-Out";
export type WorkupPriority = "STAT" | "Urgent" | "Routine";

export interface DifferentialItem {
  condition: string;
  probability_tier: ProbabilityTier;
  discriminating_features: string;
  evidence_chunk_ids: string[];
  ungrounded: boolean;
}

export interface WorkupItem {
  test: string;
  target_finding: string;
  priority: WorkupPriority;
  evidence_chunk_ids: string[];
  ungrounded: boolean;
}

export interface ManagementAlgorithm {
  unstable_patient: string;
  stable_patient: string;
  operative_trigger: string;
  evidence_chunk_ids: string[];
  ungrounded: boolean;
}

export interface PearlItem {
  text: string;
  evidence_chunk_ids: string[];
  ungrounded: boolean;
}

export interface VerifiedCitation {
  chunk_id: string;
  exact_excerpt: string;
  guideline_id: string;
  guideline_title: string;
  page_number: number;
  section: string;
  kind: ChunkKind;
  is_manual_note: boolean;
}

export interface VerificationSummary {
  citations_returned: number;
  citations_verified: number;
  items_ungrounded: number;
}

export interface ConsultResponse {
  consult_id: string;
  vignette: string;
  specialty_filter: string | null;
  ranked_differential: DifferentialItem[];
  discriminating_workup: WorkupItem[];
  management_algorithm: ManagementAlgorithm | null;
  surgical_pearls_and_pitfalls: PearlItem[];
  citations: VerifiedCitation[];
  insufficient_evidence: boolean;
  evidence_gap_note: string | null;
  verification: VerificationSummary;
  retrieved_chunks: SearchHit[];
  re_index_needed_guidelines: ReindexNotice[];
  retrieval_warning: string | null;
  best_cosine: number | null;
  min_cosine: number;
  llm_skipped: boolean;
  active_embedding_model: string;
  active_llm_model: string;
  created_at: string;
}

export interface IllnessScriptPrompt {
  title: string;
  prompt: string;
  answer: string | null;
}

export interface IllnessScriptItem {
  id: string;
  notion_url: string | null;
  condition: string;
  system: string;
  script_type: string;
  priority: string;
  guideline_source: string;
  status: string;
  times_tested: number;
  last_reviewed: string | null;
  guideline_id: string | null;
  page_number: number | null;
  summary_60s: string;
  prompts: IllnessScriptPrompt[];
  updated_at: string;
}

export interface IllnessScriptListResponse {
  count: number;
  scripts: IllnessScriptItem[];
}

export interface EmbedPendingResponse {
  embedding_model: string;
  embedded_now: number;
  remaining_pending: number;
  warning: string | null;
}
