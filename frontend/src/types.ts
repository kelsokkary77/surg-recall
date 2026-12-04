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
  embedded?: boolean;
  warning?: string | null;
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
  highlight_terms?: string[];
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

export type CardMode =
  | "cold_recall"
  | "standard"
  | "trap_breaker"
  | "dual_source"
  | "escalation"
  | "rapid_fire"
  | "consult_derived";

export type CardStatus = "draft" | "approved" | "archived";

export interface EscalationStep2 {
  finding: string;
  question: string;
  expected_decision: string;
}

export interface ScenarioVariant {
  scenario: string;
  prompt_question: string;
  key_mutation: string;
  escalation_step2: EscalationStep2 | null;
  citations: VerifiedCitation[];
  generated_at_reps: number;
  updated_at: string;
}

export interface FSRSCardState {
  state: "new" | "learning" | "review" | "relearning";
  stability: number;
  difficulty: number;
  elapsed_days: number;
  scheduled_days: number;
  reps: number;
  lapses: number;
  last_review: string | null;
}

export interface RecallCardOut {
  id: string;
  source_consult_id: string | null;
  script_id: string | null;
  guideline_id: string | null;
  specialty: string;
  card_mode: CardMode;
  priority_tag: string;
  base_scenario: string;
  prompt_question: string;
  target_diagnosis: string;
  management_threshold: string;
  rationale_and_citation: string;
  citations: VerifiedCitation[];
  escalation_step2: EscalationStep2 | null;
  active_variant: ScenarioVariant | null;
  status: CardStatus;
  grounded: boolean;
  mutation_count: number;
  fsrs_state: FSRSCardState;
  interval_previews: Record<string, string>;
  needs_auto_mutation: boolean;
  due_date: string;
  updated_at: string;
}

export interface TrainSummaryResponse {
  due_count: number;
  approved_count: number;
  draft_count: number;
  archived_count: number;
  total_reviews: number;
  personal_miss_due: number;
  script_count: number;
  guideline_count: number;
}

export interface TrainQueueResponse {
  cards: RecallCardOut[];
  due_count: number;
  total_matching: number;
}

export interface SeedScriptsResponse {
  created_count: number;
  skipped_existing: number;
  cards: RecallCardOut[];
}

export interface GenerateScenarioResponse {
  created_count: number;
  auto_approved_count: number;
  draft_count: number;
  cards: RecallCardOut[];
  warning: string | null;
}

export interface CardReviewResponse {
  card: RecallCardOut;
  interval_label: string;
  next_due: string;
  script_times_tested: number | null;
}

export interface AnswerCheckResponse {
  verdict: "Strong" | "Partial" | "Missed Trap/Threshold";
  what_you_nailed: string;
  what_you_missed: string;
  critical_rule: string;
}

export interface CardMCQOption {
  text: string;
  is_correct: boolean;
  explanation: string;
}

export interface CardMCQResponse {
  card_id: string;
  question: string;
  options: CardMCQOption[];
  correct_index: number;
  source: "ai" | "deck_fallback";
  cached: boolean;
}

export type CasePhase = "preop" | "postop";

export interface SurgicalCaseOut {
  id: string;
  title: string;
  system: string;
  search_keywords: string;
  is_custom: boolean;
  has_preop_cache: boolean;
  has_postop_cache: boolean;
  preop_cache_stale?: boolean;
  postop_cache_stale?: boolean;
  created_at: string;
}

export interface SurgicalCaseListResponse {
  count: number;
  cases: SurgicalCaseOut[];
}

export interface CaseChecklistItemOut {
  id: string;
  title: string;
  detail: string;
  timing_or_trigger: string;
  critical: boolean;
  evidence_chunk_ids: string[];
}

export interface CaseChecklistSectionOut {
  id: string;
  title: string;
  items: CaseChecklistItemOut[];
}

export interface CaseChecklistResponse {
  case_id: string;
  case_title: string;
  system: string;
  phase: CasePhase;
  sections: CaseChecklistSectionOut[];
  missing_guidelines_note: string | null;
  citations: VerifiedCitation[];
  insufficient_evidence: boolean;
  evidence_gap_note: string | null;
  items_omitted_ungrounded: number;
  verification: VerificationSummary;
  retrieved_chunks: SearchHit[];
  best_cosine: number | null;
  retrieval_warning: string | null;
  active_llm_model: string | null;
  cached: boolean;
  cache_stale?: boolean;
  generated_at: string;
}
