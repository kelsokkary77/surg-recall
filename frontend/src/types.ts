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
}
