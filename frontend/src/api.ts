import type {
  AnswerCheckResponse,
  CardMCQResponse,
  CardMode,
  CardReviewResponse,
  CardStatus,
  CaseChecklistResponse,
  CasePhase,
  ConsultResponse,
  EmbedPendingResponse,
  GenerateScenarioResponse,
  GuidelineListResponse,
  GuidelineSummary,
  HealthResponse,
  IllnessScriptListResponse,
  ManualNoteResponse,
  PageInspectResponse,
  RecallCardOut,
  SearchResponse,
  SeedScriptsResponse,
  SurgicalCaseListResponse,
  SurgicalCaseOut,
  TrainQueueResponse,
  TrainSummaryResponse
} from "./types";

const TOKEN_STORAGE_KEY = "surgrecall_app_token";

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export function getStoredToken(): string {
  return localStorage.getItem(TOKEN_STORAGE_KEY) ?? "";
}

export function setStoredToken(token: string): void {
  const trimmed = token.trim();
  if (trimmed) {
    localStorage.setItem(TOKEN_STORAGE_KEY, trimmed);
  } else {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
  }
}

let unauthorizedHandler: (() => void) | null = null;

export function onUnauthorized(handler: () => void): void {
  unauthorizedHandler = handler;
}

async function apiFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const token = getStoredToken();
  const headers = new Headers(init.headers ?? {});
  if (token) {
    headers.set("X-App-Token", token);
  }

  const response = await fetch(path, {
    ...init,
    headers
  });

  if (response.status === 401) {
    unauthorizedHandler?.();
    throw new ApiError(401, "Invalid or missing App Token.");
  }

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const data = (await response.json()) as { detail?: string };
      if (data?.detail) {
        detail = data.detail;
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new ApiError(response.status, detail);
  }

  return response;
}

export async function fetchHealth(tokenOverride?: string): Promise<HealthResponse> {
  const headers: Record<string, string> = {};
  const token = tokenOverride ?? getStoredToken();
  if (token) {
    headers["X-App-Token"] = token;
  }
  const response = await fetch("/api/health", { headers });
  if (response.status === 401) {
    throw new ApiError(401, "Invalid or missing App Token.");
  }
  if (!response.ok) {
    throw new ApiError(response.status, `Health check failed (${response.status})`);
  }
  return (await response.json()) as HealthResponse;
}

export async function fetchGuidelines(): Promise<GuidelineListResponse> {
  const res = await apiFetch("/api/guidelines");
  return (await res.json()) as GuidelineListResponse;
}

export async function uploadGuideline(params: {
  file: File;
  title: string;
  specialty: string;
  year: number;
}): Promise<GuidelineSummary> {
  const formData = new FormData();
  formData.append("file", params.file);
  formData.append("title", params.title);
  formData.append("specialty", params.specialty);
  formData.append("year", String(params.year));

  const res = await apiFetch("/api/guidelines/upload", {
    method: "POST",
    body: formData
  });
  return (await res.json()) as GuidelineSummary;
}

export async function updateGuidelineMetadata(
  id: string,
  payload: { title?: string; specialty?: string; year?: number }
): Promise<GuidelineSummary> {
  const res = await apiFetch(`/api/guidelines/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  return (await res.json()) as GuidelineSummary;
}

export async function deleteGuideline(id: string): Promise<void> {
  await apiFetch(`/api/guidelines/${encodeURIComponent(id)}`, {
    method: "DELETE"
  });
}

export async function fetchPageInspect(
  guidelineId: string,
  pageNumber: number
): Promise<PageInspectResponse> {
  const res = await apiFetch(
    `/api/guidelines/${encodeURIComponent(guidelineId)}/pages/${pageNumber}`
  );
  return (await res.json()) as PageInspectResponse;
}

export async function fetchPageImageUrl(
  guidelineId: string,
  pageNumber: number
): Promise<string> {
  const res = await apiFetch(
    `/api/guidelines/${encodeURIComponent(guidelineId)}/pages/${pageNumber}/image`
  );
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export async function addManualNote(
  guidelineId: string,
  page: number,
  text: string
): Promise<ManualNoteResponse> {
  const res = await apiFetch(`/api/guidelines/${encodeURIComponent(guidelineId)}/notes`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ page, text })
  });
  return (await res.json()) as ManualNoteResponse;
}

export async function searchGuidelines(
  query: string,
  specialty?: string
): Promise<SearchResponse> {
  const searchParams = new URLSearchParams();
  searchParams.set("q", query);
  if (specialty && specialty !== "all") {
    searchParams.set("specialty", specialty);
  }
  const res = await apiFetch(`/api/search?${searchParams.toString()}`);
  return (await res.json()) as SearchResponse;
}

export async function runConsult(
  vignette: string,
  specialtyFilter?: string
): Promise<ConsultResponse> {
  const payload: { vignette: string; specialty_filter?: string } = { vignette };
  if (specialtyFilter && specialtyFilter !== "all") {
    payload.specialty_filter = specialtyFilter;
  }
  const res = await apiFetch("/api/consult", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  return (await res.json()) as ConsultResponse;
}

export async function fetchIllnessScripts(): Promise<IllnessScriptListResponse> {
  const res = await apiFetch("/api/illness-scripts");
  return (await res.json()) as IllnessScriptListResponse;
}

export async function embedPendingChunks(): Promise<EmbedPendingResponse> {
  const res = await apiFetch("/api/guidelines/embed-pending", {
    method: "POST"
  });
  return (await res.json()) as EmbedPendingResponse;
}

export async function fetchTrainSummary(): Promise<TrainSummaryResponse> {
  const res = await apiFetch("/api/train/summary");
  return (await res.json()) as TrainSummaryResponse;
}

export async function fetchTrainQueue(params?: {
  filterMode?: "due" | "approved" | "draft" | "archived" | "all";
  system?: string;
  cardMode?: string;
  source?: string;
  randomize?: boolean;
  limit?: number;
}): Promise<TrainQueueResponse> {
  const sp = new URLSearchParams();
  if (params?.filterMode) sp.set("filter_mode", params.filterMode);
  if (params?.system && params.system !== "all") sp.set("system", params.system);
  if (params?.cardMode && params.cardMode !== "all") sp.set("card_mode", params.cardMode);
  if (params?.source && params.source !== "all") sp.set("source", params.source);
  if (typeof params?.randomize === "boolean") sp.set("randomize", String(params.randomize));
  if (params?.limit) sp.set("limit", String(params.limit));
  const qs = sp.toString();
  const res = await apiFetch(`/api/train/queue${qs ? `?${qs}` : ""}`);
  return (await res.json()) as TrainQueueResponse;
}

export async function seedTrainFromScripts(): Promise<SeedScriptsResponse> {
  const res = await apiFetch("/api/train/seed-scripts", { method: "POST" });
  return (await res.json()) as SeedScriptsResponse;
}

export async function generateTrainScenarios(payload: {
  script_id?: string | null;
  guideline_id?: string | null;
  system?: string | null;
  mode: CardMode;
  count: number;
  auto_approve_if_grounded?: boolean;
}): Promise<GenerateScenarioResponse> {
  const res = await apiFetch("/api/train/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  return (await res.json()) as GenerateScenarioResponse;
}

export async function createCardFromConsult(consultId: string): Promise<RecallCardOut> {
  const res = await apiFetch(`/api/train/from-consult/${encodeURIComponent(consultId)}`, {
    method: "POST"
  });
  return (await res.json()) as RecallCardOut;
}

export async function mutateTrainCard(cardId: string): Promise<RecallCardOut> {
  const res = await apiFetch(`/api/train/cards/${encodeURIComponent(cardId)}/mutate`, {
    method: "POST"
  });
  return (await res.json()) as RecallCardOut;
}

export async function checkTrainAnswer(
  cardId: string,
  userAnswer: string,
  useVariant = true
): Promise<AnswerCheckResponse> {
  const res = await apiFetch(`/api/train/cards/${encodeURIComponent(cardId)}/check-answer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_answer: userAnswer, use_variant: useVariant })
  });
  return (await res.json()) as AnswerCheckResponse;
}

export async function fetchTrainCardMCQ(
  cardId: string,
  options?: { useVariant?: boolean; forceRefresh?: boolean }
): Promise<CardMCQResponse> {
  const res = await apiFetch(`/api/train/cards/${encodeURIComponent(cardId)}/mcq`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      use_variant: options?.useVariant ?? true,
      force_refresh: options?.forceRefresh ?? false
    })
  });
  return (await res.json()) as CardMCQResponse;
}

export async function reviewTrainCard(
  cardId: string,
  payload: { rating: 1 | 2 | 3 | 4; response_text?: string; card_mutated?: boolean }
): Promise<CardReviewResponse> {
  const res = await apiFetch(`/api/train/cards/${encodeURIComponent(cardId)}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  return (await res.json()) as CardReviewResponse;
}

export async function updateTrainCard(
  cardId: string,
  payload: {
    status?: CardStatus;
    base_scenario?: string;
    prompt_question?: string;
    target_diagnosis?: string;
    management_threshold?: string;
    rationale_and_citation?: string;
    clear_variant?: boolean;
  }
): Promise<RecallCardOut> {
  const res = await apiFetch(`/api/train/cards/${encodeURIComponent(cardId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  return (await res.json()) as RecallCardOut;
}

export async function deleteTrainCard(cardId: string): Promise<void> {
  await apiFetch(`/api/train/cards/${encodeURIComponent(cardId)}`, {
    method: "DELETE"
  });
}

export async function fetchSurgicalCases(): Promise<SurgicalCaseListResponse> {
  const res = await apiFetch("/api/cases");
  return (await res.json()) as SurgicalCaseListResponse;
}

export async function createSurgicalCase(payload: {
  title: string;
  system: string;
  search_keywords?: string;
}): Promise<SurgicalCaseOut> {
  const res = await apiFetch("/api/cases", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  return (await res.json()) as SurgicalCaseOut;
}

export async function deleteSurgicalCase(caseId: string): Promise<void> {
  await apiFetch(`/api/cases/${encodeURIComponent(caseId)}`, {
    method: "DELETE"
  });
}

export async function fetchCaseChecklist(
  caseId: string,
  phase: CasePhase,
  refresh = false
): Promise<CaseChecklistResponse> {
  const sp = new URLSearchParams({ phase });
  if (refresh) sp.set("refresh", "true");
  const res = await apiFetch(`/api/cases/${encodeURIComponent(caseId)}/checklist?${sp.toString()}`);
  return (await res.json()) as CaseChecklistResponse;
}
