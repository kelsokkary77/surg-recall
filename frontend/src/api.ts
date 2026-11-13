import type {
  ConsultResponse,
  EmbedPendingResponse,
  GuidelineListResponse,
  GuidelineSummary,
  HealthResponse,
  IllnessScriptListResponse,
  ManualNoteResponse,
  PageInspectResponse,
  SearchResponse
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
