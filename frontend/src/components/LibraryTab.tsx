import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent, type FormEvent } from "react";
import {
  AlertTriangle,
  BookOpen,
  Eye,
  FileUp,
  Loader2,
  Pencil,
  RefreshCw,
  Search
} from "lucide-react";
import {
  deleteGuideline,
  embedPendingChunks,
  fetchGuidelines,
  fetchIllnessScripts,
  searchGuidelines,
  updateGuidelineMetadata,
  uploadGuideline
} from "../api";
import type { GuidelineSummary, SearchHit, SearchResponse } from "../types";
import { CollapsibleSection } from "./CollapsibleSection";
import { ConfirmDeleteButton } from "./ConfirmDeleteButton";
import { HighlightText, getMatchCenteredExcerpt } from "./HighlightText";
import { PageInspector } from "./PageInspector";

function inferMetadataFromFilename(filename: string): { title: string; year: string | null } {
  const cleanTitle = filename
    .replace(/\.pdf$/i, "")
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  const maxPlausibleYear = new Date().getFullYear() + 1;
  const yearMatches = Array.from(filename.matchAll(/(?:^|[^\d])(19[5-9]\d|20\d{2})(?=[^\d]|$)/g))
    .map((m) => Number.parseInt(m[1], 10))
    .filter((y) => y >= 1950 && y <= maxPlausibleYear);
  const inferredYear = yearMatches.length > 0 ? String(yearMatches[yearMatches.length - 1]) : null;
  return { title: cleanTitle, year: inferredYear };
}

const SPECIALTY_PRESETS = [
  "General Surgery",
  "Biliary / HPB",
  "Colorectal",
  "Emergency / Acute Care",
  "Trauma",
  "Hernia",
  "Upper GI",
  "Endocrine",
  "Breast"
];

export function LibraryTab({
  guidelinesVersion = 0,
  onGuidelinesMutated
}: {
  guidelinesVersion?: number;
  onGuidelinesMutated?: () => void;
} = {}) {
  const [guidelines, setGuidelines] = useState<GuidelineSummary[]>([]);
  const [activeEmbeddingModel, setActiveEmbeddingModel] = useState<string>("");
  const [loadingList, setLoadingList] = useState<boolean>(true);
  const [listError, setListError] = useState<string | null>(null);

  // Upload state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [title, setTitle] = useState("");
  const [specialty, setSpecialty] = useState("General Surgery");
  const [year, setYear] = useState<string>(String(new Date().getFullYear()));
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadSuccess, setUploadSuccess] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const titleEditedRef = useRef(false);
  const yearEditedRef = useRef(false);

  // Edit metadata state
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState("");
  const [editSpecialty, setEditSpecialty] = useState("");
  const [editYear, setEditYear] = useState("");
  const [savingEdit, setSavingEdit] = useState(false);

  // Delete & collapsible sections state
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [libraryOpen, setLibraryOpen] = useState(false);
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);

  // Inspector state
  const [inspectTarget, setInspectTarget] = useState<{
    guideline: GuidelineSummary;
    initialPage?: number;
    highlightTerms?: string[];
  } | null>(null);

  // Search test state
  const [searchQuery, setSearchQuery] = useState("");
  const [searchSpecialty, setSearchSpecialty] = useState("all");
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [searchTab, setSearchTab] = useState<"fused" | "bm25" | "vector">("fused");
  const [expandedHitIds, setExpandedHitIds] = useState<Record<string, boolean>>({});

  // Notion Illness Scripts & pending vector backfill state
  const [scriptsCount, setScriptsCount] = useState<number>(0);
  const [embeddingPending, setEmbeddingPending] = useState(false);
  const [embedNotice, setEmbedNotice] = useState<string | null>(null);

  const loadGuidelines = useCallback(async () => {
    setLoadingList(true);
    setListError(null);
    try {
      const [res, scriptsRes] = await Promise.all([
        fetchGuidelines(),
        fetchIllnessScripts().catch(() => ({ count: 0, scripts: [] }))
      ]);
      setGuidelines(res.guidelines);
      setActiveEmbeddingModel(res.embedding_model);
      setScriptsCount(scriptsRes.count);
    } catch (err) {
      setListError(err instanceof Error ? err.message : "Failed to load guidelines.");
    } finally {
      setLoadingList(false);
    }
  }, []);

  const totalPendingVectors = useMemo(
    () => guidelines.reduce((acc, g) => acc + (g.pending_embedding_count ?? 0), 0),
    [guidelines]
  );

  async function handleEmbedPending() {
    setEmbeddingPending(true);
    setEmbedNotice(null);
    setListError(null);
    try {
      const res = await embedPendingChunks();
      if (res.warning) {
        setEmbedNotice(res.warning);
      } else if (res.embedded_now > 0) {
        setEmbedNotice(
          `Embedded ${res.embedded_now} pending chunk${res.embedded_now === 1 ? "" : "s"} (${res.remaining_pending} remaining).`
        );
      } else {
        setEmbedNotice("All chunks already have vector embeddings.");
      }
      await loadGuidelines();
      onGuidelinesMutated?.();
    } catch (err) {
      setListError(err instanceof Error ? err.message : "Failed to embed pending chunks.");
    } finally {
      setEmbeddingPending(false);
    }
  }

  useEffect(() => {
    void loadGuidelines();
  }, [loadGuidelines, guidelinesVersion]);

  const availableSpecialties = useMemo(() => {
    const set = new Set<string>(guidelines.map((g) => g.specialty));
    return Array.from(set).sort();
  }, [guidelines]);

  function handlePickedFile(file: File | undefined) {
    if (!file) return;
    setSelectedFile(file);
    setUploadSuccess(null);

    const existingSameName = guidelines.find((g) => g.filename === file.name);
    if (existingSameName) {
      setUploadError(
        `Already in your library as "${existingSameName.title}" (${existingSameName.year}).`
      );
    } else {
      setUploadError(null);
    }

    const inferred = inferMetadataFromFilename(file.name);
    if (!titleEditedRef.current || !title.trim()) {
      setTitle(inferred.title);
      titleEditedRef.current = false;
    }
    if (inferred.year && (!yearEditedRef.current || year === String(new Date().getFullYear()))) {
      setYear(inferred.year);
      yearEditedRef.current = false;
    } else if (!inferred.year && !yearEditedRef.current) {
      setYear(String(new Date().getFullYear()));
    }
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    handlePickedFile(file);
  }

  async function handleUpload(e: FormEvent) {
    e.preventDefault();
    if (!selectedFile) {
      setUploadError("Select a PDF file first.");
      return;
    }
    if (!title.trim()) {
      setUploadError("Enter a guideline title.");
      return;
    }
    const parsedYear = Number.parseInt(year, 10);
    if (Number.isNaN(parsedYear) || parsedYear < 1950 || parsedYear > 2100) {
      setUploadError("Enter a valid publication year.");
      return;
    }

    setUploading(true);
    setUploadError(null);
    setUploadSuccess(null);
    try {
      const created = await uploadGuideline({
        file: selectedFile,
        title: title.trim(),
        specialty: specialty.trim() || "General Surgery",
        year: parsedYear
      });
      setSelectedFile(null);
      setTitle("");
      setYear(String(new Date().getFullYear()));
      titleEditedRef.current = false;
      yearEditedRef.current = false;
      if (fileInputRef.current) fileInputRef.current.value = "";
      setUploadSuccess(
        (created.pending_embedding_count ?? 0) > 0
          ? `Indexed "${created.title}" (${created.page_count} pages, ${created.chunk_count} chunks; ${created.pending_embedding_count} queued for vector indexing — keyword search active).`
          : `Indexed "${created.title}" (${created.page_count} pages, ${created.chunk_count} chunks).`
      );
      await loadGuidelines();
      onGuidelinesMutated?.();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  }

  function startEdit(g: GuidelineSummary) {
    setEditingId(g.id);
    setEditTitle(g.title);
    setEditSpecialty(g.specialty);
    setEditYear(String(g.year));
    setListError(null);
  }

  async function handleSaveEdit(e: FormEvent, id: string) {
    e.preventDefault();
    const cleanTitle = editTitle.trim();
    const cleanSpecialty = editSpecialty.trim() || "General Surgery";
    const parsedYear = Number.parseInt(editYear, 10);
    if (!cleanTitle) {
      setListError("Guideline title cannot be empty.");
      return;
    }
    if (Number.isNaN(parsedYear) || parsedYear < 1950 || parsedYear > 2100) {
      setListError("Enter a valid publication year (1950-2100).");
      return;
    }
    setSavingEdit(true);
    setListError(null);
    try {
      await updateGuidelineMetadata(id, {
        title: cleanTitle,
        specialty: cleanSpecialty,
        year: parsedYear
      });
      setEditingId(null);
      await loadGuidelines();
      onGuidelinesMutated?.();
    } catch (err) {
      setListError(err instanceof Error ? err.message : "Failed to update guideline metadata.");
    } finally {
      setSavingEdit(false);
    }
  }

  async function handleDelete(id: string) {
    setDeletingId(id);
    try {
      await deleteGuideline(id);
      await loadGuidelines();
      onGuidelinesMutated?.();
    } catch (err) {
      setListError(err instanceof Error ? err.message : "Failed to delete guideline.");
    } finally {
      setDeletingId(null);
    }
  }

  async function handleSearch(e: FormEvent) {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    setSearching(true);
    setSearchError(null);
    try {
      const res = await searchGuidelines(searchQuery, searchSpecialty);
      setSearchResult(res);
      setExpandedHitIds({});
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : "Search failed.");
    } finally {
      setSearching(false);
    }
  }

  const activeHits: SearchHit[] = useMemo(() => {
    if (!searchResult) return [];
    if (searchTab === "bm25") return searchResult.bm25_hits;
    if (searchTab === "vector") return searchResult.vector_hits;
    return searchResult.fused_hits;
  }, [searchResult, searchTab]);

  const highlightTerms: string[] = useMemo(() => {
    if (!searchResult) return [];
    if (searchResult.highlight_terms && searchResult.highlight_terms.length > 0) {
      return searchResult.highlight_terms;
    }
    return searchResult.query.match(/[A-Za-z0-9]+/g)?.filter((t) => t.length > 2) ?? [];
  }, [searchResult]);

  const guidelineById = useMemo(() => {
    const map = new Map<string, GuidelineSummary>();
    for (const g of guidelines) {
      map.set(g.id, g);
    }
    return map;
  }, [guidelines]);

  return (
    <div className="space-y-5">
      {/* Drag-and-Drop PDF Upload */}
      <section className="bg-surface border border-borderSubtle rounded-2xl p-4 space-y-4">
        <h2 className="text-sm font-bold text-white flex items-center gap-2">
          <FileUp className="w-4 h-4 text-sky-400" aria-hidden="true" />
          Upload Guideline PDF
        </h2>

        <form onSubmit={handleUpload} className="space-y-3">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            aria-label="Drop a guideline PDF here or press Enter or Space to browse"
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            className={`cursor-pointer rounded-2xl border-2 border-dashed p-5 text-center transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 ${
              dragActive
                ? "border-sky-400 bg-sky-500/10"
                : "border-borderSubtle bg-bg hover:border-slate-500"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="application/pdf,.pdf"
              className="hidden"
              onChange={(e) => handlePickedFile(e.target.files?.[0])}
            />
            <FileUp className="w-7 h-7 text-sky-400 mx-auto mb-2" aria-hidden="true" />
            {selectedFile ? (
              <div>
                <p className="text-sm font-semibold text-white">{selectedFile.name}</p>
                <p className="text-xs text-slate-400 mt-0.5">
                  {(selectedFile.size / 1024 / 1024).toFixed(2)} MB • Tap to change
                </p>
              </div>
            ) : (
              <div>
                <p className="text-sm font-medium text-slate-200">
                  Drop a guideline PDF here or tap to browse
                </p>
                <p className="text-xs text-slate-400 mt-1">
                  Tables preserved intact • Page-by-page quality report generated
                </p>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="sm:col-span-1">
              <label htmlFor="g-title" className="block text-xs font-medium text-slate-300 mb-1">
                Guideline Title
              </label>
              <input
                id="g-title"
                type="text"
                value={title}
                onChange={(e) => {
                  titleEditedRef.current = Boolean(e.target.value.trim());
                  setTitle(e.target.value);
                }}
                placeholder="e.g. Tokyo Guidelines 2018"
                className="w-full h-11 px-3 rounded-xl bg-bg border border-borderSubtle text-sm text-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
              />
            </div>

            <div>
              <label htmlFor="g-specialty" className="block text-xs font-medium text-slate-300 mb-1">
                Specialty
              </label>
              <input
                id="g-specialty"
                list="specialty-presets"
                type="text"
                value={specialty}
                onChange={(e) => setSpecialty(e.target.value)}
                className="w-full h-11 px-3 rounded-xl bg-bg border border-borderSubtle text-sm text-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
              />
              <datalist id="specialty-presets">
                {SPECIALTY_PRESETS.map((sp) => (
                  <option key={sp} value={sp} />
                ))}
              </datalist>
            </div>

            <div>
              <label htmlFor="g-year" className="block text-xs font-medium text-slate-300 mb-1">
                Year
              </label>
              <input
                id="g-year"
                type="number"
                min={1950}
                max={2100}
                value={year}
                onChange={(e) => {
                  yearEditedRef.current = Boolean(e.target.value.trim());
                  setYear(e.target.value);
                }}
                className="w-full h-11 px-3 rounded-xl bg-bg border border-borderSubtle text-sm text-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
              />
            </div>
          </div>

          {uploadError && (
            <div className="rounded-xl bg-rose-950/60 border border-rose-800 px-3 py-2 text-xs text-rose-200">
              {uploadError}
            </div>
          )}
          {uploadSuccess && (
            <div className="rounded-xl bg-emerald-950/60 border border-emerald-700 px-3 py-2 text-xs text-emerald-200">
              {uploadSuccess}
            </div>
          )}

          <button
            type="submit"
            disabled={uploading || !selectedFile}
            className="w-full sm:w-auto h-12 px-6 rounded-xl bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold text-sm flex items-center justify-center gap-2"
          >
            {uploading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Extracting &amp; Indexing (may pause briefly for API rate limits)...
              </>
            ) : (
              "Ingest Guideline PDF"
            )}
          </button>
        </form>
      </section>

      {/* Guideline List (collapsible) */}
      <CollapsibleSection
        open={libraryOpen}
        onToggle={() => setLibraryOpen((v) => !v)}
        title={
          <span className="flex flex-wrap items-center gap-2 min-w-0">
            <BookOpen className="w-4 h-4 text-sky-400 shrink-0" aria-hidden="true" />
            <span>Guideline Library ({guidelines.length})</span>
            {scriptsCount > 0 && (
              <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-sky-500/15 border border-sky-500/40 text-sky-300">
                {scriptsCount} Illness Scripts synced
              </span>
            )}
            {totalPendingVectors > 0 && (
              <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-amber-500/15 border border-amber-500/40 text-amber-300">
                {totalPendingVectors} pending index
              </span>
            )}
          </span>
        }
        rightLabel={libraryOpen ? "Hide guidelines" : "Show guidelines"}
      >
        {totalPendingVectors > 0 && (
          <div className="flex justify-end">
            <button
              type="button"
              disabled={embeddingPending}
              onClick={() => void handleEmbedPending()}
              className="h-9 px-3 rounded-xl bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/40 text-amber-200 text-xs font-semibold flex items-center gap-1.5 disabled:opacity-60"
            >
              {embeddingPending ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <RefreshCw className="w-3.5 h-3.5" />
              )}
              Finish Indexing ({totalPendingVectors})
            </button>
          </div>
        )}

        {embedNotice && (
          <div className="rounded-xl bg-amber-500/10 border border-amber-500/40 px-3 py-2 text-xs text-amber-200">
            {embedNotice}
          </div>
        )}

        {listError && (
          <div className="rounded-xl bg-rose-950/60 border border-rose-800 px-3 py-2 text-xs text-rose-200">
            {listError}
          </div>
        )}

        {loadingList ? (
          <div className="rounded-xl bg-bg border border-borderSubtle p-6 flex items-center justify-center gap-2 text-sm text-slate-400">
            <Loader2 className="w-4 h-4 animate-spin" />
            Loading guidelines...
          </div>
        ) : guidelines.length === 0 ? (
          <div className="rounded-xl bg-bg border border-borderSubtle p-6 text-center text-sm text-slate-400">
            No guidelines uploaded yet. Add your first surgical guideline PDF above.
          </div>
        ) : (
          <div className="space-y-3">
            {guidelines.map((g) => (
              <article
                key={g.id}
                className="bg-bg border border-borderSubtle rounded-2xl p-4 space-y-3"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    {editingId === g.id ? (
                      <form onSubmit={(e) => void handleSaveEdit(e, g.id)} className="space-y-2">
                        <input
                          type="text"
                          value={editTitle}
                          onChange={(e) => setEditTitle(e.target.value)}
                          aria-label="Edit guideline title"
                          className="w-full h-10 px-3 rounded-xl bg-surface border border-borderSubtle text-sm text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
                        />
                        <div className="flex flex-wrap items-center gap-2">
                          <input
                            type="text"
                            list="specialty-presets"
                            value={editSpecialty}
                            onChange={(e) => setEditSpecialty(e.target.value)}
                            aria-label="Edit guideline specialty"
                            className="flex-1 min-w-[140px] h-10 px-3 rounded-xl bg-surface border border-borderSubtle text-xs text-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
                          />
                          <input
                            type="number"
                            min={1950}
                            max={2100}
                            value={editYear}
                            onChange={(e) => setEditYear(e.target.value)}
                            aria-label="Edit guideline year"
                            className="w-24 h-10 px-3 rounded-xl bg-surface border border-borderSubtle text-xs text-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
                          />
                          <button
                            type="submit"
                            disabled={savingEdit}
                            className="h-10 px-3.5 rounded-xl bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-semibold"
                          >
                            {savingEdit ? "Saving..." : "Save"}
                          </button>
                          <button
                            type="button"
                            onClick={() => setEditingId(null)}
                            className="h-10 px-3 rounded-xl bg-surface border border-borderSubtle text-slate-300 text-xs"
                          >
                            Cancel
                          </button>
                        </div>
                      </form>
                    ) : (
                      <>
                        <h3 className="text-base font-bold text-white leading-snug">{g.title}</h3>
                        <p className="text-xs text-slate-400 mt-0.5">
                          {g.specialty} • {g.year} • {g.filename}
                        </p>
                      </>
                    )}
                  </div>

                  {g.re_index_needed && (
                    <span className="shrink-0 text-[11px] font-semibold px-2.5 py-1 rounded-lg bg-amber-500/15 text-amber-300 border border-amber-500/40">
                      Re-index needed
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300">
                  <span>
                    {g.page_count} pages • {g.chunk_count} sections
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded-md border text-[11px] font-medium ${
                      g.flagged_page_count > 0
                        ? "bg-amber-500/10 border-amber-500/40 text-amber-300"
                        : "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                    }`}
                  >
                    {g.flagged_page_count} flagged {g.flagged_page_count === 1 ? "page" : "pages"}
                  </span>
                  {(g.pending_embedding_count ?? 0) > 0 && (
                    <span className="px-2 py-0.5 rounded-md bg-amber-500/10 border border-amber-500/40 text-amber-300 text-[11px] font-medium">
                      Keyword search only ({g.pending_embedding_count} pending index)
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setInspectTarget({ guideline: g })}
                      className="h-11 px-4 rounded-xl bg-surfaceElevated hover:bg-slate-700/70 border border-borderSubtle text-sky-300 font-semibold text-sm flex items-center gap-2"
                    >
                      <Eye className="w-4 h-4" aria-hidden="true" />
                      Inspect Pages &amp; Notes
                    </button>
                    {editingId !== g.id && (
                      <button
                        type="button"
                        onClick={() => startEdit(g)}
                        aria-label={`Edit metadata for ${g.title}`}
                        className="h-11 px-3.5 rounded-xl bg-surface hover:bg-surfaceElevated border border-borderSubtle text-slate-300 text-sm flex items-center gap-1.5"
                      >
                        <Pencil className="w-4 h-4" aria-hidden="true" />
                        Edit
                      </button>
                    )}
                  </div>

                  <ConfirmDeleteButton
                    itemLabel={g.title}
                    busy={deletingId === g.id}
                    onConfirm={() => handleDelete(g.id)}
                  />
                </div>
              </article>
            ))}
          </div>
        )}
      </CollapsibleSection>

      {/* Collapsible Search Diagnostics Drawer (tucked away from main Library flow) */}
      <CollapsibleSection
        open={diagnosticsOpen}
        onToggle={() => setDiagnosticsOpen((v) => !v)}
        title={
          <>
            <Search className="w-4 h-4 text-sky-400 shrink-0" aria-hidden="true" />
            <span>Search Diagnostics (BM25 + Vector + RRF)</span>
          </>
        }
        rightLabel={activeEmbeddingModel || (diagnosticsOpen ? "Hide" : "Inspect retrieval")}
      >
        <form onSubmit={handleSearch} className="space-y-2.5">
          <div className="flex flex-col sm:flex-row gap-2">
            <label htmlFor="library-diag-search" className="sr-only">
              Diagnostic retrieval query
            </label>
            <input
              id="library-diag-search"
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Test retrieval (e.g. CBD stone, Tokyo Grade II, mesh hernia)..."
              className="flex-1 h-12 px-3.5 rounded-xl bg-bg border border-borderSubtle text-slate-100 placeholder-slate-500 text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
            />
            <select
              aria-label="Filter by specialty"
              value={searchSpecialty}
              onChange={(e) => setSearchSpecialty(e.target.value)}
              className="h-12 px-3 rounded-xl bg-bg border border-borderSubtle text-slate-100 text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
            >
              <option value="all">All specialties</option>
              {availableSpecialties.map((sp) => (
                <option key={sp} value={sp}>
                  {sp}
                </option>
              ))}
            </select>
            <button
              type="submit"
              disabled={searching || !searchQuery.trim()}
              className="h-12 px-5 rounded-xl bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold text-sm shrink-0"
            >
              {searching ? "Searching..." : "Search"}
            </button>
          </div>
        </form>

        {searchError && (
          <div className="rounded-xl bg-rose-950/60 border border-rose-800 px-3 py-2 text-xs text-rose-200">
            {searchError}
          </div>
        )}

        {searchResult && (
          <div className="space-y-3 pt-1">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
              <span>
                FTS5 query:{" "}
                <code className="text-sky-300 bg-bg px-1.5 py-0.5 rounded">
                  {searchResult.sanitized_fts_query || "(empty)"}
                </code>
              </span>

              <div className="flex rounded-xl bg-bg border border-borderSubtle p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setSearchTab("fused")}
                  className={`px-2.5 py-1 rounded-lg font-medium ${
                    searchTab === "fused" ? "bg-sky-500 text-slate-950" : "text-slate-300"
                  }`}
                >
                  RRF ({searchResult.fused_hits.length})
                </button>
                <button
                  type="button"
                  onClick={() => setSearchTab("bm25")}
                  className={`px-2.5 py-1 rounded-lg font-medium ${
                    searchTab === "bm25" ? "bg-sky-500 text-slate-950" : "text-slate-300"
                  }`}
                >
                  BM25 ({searchResult.bm25_hits.length})
                </button>
                <button
                  type="button"
                  onClick={() => setSearchTab("vector")}
                  className={`px-2.5 py-1 rounded-lg font-medium ${
                    searchTab === "vector" ? "bg-sky-500 text-slate-950" : "text-slate-300"
                  }`}
                >
                  Vector ({searchResult.vector_hits.length})
                </button>
              </div>
            </div>

            {searchResult.re_index_needed_guidelines.length > 0 && (
              <div className="rounded-xl bg-amber-500/10 border border-amber-500/40 px-3 py-2 text-xs text-amber-200 flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-400" />
                <span>
                  Excluded from vector search (re-index needed):{" "}
                  {searchResult.re_index_needed_guidelines.map((g) => g.title).join(", ")}
                </span>
              </div>
            )}

            {activeHits.length === 0 ? (
              <p className="text-xs text-slate-400 py-2">No matching chunks found in this ranking.</p>
            ) : (
              <div className="space-y-2.5">
                {activeHits.map((hit, idx) => {
                  const isExpanded = Boolean(expandedHitIds[hit.chunk_id]);
                  const { excerpt, truncated } = getMatchCenteredExcerpt(hit.content, highlightTerms);
                  const displayText = isExpanded ? hit.content : excerpt;
                  const parentGuideline = guidelineById.get(hit.guideline_id);
                  return (
                    <article
                      key={`${searchTab}-${hit.chunk_id}`}
                      className="rounded-xl bg-bg border border-borderSubtle p-3 space-y-2"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="text-xs font-semibold text-white">
                          #{idx + 1} •{" "}
                          <HighlightText text={hit.guideline_title} terms={highlightTerms} />{" "}
                          <span className="text-slate-400 font-normal">
                            (p.{hit.page_number}
                            {hit.section_header ? (
                              <>
                                {" "}
                                • <HighlightText text={hit.section_header} terms={highlightTerms} />
                              </>
                            ) : (
                              ""
                            )}
                            )
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
                          <span className="px-1.5 py-0.5 rounded bg-surfaceElevated text-slate-300 border border-borderSubtle">
                            {hit.kind}
                          </span>
                          {hit.rrf_score !== null && (
                            <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-300">
                              RRF {hit.rrf_score.toFixed(4)}
                            </span>
                          )}
                          {hit.bm25_score !== null && (
                            <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300">
                              BM25 {hit.bm25_score.toFixed(3)}
                            </span>
                          )}
                          {hit.cosine_score !== null && (
                            <span className="px-1.5 py-0.5 rounded bg-violet-500/15 text-violet-300">
                              Cos {hit.cosine_score.toFixed(3)}
                            </span>
                          )}
                        </div>
                      </div>
                      <p className="text-xs text-slate-300 whitespace-pre-wrap leading-relaxed">
                        <HighlightText text={displayText} terms={highlightTerms} />
                      </p>
                      {(truncated || parentGuideline) && (
                        <div className="flex flex-wrap items-center gap-3 pt-0.5 text-[11px]">
                          {truncated && (
                            <button
                              type="button"
                              onClick={() =>
                                setExpandedHitIds((prev) => ({
                                  ...prev,
                                  [hit.chunk_id]: !prev[hit.chunk_id]
                                }))
                              }
                              className="text-sky-400 hover:text-sky-300 font-medium"
                            >
                              {isExpanded ? "Show match snippet" : "Show full chunk"}
                            </button>
                          )}
                          {parentGuideline && (
                            <button
                              type="button"
                              onClick={() =>
                                setInspectTarget({
                                  guideline: parentGuideline,
                                  initialPage: hit.page_number,
                                  highlightTerms
                                })
                              }
                              className="text-slate-400 hover:text-sky-300 font-medium inline-flex items-center gap-1"
                            >
                              <Eye className="w-3 h-3" />
                              Inspect p.{hit.page_number}
                            </button>
                          )}
                        </div>
                      )}
                    </article>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </CollapsibleSection>

      {inspectTarget && (
        <PageInspector
          guideline={inspectTarget.guideline}
          initialPage={inspectTarget.initialPage}
          highlightTerms={inspectTarget.highlightTerms}
          onClose={() => setInspectTarget(null)}
          onNoteAdded={() => {
            void loadGuidelines();
            onGuidelinesMutated?.();
          }}
        />
      )}
    </div>
  );
}
