import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  FileText,
  Image as ImageIcon,
  Layers,
  Loader2,
  PlusCircle,
  X
} from "lucide-react";
import { addManualNote, fetchPageImageUrl, fetchPageInspect } from "../api";
import type { GuidelineSummary, PageInspectResponse } from "../types";
import { HighlightText } from "./HighlightText";

interface PageInspectorProps {
  guideline: GuidelineSummary;
  initialPage?: number;
  highlightTerms?: string[];
  onClose: () => void;
  onNoteAdded: () => void;
}

const FLAG_STYLES: Record<string, string> = {
  LOW_TEXT: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  HAS_FIGURE: "bg-sky-500/15 text-sky-300 border-sky-500/40",
  POSSIBLE_TWO_COLUMN: "bg-purple-500/15 text-purple-300 border-purple-500/40"
};

const KIND_STYLES: Record<string, string> = {
  text: "bg-slate-800 text-slate-300 border-slate-700",
  table: "bg-emerald-500/15 text-emerald-300 border-emerald-500/35",
  manual_note: "bg-sky-500/15 text-sky-300 border-sky-500/40",
  figure_summary: "bg-violet-500/15 text-violet-300 border-violet-500/40"
};

export function PageInspector({
  guideline,
  initialPage,
  highlightTerms = [],
  onClose,
  onNoteAdded
}: PageInspectorProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [pageNumber, setPageNumber] = useState<number>(initialPage ?? 1);
  const [data, setData] = useState<PageInspectResponse | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<"chunks" | "raw">("chunks");
  const [mobilePane, setMobilePane] = useState<"both" | "image" | "text">("both");

  const [noteText, setNoteText] = useState("");
  const [savingNote, setSavingNote] = useState(false);
  const [noteMessage, setNoteMessage] = useState<string | null>(null);

  const flaggedPages = useMemo(
    () => guideline.report.pages.filter((p) => p.flags.length > 0),
    [guideline.report.pages]
  );

  useEffect(() => {
    let cancelled = false;
    let createdObjectUrl: string | null = null;

    async function load() {
      setLoading(true);
      setError(null);
      setNoteMessage(null);
      try {
        const [inspectRes, blobUrl] = await Promise.all([
          fetchPageInspect(guideline.id, pageNumber),
          fetchPageImageUrl(guideline.id, pageNumber)
        ]);
        if (cancelled) {
          URL.revokeObjectURL(blobUrl);
          return;
        }
        createdObjectUrl = blobUrl;
        setData(inspectRes);
        setImageUrl((prev) => {
          if (prev) URL.revokeObjectURL(prev);
          return blobUrl;
        });
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load page.");
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    void load();

    return () => {
      cancelled = true;
      if (createdObjectUrl) {
        URL.revokeObjectURL(createdObjectUrl);
      }
    };
  }, [guideline.id, pageNumber]);

  async function handleAddNote(e: FormEvent) {
    e.preventDefault();
    const trimmed = noteText.trim();
    if (!trimmed) return;
    setSavingNote(true);
    setNoteMessage(null);
    setError(null);
    try {
      const res = await addManualNote(guideline.id, pageNumber, trimmed);
      setNoteText("");
      if (res.embedded === false) {
        setNoteMessage(
          res.warning || "Note saved for BM25 keyword search (vector embedding pending)."
        );
      } else {
        setNoteMessage("Note embedded and indexed.");
      }
      const refreshed = await fetchPageInspect(guideline.id, pageNumber);
      setData(refreshed);
      onNoteAdded();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save manual note.");
    } finally {
      setSavingNote(false);
    }
  }

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || dialog.open) return;
    dialog.showModal();
    return () => {
      if (dialog.open) {
        dialog.close();
      }
    };
  }, []);

  function handleDialogClose() {
    const dialog = dialogRef.current;
    if (dialog) {
      dialog.returnValue = "";
    }
    onClose();
  }

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="page-inspector-title"
      onClose={handleDialogClose}
      className="inspector-dialog"
    >
      <div className="flex-1 min-h-0 flex flex-col safe-top safe-bottom">
      {/* Top Bar */}
      <header className="shrink-0 bg-surface border-b border-borderSubtle px-4 py-3 flex items-center justify-between gap-3">
        <div className="min-w-0">
          <h2 id="page-inspector-title" className="text-sm sm:text-base font-bold text-white truncate">
            {guideline.title}
          </h2>
          <p className="text-xs text-slate-400">
            {guideline.specialty} • {guideline.year} • Page {pageNumber} of {guideline.page_count}
          </p>
        </div>

        <button
          type="button"
          onClick={() => dialogRef.current?.close()}
          aria-label="Close inspector"
          className="h-10 w-10 rounded-xl bg-surfaceElevated border border-borderSubtle flex items-center justify-center text-slate-200 hover:text-white shrink-0"
        >
          <X className="w-5 h-5" aria-hidden="true" />
        </button>
      </header>

      {/* Navigation + Flagged Page Jump Strip */}
      <div className="shrink-0 bg-surface/60 border-b border-borderSubtle px-4 py-2.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={pageNumber <= 1}
              onClick={() => setPageNumber((p) => Math.max(1, p - 1))}
              className="h-10 px-3 rounded-xl bg-surfaceElevated border border-borderSubtle disabled:opacity-40 text-slate-100 flex items-center gap-1 text-sm font-medium"
            >
              <ChevronLeft className="w-4 h-4" />
              Prev
            </button>
            <span className="text-xs font-mono text-slate-300 px-2">
              {pageNumber} / {guideline.page_count}
            </span>
            <button
              type="button"
              disabled={pageNumber >= guideline.page_count}
              onClick={() => setPageNumber((p) => Math.min(guideline.page_count, p + 1))}
              className="h-10 px-3 rounded-xl bg-surfaceElevated border border-borderSubtle disabled:opacity-40 text-slate-100 flex items-center gap-1 text-sm font-medium"
            >
              Next
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>

          {/* Mobile quick toggle */}
          <div className="flex lg:hidden rounded-xl bg-bg border border-borderSubtle p-0.5 text-xs">
            {(["both", "image", "text"] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => setMobilePane(mode)}
                className={`px-2.5 py-1.5 rounded-lg capitalize font-medium ${
                  mobilePane === mode ? "bg-sky-500 text-slate-950" : "text-slate-300"
                }`}
              >
                {mode}
              </button>
            ))}
          </div>
        </div>

        {flaggedPages.length > 0 && (
          <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
            <span className="text-[11px] text-amber-300 flex items-center gap-1 shrink-0 mr-1">
              <AlertTriangle className="w-3.5 h-3.5" />
              Flagged:
            </span>
            {flaggedPages.map((fp) => (
              <button
                key={fp.page_number}
                type="button"
                onClick={() => setPageNumber(fp.page_number)}
                className={`px-2.5 py-1 rounded-lg text-[11px] font-medium border shrink-0 transition-colors ${
                  fp.page_number === pageNumber
                    ? "bg-amber-400 text-slate-950 border-amber-300"
                    : "bg-amber-500/10 text-amber-300 border-amber-500/30 hover:bg-amber-500/20"
                }`}
              >
                p.{fp.page_number} ({fp.flags.join(", ")})
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Main Content */}
      <div className="flex-1 overflow-y-auto p-4">
        {error && (
          <div className="mb-4 rounded-xl bg-rose-950/60 border border-rose-800 px-4 py-3 text-sm text-rose-200">
            {error}
          </div>
        )}

        <div className="max-w-7xl mx-auto grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
          {/* Rendered Page Image */}
          {mobilePane !== "text" && (
            <section className="bg-surface border border-borderSubtle rounded-2xl p-3">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-slate-300 flex items-center gap-1.5">
                  <ImageIcon className="w-4 h-4 text-sky-400" />
                  Page {pageNumber} Image (110 DPI)
                </span>
                {data?.report && (
                  <span className="text-[11px] text-slate-400">
                    {data.report.image_count} img • {Math.round(data.report.image_coverage * 100)}% cover •{" "}
                    {data.report.table_count} tbl
                  </span>
                )}
              </div>

              <div className="bg-bg rounded-xl border border-borderSubtle overflow-hidden min-h-[240px] flex items-center justify-center">
                {loading && !imageUrl ? (
                  <div className="flex items-center gap-2 text-slate-400 text-sm py-12">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Rendering page...
                  </div>
                ) : imageUrl ? (
                  <img
                    src={imageUrl}
                    alt={`Guideline page ${pageNumber}`}
                    className="w-full h-auto block bg-white"
                  />
                ) : null}
              </div>
            </section>
          )}

          {/* Extracted Text / Chunks + Add Note */}
          {mobilePane !== "image" && (
            <section className="space-y-4">
              {/* Page Report Flags & Stats */}
              {data?.report && (
                <div className="bg-surface border border-borderSubtle rounded-2xl p-3.5 space-y-2">
                  <div className="flex items-center justify-between text-xs text-slate-400">
                    <span>Extracted Characters: {data.report.char_count}</span>
                    <span>Chunks on page: {data.chunks.length}</span>
                  </div>
                  {data.report.flags.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {data.report.flags.map((flag) => (
                        <span
                          key={flag}
                          className={`text-[11px] font-semibold px-2 py-0.5 rounded-md border ${
                            FLAG_STYLES[flag] ?? "bg-slate-800 text-slate-300 border-slate-700"
                          }`}
                        >
                          {flag}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Add Manual Note Box */}
              <form
                onSubmit={handleAddNote}
                className="bg-surface border border-sky-500/30 rounded-2xl p-3.5 space-y-2.5"
              >
                <div className="flex items-center justify-between">
                  <label
                    htmlFor="manual-note-input"
                    className="text-xs font-semibold text-sky-300 flex items-center gap-1.5"
                  >
                    <PlusCircle className="w-4 h-4" />
                    Add Manual Note for Page {pageNumber}
                  </label>
                  <span className="text-[11px] text-slate-400">Flowcharts / figures</span>
                </div>
                <textarea
                  id="manual-note-input"
                  rows={3}
                  value={noteText}
                  onChange={(e) => setNoteText(e.target.value)}
                  placeholder="Type flowchart steps or figure thresholds that PDF extraction could not read..."
                  className="auto-grow w-full rounded-xl bg-bg border border-borderSubtle px-3 py-2.5 text-base sm:text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
                />
                <div className="flex items-center justify-between gap-3">
                  {noteMessage ? (
                    <span className="text-xs text-emerald-300">{noteMessage}</span>
                  ) : (
                    <span className="text-[11px] text-slate-500">
                      Saved and indexed with this page for future consults and training.
                    </span>
                  )}
                  <button
                    type="submit"
                    disabled={savingNote || !noteText.trim()}
                    className="h-10 px-4 rounded-xl bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold text-sm shrink-0"
                  >
                    {savingNote ? "Saving..." : "Save Note"}
                  </button>
                </div>
              </form>

              {/* Toggle Chunks vs Raw Extracted Text */}
              <div className="bg-surface border border-borderSubtle rounded-2xl p-3.5 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex rounded-xl bg-bg border border-borderSubtle p-0.5 text-xs">
                    <button
                      type="button"
                      onClick={() => setViewMode("chunks")}
                      className={`px-3 py-1.5 rounded-lg flex items-center gap-1.5 font-medium ${
                        viewMode === "chunks" ? "bg-surfaceElevated text-white" : "text-slate-400"
                      }`}
                    >
                      <Layers className="w-3.5 h-3.5" />
                      Chunks ({data?.chunks.length ?? 0})
                    </button>
                    <button
                      type="button"
                      onClick={() => setViewMode("raw")}
                      className={`px-3 py-1.5 rounded-lg flex items-center gap-1.5 font-medium ${
                        viewMode === "raw" ? "bg-surfaceElevated text-white" : "text-slate-400"
                      }`}
                    >
                      <FileText className="w-3.5 h-3.5" />
                      Extracted Text
                    </button>
                  </div>
                </div>

                {loading && !data ? (
                  <div className="flex items-center gap-2 text-slate-400 text-sm py-8 justify-center">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Loading extracted content...
                  </div>
                ) : viewMode === "chunks" ? (
                  data && data.chunks.length > 0 ? (
                    <div className="space-y-2.5">
                      {data.chunks.map((chunk) => (
                        <article
                          key={chunk.id}
                          className="rounded-xl bg-bg border border-borderSubtle p-3 space-y-2"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-sky-300 truncate max-w-[75%]">
                              <HighlightText
                                text={chunk.section_header || "(No section header)"}
                                terms={highlightTerms}
                              />
                            </span>
                            <span
                              className={`text-[11px] font-mono px-2 py-0.5 rounded border ${
                                KIND_STYLES[chunk.kind] ?? KIND_STYLES.text
                              }`}
                            >
                              {chunk.kind === "manual_note"
                                ? "your note"
                                : chunk.kind === "figure_summary"
                                  ? "figure"
                                  : chunk.kind}
                            </span>
                          </div>
                          <pre className="whitespace-pre-wrap font-sans text-xs sm:text-sm text-slate-200 leading-relaxed">
                            <HighlightText text={chunk.content} terms={highlightTerms} />
                          </pre>
                        </article>
                      ))}
                    </div>
                  ) : (
                    <p className="text-sm text-slate-400 py-4">
                      No chunks start on this page (text may have been empty or merged into a chunk
                      starting on a prior page — check Extracted Text).
                    </p>
                  )
                ) : (
                  <pre className="whitespace-pre-wrap font-sans text-xs sm:text-sm text-slate-200 bg-bg border border-borderSubtle rounded-xl p-3 leading-relaxed max-h-[55vh] overflow-y-auto">
                    <HighlightText
                      text={data?.text || "(No extractable text on this page)"}
                      terms={highlightTerms}
                    />
                  </pre>
                )}
              </div>
            </section>
          )}
        </div>
      </div>
      </div>
    </dialog>
  );
}
