import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  BookOpen,
  CheckCircle2,
  CheckSquare,
  ClipboardCheck,
  FlaskConical,
  Loader2,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldAlert,
  Square,
  Stethoscope
} from "lucide-react";
import {
  createSurgicalCase,
  deleteSurgicalCase,
  fetchCaseChecklist,
  fetchGuidelines,
  fetchSurgicalCases
} from "../api";
import type {
  CaseChecklistResponse,
  CasePhase,
  GuidelineSummary,
  SurgicalCaseOut,
  VerifiedCitation
} from "../types";
import { CollapsibleSection } from "./CollapsibleSection";
import { ConfirmDeleteButton } from "./ConfirmDeleteButton";
import { PageInspector } from "./PageInspector";

const SYSTEM_OPTIONS = [
  "General Surgery",
  "Emergency GS",
  "Hepatobiliary",
  "Bariatric",
  "Hernia",
  "Colorectal",
  "Upper GI",
  "Other"
];

function checksStorageKey(caseId: string, phase: CasePhase): string {
  return `surgrecall_case_checks_${caseId}_${phase}`;
}

function loadCheckedIds(caseId: string, phase: CasePhase): Set<string> {
  try {
    const raw = localStorage.getItem(checksStorageKey(caseId, phase));
    if (!raw) return new Set();
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? new Set(parsed.map(String)) : new Set();
  } catch {
    return new Set();
  }
}

export function CasesTab({
  guidelinesVersion = 0,
  onGuidelinesMutated
}: {
  guidelinesVersion?: number;
  onGuidelinesMutated?: () => void;
} = {}) {
  const [cases, setCases] = useState<SurgicalCaseOut[]>([]);
  const [guidelines, setGuidelines] = useState<GuidelineSummary[]>([]);
  const [loadingCases, setLoadingCases] = useState(true);
  const [listError, setListError] = useState<string | null>(null);
  const [deletingCaseId, setDeletingCaseId] = useState<string | null>(null);

  const [searchQuery, setSearchQuery] = useState("");
  const [systemFilter, setSystemFilter] = useState("all");

  // Add custom case form
  const [addOpen, setAddOpen] = useState(false);
  const [newTitle, setNewTitle] = useState("");
  const [newSystem, setNewSystem] = useState("General Surgery");
  const [newKeywords, setNewKeywords] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  // Active selected case & Pre-Op / Post-Op checklist state
  const [selectedCase, setSelectedCase] = useState<SurgicalCaseOut | null>(null);
  const [activePhase, setActivePhase] = useState<CasePhase | null>(null);
  const [checklist, setChecklist] = useState<CaseChecklistResponse | null>(null);
  const [loadingChecklist, setLoadingChecklist] = useState(false);
  const [checklistError, setChecklistError] = useState<string | null>(null);
  const [checkedIds, setCheckedIds] = useState<Set<string>>(new Set());

  const [citationsOpen, setCitationsOpen] = useState(false);
  const [chunksOpen, setChunksOpen] = useState(false);
  const checklistRequestIdRef = useRef(0);
  const [inspectTarget, setInspectTarget] = useState<{
    guideline: GuidelineSummary;
    page: number;
  } | null>(null);

  useEffect(() => {
    return () => {
      checklistRequestIdRef.current += 1;
    };
  }, []);

  const loadDirectory = useCallback(async () => {
    setLoadingCases(true);
    setListError(null);
    try {
      const [caseRes, gRes] = await Promise.all([fetchSurgicalCases(), fetchGuidelines()]);
      setCases(caseRes.cases);
      setGuidelines(gRes.guidelines);
    } catch (err) {
      setListError(err instanceof Error ? err.message : "Failed to load surgical cases.");
    } finally {
      setLoadingCases(false);
    }
  }, []);

  useEffect(() => {
    void loadDirectory();
  }, [loadDirectory, guidelinesVersion]);

  const systemPills = useMemo(() => {
    const present = Array.from(new Set(cases.map((c) => c.system))).sort();
    return ["all", ...present];
  }, [cases]);

  const filteredCases = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return cases.filter((c) => {
      if (systemFilter !== "all" && c.system !== systemFilter) return false;
      if (!q) return true;
      return (
        c.title.toLowerCase().includes(q) ||
        c.system.toLowerCase().includes(q) ||
        c.search_keywords.toLowerCase().includes(q)
      );
    });
  }, [cases, searchQuery, systemFilter]);

  const openChecklist = useCallback(
    async (targetCase: SurgicalCaseOut, phase: CasePhase, refresh = false) => {
      const reqId = ++checklistRequestIdRef.current;
      setSelectedCase(targetCase);
      setActivePhase(phase);
      setChecklist(null);
      setLoadingChecklist(true);
      setChecklistError(null);
      setCitationsOpen(false);
      setChunksOpen(false);
      setCheckedIds(loadCheckedIds(targetCase.id, phase));
      try {
        const res = await fetchCaseChecklist(targetCase.id, phase, refresh);
        if (reqId !== checklistRequestIdRef.current) return;
        setChecklist(res);
        // Sync cache badge cleanly on case card and detail view
        const updateCaseCacheFlags = (c: SurgicalCaseOut): SurgicalCaseOut =>
          c.id === targetCase.id
            ? {
                ...c,
                has_preop_cache: phase === "preop" ? true : c.has_preop_cache,
                has_postop_cache: phase === "postop" ? true : c.has_postop_cache,
                preop_cache_stale: phase === "preop" ? Boolean(res.cache_stale) : c.preop_cache_stale,
                postop_cache_stale: phase === "postop" ? Boolean(res.cache_stale) : c.postop_cache_stale
              }
            : c;
        setCases((prev) => prev.map(updateCaseCacheFlags));
        setSelectedCase((prev) => (prev ? updateCaseCacheFlags(prev) : prev));
      } catch (err) {
        if (reqId !== checklistRequestIdRef.current) return;
        setChecklist(null);
        setChecklistError(
          err instanceof Error ? err.message : "Failed to load guideline checklist."
        );
      } finally {
        if (reqId === checklistRequestIdRef.current) {
          setLoadingChecklist(false);
        }
      }
    },
    []
  );

  function toggleItemCheck(itemId: string) {
    if (!selectedCase || !activePhase) return;
    setCheckedIds((prev) => {
      const next = new Set(prev);
      if (next.has(itemId)) {
        next.delete(itemId);
      } else {
        next.add(itemId);
      }
      try {
        localStorage.setItem(
          checksStorageKey(selectedCase.id, activePhase),
          JSON.stringify(Array.from(next))
        );
      } catch {
        // Ignore storage quota issues.
      }
      return next;
    });
  }

  function resetChecks() {
    if (!selectedCase || !activePhase) return;
    setCheckedIds(new Set());
    try {
      localStorage.removeItem(checksStorageKey(selectedCase.id, activePhase));
    } catch {
      // Ignore storage errors.
    }
  }

  async function handleCreateCase(e: FormEvent) {
    e.preventDefault();
    if (!newTitle.trim()) return;
    setCreating(true);
    setCreateError(null);
    try {
      const created = await createSurgicalCase({
        title: newTitle.trim(),
        system: newSystem,
        search_keywords: newKeywords.trim()
      });
      setCases((prev) => [...prev, created]);
      setNewTitle("");
      setNewKeywords("");
      setAddOpen(false);
      setSelectedCase(created);
      setActivePhase(null);
      setChecklist(null);
    } catch (err) {
      setCreateError(err instanceof Error ? err.message : "Failed to create surgical case.");
    } finally {
      setCreating(false);
    }
  }

  async function handleDeleteCase(targetCase: SurgicalCaseOut) {
    setDeletingCaseId(targetCase.id);
    try {
      await deleteSurgicalCase(targetCase.id);
      setCases((prev) => prev.filter((c) => c.id !== targetCase.id));
      if (selectedCase?.id === targetCase.id) {
        setSelectedCase(null);
        setActivePhase(null);
        setChecklist(null);
      }
    } catch (err) {
      setListError(err instanceof Error ? err.message : "Could not delete surgical case.");
    } finally {
      setDeletingCaseId(null);
    }
  }

  function openCitationPage(cit: VerifiedCitation) {
    const g = guidelines.find((item) => item.id === cit.guideline_id);
    if (!g) return;
    setInspectTarget({ guideline: g, page: cit.page_number });
  }

  const citationByChunkId = useMemo(() => {
    const map = new Map<string, VerifiedCitation[]>();
    if (!checklist) return map;
    for (const cit of checklist.citations) {
      const list = map.get(cit.chunk_id) ?? [];
      list.push(cit);
      map.set(cit.chunk_id, list);
    }
    return map;
  }, [checklist]);

  if (selectedCase) {
    return (
      <div className="space-y-4">
        {/* Header Bar */}
        <section className="bg-surface border border-borderSubtle rounded-2xl p-4 space-y-3">
          <div className="flex items-start justify-between gap-3">
            <div className="space-y-1 min-w-0">
              <button
                type="button"
                onClick={() => {
                  checklistRequestIdRef.current += 1;
                  setLoadingChecklist(false);
                  setSelectedCase(null);
                  setActivePhase(null);
                  setChecklist(null);
                  setChecklistError(null);
                }}
                className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-400 hover:text-sky-300"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                All Surgical Cases
              </button>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-base sm:text-lg font-bold text-white">{selectedCase.title}</h2>
                <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
                  {selectedCase.system}
                </span>
              </div>
              {selectedCase.search_keywords && (
                <p className="text-[11px] text-slate-400 line-clamp-1">
                  Keywords: {selectedCase.search_keywords}
                </p>
              )}
            </div>

            {selectedCase.is_custom && (
              <div className="shrink-0">
                <ConfirmDeleteButton
                  compact
                  itemLabel={selectedCase.title}
                  busy={deletingCaseId === selectedCase.id}
                  onConfirm={() => handleDeleteCase(selectedCase)}
                />
              </div>
            )}
          </div>

          {/* Two Core Bedside Option Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            <button
              type="button"
              disabled={loadingChecklist}
              onClick={() => void openChecklist(selectedCase, "preop", false)}
              className={`rounded-xl p-3.5 text-left border transition flex items-start gap-3 ${
                activePhase === "preop"
                  ? "bg-sky-500/15 border-sky-400/60 text-white"
                  : "bg-bg hover:bg-surfaceElevated border-borderSubtle text-slate-200"
              }`}
            >
              <FlaskConical
                className={`w-5 h-5 shrink-0 mt-0.5 ${
                  activePhase === "preop" ? "text-sky-400" : "text-slate-400"
                }`}
              />
              <div className="min-w-0">
                <div className="text-sm font-bold flex items-center gap-2">
                  Pre-Op Labs &amp; Prep
                  {selectedCase.has_preop_cache && (
                    <span
                      className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${
                        selectedCase.preop_cache_stale
                          ? "bg-amber-500/15 text-amber-300 border-amber-500/30"
                          : "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
                      }`}
                    >
                      {selectedCase.preop_cache_stale ? "Cached · Update" : "Cached"}
                    </span>
                  )}
                </div>
                <p className="text-xs text-slate-400 mt-0.5">
                  Labs, imaging, severity grading, antibiotics &amp; pre-op checks from guidelines
                </p>
              </div>
            </button>

            <button
              type="button"
              disabled={loadingChecklist}
              onClick={() => void openChecklist(selectedCase, "postop", false)}
              className={`rounded-xl p-3.5 text-left border transition flex items-start gap-3 ${
                activePhase === "postop"
                  ? "bg-sky-500/15 border-sky-400/60 text-white"
                  : "bg-bg hover:bg-surfaceElevated border-borderSubtle text-slate-200"
              }`}
            >
              <Stethoscope
                className={`w-5 h-5 shrink-0 mt-0.5 ${
                  activePhase === "postop" ? "text-sky-400" : "text-slate-400"
                }`}
              />
              <div className="min-w-0">
                <div className="text-sm font-bold flex items-center gap-2">
                  Post-Op Checks &amp; Complications
                  {selectedCase.has_postop_cache && (
                    <span
                      className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${
                        selectedCase.postop_cache_stale
                          ? "bg-amber-500/15 text-amber-300 border-amber-500/30"
                          : "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
                      }`}
                    >
                      {selectedCase.postop_cache_stale ? "Cached · Update" : "Cached"}
                    </span>
                  )}
                </div>
                <p className="text-xs text-slate-400 mt-0.5">
                  Bedside ward checks, complications by POD &amp; return-to-theatre triggers
                </p>
              </div>
            </button>
          </div>
        </section>

        {/* Prompt if user clicked case header without choosing Pre-Op/Post-Op yet */}
        {!activePhase && !loadingChecklist && (
          <section className="bg-surface border border-borderSubtle rounded-2xl p-6 text-center space-y-2">
            <ClipboardCheck className="w-7 h-7 text-sky-400 mx-auto" />
            <p className="text-sm font-semibold text-white">
              Choose Pre-Op Labs &amp; Prep or Post-Op Checks &amp; Complications above
            </p>
            <p className="text-xs text-slate-400">
              Every item is verified strictly against your uploaded PDFs &amp; Notion Illness Scripts.
            </p>
          </section>
        )}

        {/* Loading State */}
        {loadingChecklist && (
          <section className="bg-surface border border-borderSubtle rounded-2xl p-6 flex items-center justify-center gap-3 text-sm text-slate-300">
            <Loader2 className="w-5 h-5 animate-spin text-sky-400" />
            Checking uploaded guidelines for {selectedCase.title} (
            {activePhase === "preop" ? "Pre-Op" : "Post-Op"})...
          </section>
        )}

        {/* Error */}
        {checklistError && (
          <section className="rounded-2xl bg-rose-950/60 border border-rose-500/40 p-4 text-sm text-rose-200 flex items-start gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
            <span>{checklistError}</span>
          </section>
        )}

        {/* Verified Checklist Result */}
        {checklist && !loadingChecklist && (
          <div className="space-y-4">
            {/* Verification + Cache Strip */}
            <div className="rounded-xl bg-surface border border-borderSubtle px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-3 text-xs">
                <span className="inline-flex items-center gap-1.5 font-semibold text-emerald-300">
                  <CheckCircle2 className="w-4 h-4" />
                  {checklist.verification.citations_verified}/{checklist.verification.citations_returned}{" "}
                  citations verified
                </span>
                {checklist.items_omitted_ungrounded > 0 && (
                  <span className="text-amber-300">
                    {checklist.items_omitted_ungrounded} ungrounded item(s) omitted
                  </span>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-slate-400">
                <span>
                  {checklist.cached
                    ? checklist.cache_stale
                      ? "Cached (app/library updated)"
                      : "Cached"
                    : "Freshly verified"}
                </span>
                {checkedIds.size > 0 && (
                  <button
                    type="button"
                    onClick={resetChecks}
                    className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-bg hover:bg-surfaceElevated border border-borderSubtle text-slate-300 font-sans text-xs"
                  >
                    <RotateCcw className="w-3 h-3" />
                    Reset Ticks
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => void openChecklist(selectedCase, checklist.phase, true)}
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-bg hover:bg-surfaceElevated border font-sans text-xs font-semibold ${
                    checklist.cached && checklist.cache_stale
                      ? "border-amber-500/40 text-amber-300"
                      : "border-borderSubtle text-sky-300"
                  }`}
                >
                  <RefreshCw className="w-3 h-3" />
                  Refresh
                </button>
              </div>
            </div>

            {/* Strict Guideline Gap Banner */}
            {(checklist.insufficient_evidence || checklist.missing_guidelines_note) && (
              <section
                className={`rounded-2xl p-4 border space-y-2 ${
                  checklist.insufficient_evidence
                    ? "bg-amber-950/60 border-amber-500/50 text-amber-100"
                    : "bg-slate-900/90 border-amber-500/35 text-amber-100"
                }`}
              >
                <div className="flex items-start gap-2.5">
                  <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
                  <div className="space-y-1 text-xs sm:text-sm leading-relaxed">
                    <div className="font-bold text-amber-200">
                      {checklist.insufficient_evidence
                        ? "Insufficient Guideline Evidence"
                        : "Procedure-Specific Guideline Note"}
                    </div>
                    {checklist.evidence_gap_note && <p>{checklist.evidence_gap_note}</p>}
                    {checklist.missing_guidelines_note && (
                      <p className="text-amber-200/90">
                        <span className="font-semibold">Not covered in uploaded guidelines:</span>{" "}
                        {checklist.missing_guidelines_note}
                      </p>
                    )}
                  </div>
                </div>
              </section>
            )}

            {/* Verified Sections */}
            {checklist.sections.map((section) => (
              <section
                key={section.id}
                className="bg-surface border border-borderSubtle rounded-2xl p-4 space-y-3"
              >
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <ShieldAlert className="w-4 h-4 text-sky-400" />
                  {section.title} ({section.items.length})
                </h3>

                <div className="space-y-2.5">
                  {section.items.map((item) => {
                    const checked = checkedIds.has(item.id);
                    return (
                      <div
                        key={item.id}
                        className={`rounded-xl border p-3 transition ${
                          checked
                            ? "bg-bg/50 border-emerald-500/30 opacity-75"
                            : item.critical
                              ? "bg-rose-500/5 border-rose-500/35"
                              : "bg-bg border-borderSubtle"
                        }`}
                      >
                        <div className="flex items-start gap-2.5">
                          <button
                            type="button"
                            onClick={() => toggleItemCheck(item.id)}
                            aria-label={`Toggle check: ${item.title}`}
                            className="mt-0.5 shrink-0 text-slate-400 hover:text-sky-400"
                          >
                            {checked ? (
                              <CheckSquare className="w-5 h-5 text-emerald-400" />
                            ) : (
                              <Square className="w-5 h-5" />
                            )}
                          </button>

                          <div className="min-w-0 flex-1 space-y-1.5">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span
                                className={`font-semibold text-sm ${
                                  checked ? "line-through text-slate-400" : "text-white"
                                }`}
                              >
                                {item.title}
                              </span>
                              <div className="flex flex-wrap items-center gap-1.5">
                                {item.critical && (
                                  <span className="text-[11px] font-semibold px-2 py-0.5 rounded-md border bg-rose-500/20 text-rose-200 border-rose-500/50">
                                    Red Flag / Critical
                                  </span>
                                )}
                                {item.timing_or_trigger && (
                                  <span className="text-[11px] font-mono px-2 py-0.5 rounded-md border bg-sky-500/10 text-sky-300 border-sky-500/30">
                                    {item.timing_or_trigger}
                                  </span>
                                )}
                              </div>
                            </div>

                            <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
                              {item.detail}
                            </p>

                            {/* Tappable Evidence Chips -> PageInspector */}
                            <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                              {item.evidence_chunk_ids.map((cid) => {
                                const cits = citationByChunkId.get(cid);
                                if (!cits || cits.length === 0) return null;
                                const first = cits[0];
                                const canOpen = guidelines.some((g) => g.id === first.guideline_id);
                                return (
                                  <button
                                    key={cid}
                                    type="button"
                                    disabled={!canOpen}
                                    onClick={() => openCitationPage(first)}
                                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] bg-emerald-500/10 hover:bg-emerald-500/20 border border-emerald-500/30 text-emerald-300 transition disabled:opacity-60"
                                  >
                                    <CheckCircle2 className="w-3 h-3" />
                                    {first.guideline_title} p.{first.page_number}
                                    {first.is_manual_note ? " (your note)" : ""}
                                  </button>
                                );
                              })}
                            </div>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>
            ))}

            {/* Collapsible Citations */}
            <CollapsibleSection
              open={citationsOpen}
              onToggle={() => setCitationsOpen((v) => !v)}
              title={
                <>
                  <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                  <span>Verified Guideline Citations ({checklist.citations.length})</span>
                </>
              }
            >
              {checklist.citations.length === 0 ? (
                <p className="text-xs text-slate-400">No verified citations returned.</p>
              ) : (
                checklist.citations.map((cit, idx) => {
                  const canOpen = guidelines.some((g) => g.id === cit.guideline_id);
                  return (
                    <div
                      key={`${cit.chunk_id}-${idx}`}
                      className="rounded-xl bg-bg border border-emerald-500/25 p-3 space-y-1.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <span className="font-semibold text-emerald-300">
                          {cit.guideline_title} • p.{cit.page_number}
                          {cit.section ? ` • ${cit.section}` : ""}
                        </span>
                        {canOpen && (
                          <button
                            type="button"
                            onClick={() => openCitationPage(cit)}
                            className="text-[11px] text-sky-400 hover:underline font-semibold"
                          >
                            Inspect Page {cit.page_number}
                          </button>
                        )}
                      </div>
                      <blockquote className="text-xs text-slate-300 italic border-l-2 border-emerald-500/40 pl-2.5">
                        &ldquo;{cit.exact_excerpt}&rdquo;
                      </blockquote>
                    </div>
                  );
                })
              )}
            </CollapsibleSection>

            {/* Collapsible Retrieved Source Chunks */}
            <CollapsibleSection
              open={chunksOpen}
              onToggle={() => setChunksOpen((v) => !v)}
              title={
                <>
                  <BookOpen className="w-4 h-4 text-sky-400 shrink-0" />
                  <span>Retrieved Source Chunks ({checklist.retrieved_chunks.length})</span>
                </>
              }
            >
              {checklist.retrieved_chunks.map((hit) => (
                <div
                  key={hit.chunk_id}
                  className="rounded-xl bg-bg border border-borderSubtle p-3 space-y-1.5"
                >
                  <div className="text-xs font-semibold text-sky-300">
                    {hit.guideline_title} • p.{hit.page_number}
                    {hit.section_header ? ` • ${hit.section_header}` : ""}
                  </div>
                  <p className="text-xs text-slate-300 leading-relaxed whitespace-pre-wrap">
                    {hit.content}
                  </p>
                </div>
              ))}
            </CollapsibleSection>
          </div>
        )}

        {inspectTarget && (
          <PageInspector
            guideline={inspectTarget.guideline}
            initialPage={inspectTarget.page}
            onClose={() => setInspectTarget(null)}
            onNoteAdded={() => {
              void loadDirectory();
              onGuidelinesMutated?.();
            }}
          />
        )}
      </div>
    );
  }

  // Case Directory View
  return (
    <div className="space-y-4">
      <section className="bg-surface border border-borderSubtle rounded-2xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-white flex items-center gap-2">
              <ClipboardCheck className="w-5 h-5 text-sky-400" />
              Surgical Cases &amp; Peri-Op Checklists
            </h2>
            <p className="text-xs text-slate-400">
              Select a procedure for guideline-only Pre-Op labs/prep or Post-Op complications &amp;
              bedside checks.
            </p>
          </div>

          <button
            type="button"
            onClick={() => setAddOpen((v) => !v)}
            className="h-9 px-3 rounded-xl bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/40 text-sky-300 text-xs font-semibold inline-flex items-center gap-1.5 transition"
          >
            <Plus className="w-4 h-4" />
            Add Case
          </button>
        </div>

        {/* Add Custom Case Drawer */}
        {addOpen && (
          <form
            onSubmit={handleCreateCase}
            className="rounded-xl bg-bg border border-borderSubtle p-3 space-y-2.5"
          >
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <div>
                <label htmlFor="new-case-title" className="sr-only">
                  Procedure name
                </label>
                <input
                  id="new-case-title"
                  type="text"
                  required
                  value={newTitle}
                  onChange={(e) => setNewTitle(e.target.value)}
                  placeholder="Procedure name (e.g., Splenectomy, Parathyroidectomy)"
                  className="w-full h-11 rounded-xl bg-surface border border-borderSubtle px-3 text-sm text-white placeholder:text-slate-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
                />
              </div>
              <div>
                <label htmlFor="new-case-system" className="sr-only">
                  Surgical system
                </label>
                <select
                  id="new-case-system"
                  value={newSystem}
                  onChange={(e) => setNewSystem(e.target.value)}
                  className="w-full h-11 rounded-xl bg-surface border border-borderSubtle px-3 text-sm text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
                >
                  {SYSTEM_OPTIONS.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </div>
            </div>
            <div>
              <label htmlFor="new-case-keywords" className="sr-only">
                Search keywords
              </label>
              <input
                id="new-case-keywords"
                type="text"
                value={newKeywords}
                onChange={(e) => setNewKeywords(e.target.value)}
                placeholder="Optional search keywords (auto-uses procedure name if blank)"
                className="w-full h-11 rounded-xl bg-surface border border-borderSubtle px-3 text-sm text-white placeholder:text-slate-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
              />
            </div>
            {createError && <p className="text-xs text-rose-300">{createError}</p>}
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setAddOpen(false)}
                className="h-9 px-3 rounded-xl border border-borderSubtle text-xs text-slate-300 hover:bg-surfaceElevated"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={creating || !newTitle.trim()}
                className="h-9 px-4 rounded-xl bg-sky-500 hover:bg-sky-400 text-slate-950 font-bold text-xs inline-flex items-center gap-1.5 disabled:opacity-50"
              >
                {creating && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                Save Case
              </button>
            </div>
          </form>
        )}

        {/* Search & System Filter */}
        <div className="flex flex-col sm:flex-row gap-2">
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
            <label htmlFor="cases-search" className="sr-only">
              Filter surgical procedures
            </label>
            <input
              id="cases-search"
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter surgical procedures (e.g., cholecystectomy, hernia, RYGB)..."
              className="w-full h-11 rounded-xl bg-bg border border-borderSubtle pl-9 pr-3 text-sm text-white placeholder:text-slate-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
            />
          </div>
          <label htmlFor="cases-system-filter" className="sr-only">
            Filter procedures by system
          </label>
          <select
            id="cases-system-filter"
            value={systemFilter}
            onChange={(e) => setSystemFilter(e.target.value)}
            className="h-11 px-3 rounded-xl bg-bg border border-borderSubtle text-sm text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
          >
            {systemPills.map((sys) => (
              <option key={sys} value={sys}>
                {sys === "all" ? `All systems (${cases.length})` : sys}
              </option>
            ))}
          </select>
        </div>
      </section>

      {listError && (
        <section className="rounded-xl bg-rose-950/60 border border-rose-500/40 p-3 text-xs text-rose-200">
          {listError}
        </section>
      )}

      {loadingCases ? (
        <div className="bg-surface border border-borderSubtle rounded-2xl p-6 flex items-center justify-center gap-2 text-sm text-slate-400">
          <Loader2 className="w-4 h-4 animate-spin text-sky-400" />
          Loading surgical cases...
        </div>
      ) : filteredCases.length === 0 ? (
        <div className="bg-surface border border-borderSubtle rounded-2xl p-6 text-center text-sm text-slate-400">
          No surgical cases match your filter. Click <strong>Add Case</strong> to add one.
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          {filteredCases.map((item) => (
            <article
              key={item.id}
              className="bg-surface border border-borderSubtle hover:border-sky-500/40 rounded-2xl p-4 space-y-3 transition flex flex-col justify-between"
            >
              <div className="space-y-1.5">
                <div className="flex items-start justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setSelectedCase(item);
                      setActivePhase(null);
                      setChecklist(null);
                      setChecklistError(null);
                    }}
                    className="text-left text-sm font-bold text-white hover:text-sky-300 transition"
                  >
                    {item.title}
                  </button>
                  <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700 shrink-0">
                    {item.system}
                  </span>
                </div>
                {item.is_custom && (
                  <span className="inline-block text-[10px] font-mono text-sky-300/80">
                    Custom case
                  </span>
                )}
              </div>

              <div className="grid grid-cols-2 gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => void openChecklist(item, "preop", false)}
                  className="h-11 px-2.5 rounded-xl bg-bg hover:bg-sky-500/15 border border-borderSubtle hover:border-sky-500/40 text-xs font-semibold text-slate-200 flex items-center justify-center gap-1.5 transition"
                >
                  <FlaskConical className="w-3.5 h-3.5 text-sky-400" aria-hidden="true" />
                  Pre-Op
                  {item.has_preop_cache && (
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        item.preop_cache_stale ? "bg-amber-400" : "bg-emerald-400"
                      }`}
                    />
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => void openChecklist(item, "postop", false)}
                  className="h-11 px-2.5 rounded-xl bg-bg hover:bg-sky-500/15 border border-borderSubtle hover:border-sky-500/40 text-xs font-semibold text-slate-200 flex items-center justify-center gap-1.5 transition"
                >
                  <Stethoscope className="w-3.5 h-3.5 text-amber-400" aria-hidden="true" />
                  Post-Op
                  {item.has_postop_cache && (
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        item.postop_cache_stale ? "bg-amber-400" : "bg-emerald-400"
                      }`}
                    />
                  )}
                </button>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
