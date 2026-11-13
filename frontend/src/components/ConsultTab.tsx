import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  AlertTriangle,
  BookOpen,
  BookmarkPlus,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ClipboardList,
  Loader2,
  Send,
  ShieldAlert,
  Sparkles,
  Stethoscope
} from "lucide-react";
import { createCardFromConsult, fetchGuidelines, runConsult } from "../api";
import type { ConsultResponse, GuidelineSummary, VerifiedCitation } from "../types";

const VIGNETTE_CHIPS: Array<{ label: string; insert: string }> = [
  { label: "POD #", insert: "POD #" },
  { label: "HR", insert: "HR " },
  { label: "BP", insert: "BP " },
  { label: "WBC", insert: "WBC " },
  { label: "Lactate", insert: "Lactate " },
  { label: "CT findings:", insert: "CT findings: " }
];

export function detectIdentifiableData(text: string): string[] {
  const findings: string[] = [];

  if (/\d{9,}/.test(text)) {
    findings.push("9+ consecutive digits (possible Civil ID / MRN)");
  }
  if (/\b(?:0?[1-9]|[12]\d|3[01])\/(?:0?[1-9]|1[0-2])\/\d{4}\b/.test(text)) {
    findings.push("Full calendar date (dd/mm/yyyy)");
  }
  if (/\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/.test(text)) {
    findings.push("Email address");
  }

  const phoneCandidate =
    /(?:\+|00)\d[\d\s\-()]{6,}\d|\(\d{2,4}\)\s*\d{3,4}[-\s.]?\d{3,4}|\b(?!19\d{2}-|20\d{2}-)\d{3,4}-\d{3,4}(?:-\d{3,4})?\b|\b(?:[24569]\d{3}\s+\d{4}|[24569]\d{7}|0\d{2,3}\s+\d{3,4}\s+\d{3,4})\b/;
  const phoneMatch = text.match(phoneCandidate);
  if (phoneMatch) {
    const digitCount = phoneMatch[0].replace(/\D/g, "").length;
    if (digitCount >= 7) {
      findings.push("Phone number");
    }
  }

  if (/\b(?:Mr|Mrs|Ms|mr|mrs|ms)\.?\s+[A-Za-z][A-Za-z'-]{1,}\b/.test(text)) {
    findings.push("Patient title + name (Mr/Mrs/Ms)");
  }

  return findings;
}

function tierBadgeClass(tier: string): string {
  if (tier === "Must-Rule-Out") {
    return "bg-rose-500/20 text-rose-300 border-rose-500/50";
  }
  if (tier === "High") {
    return "bg-amber-500/15 text-amber-300 border-amber-500/40";
  }
  return "bg-sky-500/15 text-sky-300 border-sky-500/40";
}

function priorityBadgeClass(priority: string): string {
  if (priority === "STAT") {
    return "bg-rose-500/20 text-rose-300 border-rose-500/50";
  }
  if (priority === "Urgent") {
    return "bg-amber-500/15 text-amber-300 border-amber-500/40";
  }
  return "bg-slate-800 text-slate-300 border-slate-700";
}

function priorityTooltip(priority: string): string {
  if (priority === "STAT") {
    return "STAT (Immediate / minutes): life-, limb-, or organ-threatening emergency or critical bedside point-of-care check";
  }
  if (priority === "Urgent") {
    return "Urgent (Within hours / acute ED): timely labs and diagnostic imaging guiding acute management";
  }
  return "Routine: non-urgent baseline, culture follow-up, or delayed check";
}

function UngroundedBadge() {
  return (
    <span className="inline-flex items-center text-[11px] font-medium px-2 py-0.5 rounded-md bg-slate-700/70 text-slate-300 border border-slate-600">
      Not in your guidelines
    </span>
  );
}

export function ConsultTab({ onCardCreated }: { onCardCreated?: () => void } = {}) {
  const [guidelines, setGuidelines] = useState<GuidelineSummary[]>([]);
  const [vignette, setVignette] = useState("");
  const [specialtyFilter, setSpecialtyFilter] = useState("all");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [piiWarnings, setPiiWarnings] = useState<string[]>([]);
  const [result, setResult] = useState<ConsultResponse | null>(null);
  const [citationsOpen, setCitationsOpen] = useState(false);
  const [chunksOpen, setChunksOpen] = useState(false);
  const [savingToTrain, setSavingToTrain] = useState(false);
  const [savedCardId, setSavedCardId] = useState<string | null>(null);
  const [saveTrainError, setSaveTrainError] = useState<string | null>(null);

  useEffect(() => {
    setSavingToTrain(false);
    setSavedCardId(null);
    setSaveTrainError(null);
  }, [result?.consult_id]);

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    void fetchGuidelines()
      .then((res) => setGuidelines(res.guidelines))
      .catch(() => {
        // Ignore; specialty filter falls back to All
      });
  }, []);

  const specialties = useMemo(() => {
    const unique = Array.from(new Set(guidelines.map((g) => g.specialty))).sort();
    return unique;
  }, [guidelines]);

  const citationsByChunkId = useMemo(() => {
    const map = new Map<string, VerifiedCitation[]>();
    if (!result) return map;
    for (const cit of result.citations) {
      const list = map.get(cit.chunk_id) ?? [];
      list.push(cit);
      map.set(cit.chunk_id, list);
    }
    return map;
  }, [result]);

  function handleInsertChip(snippet: string) {
    const el = textareaRef.current;
    setPiiWarnings([]);
    if (!el) {
      setVignette((prev) => {
        const sep = prev && !/[\s\n]$/.test(prev) ? ", " : "";
        return `${prev}${sep}${snippet}`;
      });
      return;
    }

    const start = el.selectionStart ?? vignette.length;
    const end = el.selectionEnd ?? vignette.length;
    const before = vignette.slice(0, start);
    const after = vignette.slice(end);
    const needsPrefix = before.length > 0 && !/[\s\n]$/.test(before);
    const prefix = needsPrefix ? ", " : "";
    const nextValue = `${before}${prefix}${snippet}${after}`;
    setVignette(nextValue);

    const nextCursor = start + prefix.length + snippet.length;
    requestAnimationFrame(() => {
      el.focus();
      el.setSelectionRange(nextCursor, nextCursor);
    });
  }

  async function executeConsult() {
    const trimmed = vignette.trim();
    if (!trimmed) {
      setError("Enter a clinical vignette first.");
      return;
    }

    setSubmitting(true);
    setError(null);
    setPiiWarnings([]);
    try {
      const res = await runConsult(trimmed, specialtyFilter);
      setResult(res);
      setCitationsOpen(false);
      setChunksOpen(res.insufficient_evidence);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Consult request failed.");
    } finally {
      setSubmitting(false);
    }
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = vignette.trim();
    if (!trimmed) {
      setError("Enter a clinical vignette first.");
      return;
    }
    const hits = detectIdentifiableData(trimmed);
    if (hits.length > 0) {
      setPiiWarnings(hits);
      return;
    }
    void executeConsult();
  }

  function renderEvidencePills(chunkIds: string[]) {
    if (chunkIds.length === 0) return null;
    const matched = chunkIds.flatMap((id) => citationsByChunkId.get(id) ?? []);
    if (matched.length === 0) {
      return (
        <span className="text-[11px] text-slate-400 font-mono">
          {chunkIds.length} chunk{chunkIds.length === 1 ? "" : "s"} linked
        </span>
      );
    }
    const seen = new Set<string>();
    const uniqueLabels: VerifiedCitation[] = [];
    for (const cit of matched) {
      const key = `${cit.guideline_title}-${cit.page_number}`;
      if (!seen.has(key)) {
        seen.add(key);
        uniqueLabels.push(cit);
      }
    }
    return (
      <div className="flex flex-wrap items-center gap-1.5">
        {uniqueLabels.map((cit) => (
          <button
            key={`${cit.chunk_id}-${cit.page_number}`}
            type="button"
            onClick={() => setCitationsOpen(true)}
            className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-md bg-emerald-500/10 text-emerald-300 border border-emerald-500/35 hover:bg-emerald-500/20"
          >
            <CheckCircle2 className="w-3 h-3 shrink-0" />
            <span className="truncate max-w-[180px]">{cit.guideline_title}</span>
            <span>p.{cit.page_number}</span>
          </button>
        ))}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Vignette Input Card */}
      <section className="bg-surface border border-borderSubtle rounded-2xl p-4 space-y-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-bold text-white flex items-center gap-2">
            <Stethoscope className="w-4 h-4 text-sky-400" />
            Surgical Consult
          </h2>
          <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-amber-300 bg-amber-500/10 border border-amber-500/30 px-2.5 py-1 rounded-full">
            <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
            De-identified clinical parameters only.
          </span>
        </div>

        {/* Specialty Pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setSpecialtyFilter("all")}
            className={`h-8 px-3 rounded-full text-xs font-medium border transition-colors ${
              specialtyFilter === "all"
                ? "bg-sky-500 text-slate-950 border-sky-400 font-semibold"
                : "bg-bg text-slate-300 border-borderSubtle hover:border-slate-500"
            }`}
          >
            All specialties
          </button>
          {specialties.map((spec) => (
            <button
              key={spec}
              type="button"
              onClick={() => setSpecialtyFilter(spec)}
              className={`h-8 px-3 rounded-full text-xs font-medium border transition-colors ${
                specialtyFilter === spec
                  ? "bg-sky-500 text-slate-950 border-sky-400 font-semibold"
                  : "bg-bg text-slate-300 border-borderSubtle hover:border-slate-500"
              }`}
            >
              {spec}
            </button>
          ))}
        </div>

        {/* Parameter Quick Chips */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] text-slate-400 mr-1">Insert:</span>
          {VIGNETTE_CHIPS.map((chip) => (
            <button
              key={chip.label}
              type="button"
              onClick={() => handleInsertChip(chip.insert)}
              className="h-7 px-2.5 rounded-lg bg-surfaceElevated hover:bg-slate-700/80 border border-borderSubtle text-xs text-sky-300 font-mono"
            >
              + {chip.label}
            </button>
          ))}
        </div>

        <form onSubmit={handleSubmit} className="space-y-3">
          <textarea
            ref={textareaRef}
            rows={4}
            value={vignette}
            onChange={(e) => {
              setVignette(e.target.value);
              if (piiWarnings.length > 0) setPiiWarnings([]);
            }}
            placeholder="Age decade/sex, POD #, HR, BP, WBC, Lactate, exam & imaging findings (no names, IDs, dates, phones, or emails)..."
            className="w-full rounded-xl bg-bg border border-borderSubtle px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-sky-400 leading-relaxed"
          />

          {/* Identifiable Data Warning Modal/Banner */}
          {piiWarnings.length > 0 && (
            <div
              role="alert"
              className="rounded-xl bg-amber-500/15 border border-amber-500/50 p-3.5 space-y-2.5"
            >
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="w-5 h-5 text-amber-300 shrink-0 mt-0.5" />
                <div className="space-y-1 text-xs text-amber-100">
                  <p className="font-bold text-amber-200">
                    Possible identifiable patient data detected before sending
                  </p>
                  <ul className="list-disc list-inside text-amber-200/90 space-y-0.5">
                    {piiWarnings.map((w) => (
                      <li key={w}>{w}</li>
                    ))}
                  </ul>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2 pl-7">
                <button
                  type="button"
                  onClick={() => {
                    setPiiWarnings([]);
                    textareaRef.current?.focus();
                  }}
                  className="h-9 px-3.5 rounded-xl bg-bg border border-amber-400/50 text-amber-200 text-xs font-semibold hover:bg-surfaceElevated"
                >
                  Edit
                </button>
                <button
                  type="button"
                  onClick={() => void executeConsult()}
                  disabled={submitting}
                  className="h-9 px-3.5 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold"
                >
                  Send anyway
                </button>
              </div>
            </div>
          )}

          {error && (
            <div className="rounded-xl bg-rose-500/10 border border-rose-500/40 px-3 py-2.5 text-xs text-rose-200">
              {error}
            </div>
          )}

          <div className="flex items-center justify-between gap-3">
            <span className="text-[11px] text-slate-400">
              De-identified clinical parameters only. Grounded strictly against uploaded guidelines.
            </span>
            <button
              type="submit"
              disabled={submitting || !vignette.trim()}
              className="h-11 px-5 rounded-xl bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold text-sm flex items-center gap-2 shrink-0"
            >
              {submitting ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Consulting...
                </>
              ) : (
                <>
                  <Send className="w-4 h-4" />
                  Run Consult
                </>
              )}
            </button>
          </div>
        </form>
      </section>

      {/* Consult Output */}
      {result && (
        <div className="space-y-4">
          {/* Insufficient Evidence Banner */}
          {result.insufficient_evidence && (
            <div
              role="status"
              className="rounded-2xl bg-rose-500/15 border-2 border-rose-500/50 p-4 flex items-start gap-3"
            >
              <AlertTriangle className="w-5 h-5 text-rose-300 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <h3 className="text-sm font-bold text-rose-200">
                  Insufficient Guideline Evidence
                </h3>
                <p className="text-xs sm:text-sm text-rose-100/90 leading-relaxed">
                  {result.evidence_gap_note ||
                    "Your uploaded guidelines did not provide enough verified evidence for this scenario."}
                </p>
              </div>
            </div>
          )}

          {/* Verification Summary Line */}
          <div className="bg-surface border border-borderSubtle rounded-2xl px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              {result.verification.citations_verified > 0 ? (
                <span className="inline-flex items-center gap-1.5 font-semibold text-emerald-300">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                  {result.verification.citations_verified}/{result.verification.citations_returned}{" "}
                  citations verified
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 font-semibold text-amber-300">
                  <AlertTriangle className="w-4 h-4 text-amber-400" />
                  {result.verification.citations_verified}/{result.verification.citations_returned}{" "}
                  citations verified
                </span>
              )}
              {result.verification.items_ungrounded > 0 && (
                <span className="px-2 py-0.5 rounded-md bg-slate-800 text-slate-300 border border-slate-700">
                  {result.verification.items_ungrounded} ungrounded item
                  {result.verification.items_ungrounded === 1 ? "" : "s"}
                </span>
              )}
              {result.llm_skipped && (
                <span className="px-2 py-0.5 rounded-md bg-amber-500/15 text-amber-300 border border-amber-500/35">
                  LLM skipped (retrieval floor)
                </span>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-slate-400">
              {result.active_llm_model && !result.llm_skipped && (
                <span>LLM {result.active_llm_model}</span>
              )}
              {result.best_cosine !== null && (
                <span>
                  best cosine {result.best_cosine.toFixed(3)} / floor {result.min_cosine.toFixed(2)}
                </span>
              )}
              {!result.llm_skipped && result.consult_id && (
                <button
                  type="button"
                  disabled={savingToTrain || Boolean(savedCardId)}
                  onClick={async () => {
                    setSavingToTrain(true);
                    setSaveTrainError(null);
                    try {
                      const card = await createCardFromConsult(result.consult_id);
                      setSavedCardId(card.id);
                      onCardCreated?.();
                    } catch (err) {
                      setSaveTrainError(
                        err instanceof Error ? err.message : "Failed to save card to Train."
                      );
                    } finally {
                      setSavingToTrain(false);
                    }
                  }}
                  className={
                    savedCardId
                      ? "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-emerald-500/15 border border-emerald-500/35 text-emerald-300 font-sans font-semibold text-xs"
                      : "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/35 text-sky-300 font-sans font-semibold text-xs transition disabled:opacity-60"
                  }
                >
                  {savingToTrain ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : savedCardId ? (
                    <CheckCircle2 className="w-3.5 h-3.5" />
                  ) : (
                    <BookmarkPlus className="w-3.5 h-3.5" />
                  )}
                  {savedCardId ? "Saved to Train" : savingToTrain ? "Saving..." : "Save to Train"}
                </button>
              )}
              {saveTrainError && (
                <span className="text-rose-300 font-sans text-xs">{saveTrainError}</span>
              )}
            </div>
          </div>

          {result.retrieval_warning && (
            <div className="rounded-xl bg-amber-500/10 border border-amber-500/40 px-3.5 py-2.5 text-xs text-amber-200 flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-400" />
              <span>{result.retrieval_warning}</span>
            </div>
          )}

          {result.re_index_needed_guidelines.length > 0 && (
            <div className="rounded-xl bg-amber-500/10 border border-amber-500/40 px-3.5 py-2.5 text-xs text-amber-200 flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-400" />
              <span>
                Excluded from vector search (embedding model mismatch):{" "}
                {result.re_index_needed_guidelines.map((g) => g.title).join(", ")}
              </span>
            </div>
          )}

          {/* Ranked Differential */}
          {result.ranked_differential.length > 0 && (
            <section className="bg-surface border border-borderSubtle rounded-2xl p-4 space-y-3">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <ClipboardList className="w-4 h-4 text-sky-400" />
                Ranked Differential ({result.ranked_differential.length})
              </h3>
              <div className="space-y-2.5">
                {result.ranked_differential.map((item, idx) => (
                  <article
                    key={`${item.condition}-${idx}`}
                    className="rounded-xl bg-bg border border-borderSubtle p-3 space-y-2"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="font-semibold text-sm text-white">
                        {idx + 1}. {item.condition}
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span
                          className={`text-[11px] font-semibold px-2 py-0.5 rounded-md border ${tierBadgeClass(
                            item.probability_tier
                          )}`}
                        >
                          {item.probability_tier}
                        </span>
                        {item.ungrounded && <UngroundedBadge />}
                      </div>
                    </div>
                    <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
                      {item.discriminating_features}
                    </p>
                    {renderEvidencePills(item.evidence_chunk_ids)}
                  </article>
                ))}
              </div>
            </section>
          )}

          {/* Discriminating Workup */}
          {result.discriminating_workup.length > 0 && (
            <section className="bg-surface border border-borderSubtle rounded-2xl p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <Stethoscope className="w-4 h-4 text-sky-400" />
                  Discriminating Workup ({result.discriminating_workup.length})
                </h3>
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                  <span>
                    <strong className="text-rose-300">STAT</strong> = Immediate (minutes)
                  </span>
                  <span>•</span>
                  <span>
                    <strong className="text-amber-300">Urgent</strong> = Same-ED / hours
                  </span>
                  <span>•</span>
                  <span>
                    <strong className="text-slate-300">Routine</strong> = Non-urgent
                  </span>
                </div>
              </div>
              <div className="space-y-2.5">
                {result.discriminating_workup.map((item, idx) => (
                  <article
                    key={`${item.test}-${idx}`}
                    className="rounded-xl bg-bg border border-borderSubtle p-3 space-y-2"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="font-semibold text-sm text-white">{item.test}</div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span
                          title={priorityTooltip(item.priority)}
                          className={`text-[11px] font-semibold px-2 py-0.5 rounded-md border cursor-help ${priorityBadgeClass(
                            item.priority
                          )}`}
                        >
                          {item.priority}
                        </span>
                        {item.ungrounded && <UngroundedBadge />}
                      </div>
                    </div>
                    <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
                      {item.target_finding}
                    </p>
                    {renderEvidencePills(item.evidence_chunk_ids)}
                  </article>
                ))}
              </div>
            </section>
          )}

          {/* Management Algorithm Split Box */}
          {result.management_algorithm && (
            <section className="bg-surface border border-borderSubtle rounded-2xl p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <ShieldAlert className="w-4 h-4 text-sky-400" />
                  Management Algorithm
                </h3>
                {result.management_algorithm.ungrounded && <UngroundedBadge />}
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <div className="rounded-xl bg-rose-500/10 border border-rose-500/35 p-3 space-y-1.5">
                  <div className="text-xs font-bold uppercase tracking-wide text-rose-300">
                    Unstable Patient
                  </div>
                  <p className="text-xs sm:text-sm text-slate-200 leading-relaxed">
                    {result.management_algorithm.unstable_patient}
                  </p>
                </div>

                <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/30 p-3 space-y-1.5">
                  <div className="text-xs font-bold uppercase tracking-wide text-emerald-300">
                    Stable Patient
                  </div>
                  <p className="text-xs sm:text-sm text-slate-200 leading-relaxed">
                    {result.management_algorithm.stable_patient}
                  </p>
                </div>

                <div className="rounded-xl bg-amber-500/10 border border-amber-500/35 p-3 space-y-1.5">
                  <div className="text-xs font-bold uppercase tracking-wide text-amber-300">
                    Operative Trigger
                  </div>
                  <p className="text-xs sm:text-sm text-slate-200 leading-relaxed">
                    {result.management_algorithm.operative_trigger}
                  </p>
                </div>
              </div>

              {renderEvidencePills(result.management_algorithm.evidence_chunk_ids)}
            </section>
          )}

          {/* Surgical Pearls & Pitfalls */}
          {result.surgical_pearls_and_pitfalls.length > 0 && (
            <section className="bg-surface border border-borderSubtle rounded-2xl p-4 space-y-3">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-sky-400" />
                Surgical Pearls &amp; Pitfalls
              </h3>
              <ul className="space-y-2">
                {result.surgical_pearls_and_pitfalls.map((item, idx) => (
                  <li
                    key={idx}
                    className="rounded-xl bg-bg border border-borderSubtle p-3 space-y-2"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <p className="text-xs sm:text-sm text-slate-200 leading-relaxed">
                        {item.text}
                      </p>
                      {item.ungrounded && <UngroundedBadge />}
                    </div>
                    {renderEvidencePills(item.evidence_chunk_ids)}
                  </li>
                ))}
              </ul>
            </section>
          )}

          {/* Collapsible Verified Citations */}
          <section className="bg-surface border border-borderSubtle rounded-2xl overflow-hidden">
            <button
              type="button"
              onClick={() => setCitationsOpen((v) => !v)}
              aria-expanded={citationsOpen}
              className="w-full px-4 py-3 flex items-center justify-between gap-3 text-left hover:bg-surfaceElevated/40 transition-colors"
            >
              <div className="flex items-center gap-2 text-sm font-bold text-white">
                {citationsOpen ? (
                  <ChevronDown className="w-4 h-4 text-slate-400" />
                ) : (
                  <ChevronRight className="w-4 h-4 text-slate-400" />
                )}
                <span>Verified Citations ({result.citations.length})</span>
                {result.citations.length > 0 && (
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                )}
              </div>
              <span className="text-xs text-slate-400">
                {citationsOpen ? "Hide excerpts" : "Show title, page & excerpt"}
              </span>
            </button>

            {citationsOpen && (
              <div className="px-4 pb-4 space-y-2.5 border-t border-borderSubtle pt-3">
                {result.citations.length === 0 ? (
                  <p className="text-xs text-slate-400">
                    No citations survived verification for this consult.
                  </p>
                ) : (
                  result.citations.map((cit, idx) => (
                    <article
                      key={`${cit.chunk_id}-${idx}`}
                      className="rounded-xl bg-bg border border-emerald-500/30 p-3 space-y-1.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 text-xs font-semibold text-white">
                          <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                          <span>{cit.guideline_title}</span>
                          <span className="text-sky-300">• p.{cit.page_number}</span>
                          {cit.section && (
                            <span className="text-slate-400 font-normal">• {cit.section}</span>
                          )}
                        </div>
                        {cit.is_manual_note && (
                          <span className="text-[11px] font-medium px-2 py-0.5 rounded bg-sky-500/15 text-sky-300 border border-sky-500/35">
                            (your note)
                          </span>
                        )}
                      </div>
                      <blockquote className="text-xs text-slate-200 italic border-l-2 border-emerald-500/50 pl-3 py-0.5 leading-relaxed">
                        &ldquo;{cit.exact_excerpt}&rdquo;
                      </blockquote>
                    </article>
                  ))
                )}
              </div>
            )}
          </section>

          {/* Collapsible Retrieved Chunks */}
          <section className="bg-surface border border-borderSubtle rounded-2xl overflow-hidden">
            <button
              type="button"
              onClick={() => setChunksOpen((v) => !v)}
              aria-expanded={chunksOpen}
              className="w-full px-4 py-3 flex items-center justify-between gap-3 text-left hover:bg-surfaceElevated/40 transition-colors"
            >
              <div className="flex items-center gap-2 text-sm font-bold text-white">
                {chunksOpen ? (
                  <ChevronDown className="w-4 h-4 text-slate-400" />
                ) : (
                  <ChevronRight className="w-4 h-4 text-slate-400" />
                )}
                <BookOpen className="w-4 h-4 text-sky-400" />
                <span>Retrieved Guideline Chunks ({result.retrieved_chunks.length})</span>
              </div>
              <span className="text-xs text-slate-400">
                {chunksOpen ? "Hide passages" : "Inspect retrieved passages"}
              </span>
            </button>

            {chunksOpen && (
              <div className="px-4 pb-4 space-y-2.5 border-t border-borderSubtle pt-3">
                {result.retrieved_chunks.length === 0 ? (
                  <p className="text-xs text-slate-400">No chunks were retrieved.</p>
                ) : (
                  result.retrieved_chunks.map((hit, idx) => (
                    <article
                      key={hit.chunk_id}
                      className="rounded-xl bg-bg border border-borderSubtle p-3 space-y-2"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="text-xs font-semibold text-white">
                          #{idx + 1} • {hit.guideline_title}{" "}
                          <span className="text-slate-400 font-normal">
                            (p.{hit.page_number}
                            {hit.section_header ? ` • ${hit.section_header}` : ""})
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
                          <span className="px-1.5 py-0.5 rounded bg-surfaceElevated text-slate-300 border border-borderSubtle">
                            {hit.kind === "manual_note" ? "(your note)" : hit.kind}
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
                        {hit.content}
                      </p>
                    </article>
                  ))
                )}
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
