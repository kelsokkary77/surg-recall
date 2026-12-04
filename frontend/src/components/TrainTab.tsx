import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  AlertTriangle,
  Archive,
  BookOpen,
  BrainCircuit,
  CheckCircle2,
  Eye,
  Flame,
  Layers,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Wand2,
  XCircle
} from "lucide-react";
import {
  checkTrainAnswer,
  deleteTrainCard,
  fetchGuidelines,
  fetchIllnessScripts,
  fetchTrainCardMCQ,
  fetchTrainQueue,
  fetchTrainSummary,
  generateTrainScenarios,
  mutateTrainCard,
  reviewTrainCard,
  seedTrainFromScripts,
  updateTrainCard
} from "../api";
import type {
  AnswerCheckResponse,
  CardMCQResponse,
  CardMode,
  GuidelineSummary,
  IllnessScriptItem,
  RecallCardOut,
  TrainSummaryResponse,
  VerifiedCitation
} from "../types";
import { ConfirmDeleteButton } from "./ConfirmDeleteButton";
import { PageInspector } from "./PageInspector";

type TrainSubView = "review" | "forge" | "deck";
type AnswerStyle = "mcq" | "typing";

const ANSWER_STYLE_STORAGE_KEY = "surgrecall_train_answer_style";

const MODE_LABELS: Record<CardMode, string> = {
  cold_recall: "Cold Recall",
  standard: "Standard Consult",
  trap_breaker: "Trap Breaker",
  dual_source: "Guideline vs Note",
  escalation: "2 AM Escalation",
  rapid_fire: "60s Rapid Fire",
  consult_derived: "From Consult"
};

const FORGE_MODES: Array<{ id: CardMode; label: string; desc: string }> = [
  { id: "standard", label: "Standard", desc: "Bedside diagnosis, workup & operative trigger" },
  { id: "trap_breaker", label: "Trap Breaker", desc: "Targets Personal miss, Mimics & exam traps" },
  { id: "dual_source", label: "Guideline vs Note", desc: "Society grade + personal surgical pearl" },
  { id: "escalation", label: "2 AM Escalation", desc: "2-step evolving physiology & scan twist" },
  { id: "rapid_fire", label: "Rapid Fire (Offline)", desc: "Instant zero-LLM 60s script & trap drill" }
];

const PRIORITY_STYLES: Record<string, string> = {
  "Personal miss": "bg-rose-500/20 text-rose-200 border-rose-500/50",
  Mimic: "bg-amber-500/20 text-amber-200 border-amber-500/50",
  "High-frequency": "bg-sky-500/15 text-sky-300 border-sky-500/35",
  "Long tail": "bg-slate-800 text-slate-300 border-slate-700"
};

interface TrainTabProps {
  onDueCountChange?: (dueCount: number) => void;
  guidelinesVersion?: number;
  onGuidelinesMutated?: () => void;
}

export function TrainTab({
  onDueCountChange,
  guidelinesVersion = 0,
  onGuidelinesMutated
}: TrainTabProps) {
  const [subView, setSubView] = useState<TrainSubView>("review");
  const [summary, setSummary] = useState<TrainSummaryResponse | null>(null);
  const [scripts, setScripts] = useState<IllnessScriptItem[]>([]);
  const [guidelines, setGuidelines] = useState<GuidelineSummary[]>([]);

  // Review queue state
  const [dueCards, setDueCards] = useState<RecallCardOut[]>([]);
  const [queueMatchingCount, setQueueMatchingCount] = useState(0);
  const [reviewSource, setReviewSource] = useState<string>("all");
  const [reviewSystem, setReviewSystem] = useState<string>("all");
  const [loadingQueue, setLoadingQueue] = useState(true);
  const [reviewError, setReviewError] = useState<string | null>(null);
  const [reviewNotice, setReviewNotice] = useState<string | null>(null);
  const [showVariant, setShowVariant] = useState(true);
  const [step2Revealed, setStep2Revealed] = useState(false);
  const [answerRevealed, setAnswerRevealed] = useState(false);
  const [userAnswer, setUserAnswer] = useState("");
  const [checkingAnswer, setCheckingAnswer] = useState(false);
  const [answerFeedback, setAnswerFeedback] = useState<AnswerCheckResponse | null>(null);
  const [answerStyle, setAnswerStyle] = useState<AnswerStyle>(() => {
    try {
      return localStorage.getItem(ANSWER_STYLE_STORAGE_KEY) === "typing" ? "typing" : "mcq";
    } catch {
      return "mcq";
    }
  });
  const [mcqData, setMcqData] = useState<CardMCQResponse | null>(null);
  const [loadingMcq, setLoadingMcq] = useState(false);
  const [mcqError, setMcqError] = useState<string | null>(null);
  const [selectedMcqIndex, setSelectedMcqIndex] = useState<number | null>(null);
  const mcqRequestIdRef = useRef(0);
  const loadedMcqKeyRef = useRef<string>("");
  const [submittingRating, setSubmittingRating] = useState(false);
  const [mutatingId, setMutatingId] = useState<string | null>(null);
  const autoMutatedKeysRef = useRef<Set<string>>(new Set());
  const autoMutationSettledRef = useRef<Set<string>>(new Set());
  const reviewRequestIdRef = useRef(0);

  // Forge state
  const [forgeTargetType, setForgeTargetType] = useState<"auto" | "script" | "guideline" | "system">("auto");
  const [forgeScriptId, setForgeScriptId] = useState<string>("");
  const [forgeGuidelineId, setForgeGuidelineId] = useState<string>("");
  const [forgeSystem, setForgeSystem] = useState<string>("Bariatric");
  const [forgeMode, setForgeMode] = useState<CardMode>("trap_breaker");
  const [forgeCount, setForgeCount] = useState<number>(3);
  const [forging, setForging] = useState(false);
  const [seeding, setSeeding] = useState(false);
  const [forgeError, setForgeError] = useState<string | null>(null);
  const [forgeResultMsg, setForgeResultMsg] = useState<string | null>(null);

  // Deck view state
  const [deckFilter, setDeckFilter] = useState<"all" | "due" | "draft" | "archived">("all");
  const [deckSystem, setDeckSystem] = useState<string>("all");
  const [deckSource, setDeckSource] = useState<string>("all");
  const [deckCards, setDeckCards] = useState<RecallCardOut[]>([]);
  const [loadingDeck, setLoadingDeck] = useState(false);
  const [deckError, setDeckError] = useState<string | null>(null);
  const [deckBusyId, setDeckBusyId] = useState<string | null>(null);
  const deckRequestIdRef = useRef(0);

  // Source PDF PageInspector modal
  const [inspectTarget, setInspectTarget] = useState<{
    guideline: GuidelineSummary;
    page: number;
  } | null>(null);

  const availableSystems = useMemo(() => {
    const s = new Set<string>(scripts.map((item) => item.system));
    guidelines.forEach((g) => s.add(g.specialty));
    return Array.from(s).sort();
  }, [scripts, guidelines]);

  const pdfGuidelines = useMemo(
    () => guidelines.filter((g) => g.filename !== "notion-illness-scripts.pdf"),
    [guidelines]
  );

  const sourceOptions = useMemo(
    () => (
      <>
        <option value="all">All sources</option>
        <option value="notion">Notion Illness Scripts</option>
        <option value="guideline">All PDF Guidelines</option>
        <option value="consult">From Consult</option>
        {pdfGuidelines.length > 0 && (
          <optgroup label="Specific PDF Guideline">
            {pdfGuidelines.map((g) => (
              <option key={g.id} value={`guideline:${g.id}`}>
                {g.title}
              </option>
            ))}
          </optgroup>
        )}
      </>
    ),
    [pdfGuidelines]
  );

  const loadMetaAndSummary = useCallback(async () => {
    try {
      const [sumRes, scRes, gRes] = await Promise.all([
        fetchTrainSummary(),
        fetchIllnessScripts().catch(() => ({ count: 0, scripts: [] })),
        fetchGuidelines().catch(() => ({ embedding_model: "", guidelines: [] }))
      ]);
      setSummary(sumRes);
      onDueCountChange?.(sumRes.due_count);
      setScripts(scRes.scripts);
      if (!forgeScriptId && scRes.scripts.length > 0) {
        setForgeScriptId(scRes.scripts[0].id);
      }
      setGuidelines(gRes.guidelines);
      if (!forgeGuidelineId && gRes.guidelines.length > 0) {
        setForgeGuidelineId(gRes.guidelines[0].id);
      }
    } catch {
      // ignore metadata background errors
    }
  }, [forgeGuidelineId, forgeScriptId, onDueCountChange]);

  const loadDueQueue = useCallback(async () => {
    const reqId = ++reviewRequestIdRef.current;
    setLoadingQueue(true);
    setReviewError(null);
    try {
      const res = await fetchTrainQueue({
        filterMode: "due",
        system: reviewSystem,
        source: reviewSource,
        randomize: true,
        limit: 50
      });
      if (reqId !== reviewRequestIdRef.current) return;
      setDueCards(res.cards);
      setQueueMatchingCount(res.total_matching);
      onDueCountChange?.(res.due_count);
    } catch (err) {
      if (reqId !== reviewRequestIdRef.current) return;
      setReviewError(err instanceof Error ? err.message : "Failed to load due recall queue.");
    } finally {
      if (reqId === reviewRequestIdRef.current) {
        setLoadingQueue(false);
      }
    }
  }, [onDueCountChange, reviewSource, reviewSystem]);

  const loadDeck = useCallback(async () => {
    const reqId = ++deckRequestIdRef.current;
    setLoadingDeck(true);
    setDeckError(null);
    try {
      const res = await fetchTrainQueue({
        filterMode: deckFilter,
        system: deckSystem,
        source: deckSource,
        limit: 100
      });
      if (reqId !== deckRequestIdRef.current) return;
      setDeckCards(res.cards);
    } catch (err) {
      if (reqId !== deckRequestIdRef.current) return;
      setDeckError(err instanceof Error ? err.message : "Failed to load recall deck.");
    } finally {
      if (reqId === deckRequestIdRef.current) {
        setLoadingDeck(false);
      }
    }
  }, [deckFilter, deckSystem, deckSource]);

  useEffect(() => {
    void loadMetaAndSummary();
  }, [loadMetaAndSummary, guidelinesVersion]);

  useEffect(() => {
    void loadDueQueue();
  }, [loadDueQueue]);

  useEffect(() => {
    if (subView === "deck") {
      void loadDeck();
    }
  }, [subView, loadDeck]);

  const activeCard = dueCards[0] ?? null;

  const resetCardUiState = useCallback(() => {
    setShowVariant(true);
    setStep2Revealed(false);
    setAnswerRevealed(false);
    setUserAnswer("");
    setAnswerFeedback(null);
    setMcqData(null);
    setMcqError(null);
    setSelectedMcqIndex(null);
    loadedMcqKeyRef.current = "";
    ++mcqRequestIdRef.current;
  }, []);

  function changeAnswerStyle(nextStyle: AnswerStyle) {
    setAnswerStyle(nextStyle);
    try {
      localStorage.setItem(ANSWER_STYLE_STORAGE_KEY, nextStyle);
    } catch {
      // ignore storage quota / private mode issues
    }
  }

  const loadCardMcq = useCallback(
    async (cardId: string, useVariant: boolean, forceRefresh = false) => {
      const reqId = ++mcqRequestIdRef.current;
      setLoadingMcq(true);
      setMcqError(null);
      setSelectedMcqIndex(null);
      if (forceRefresh) {
        setMcqData(null);
      }
      try {
        const res = await fetchTrainCardMCQ(cardId, { useVariant, forceRefresh });
        if (reqId !== mcqRequestIdRef.current) return;
        setMcqData(res);
      } catch (err) {
        if (reqId !== mcqRequestIdRef.current) return;
        setMcqError(err instanceof Error ? err.message : "Could not load MCQ options.");
      } finally {
        if (reqId === mcqRequestIdRef.current) {
          setLoadingMcq(false);
        }
      }
    },
    []
  );

  function handleSelectMcqOption(idx: number) {
    if (!mcqData || selectedMcqIndex !== null) return;
    setSelectedMcqIndex(idx);
    setStep2Revealed(true);
    setAnswerRevealed(true);
  }

  // Automatic repeat-review mutation on review #2+ when online
  useEffect(() => {
    if (!activeCard) return;
    if (!activeCard.needs_auto_mutation) return;
    if (typeof navigator !== "undefined" && !navigator.onLine) return;

    const mutationKey = `${activeCard.id}:${activeCard.fsrs_state.reps}`;
    if (autoMutatedKeysRef.current.has(mutationKey)) return;
    autoMutatedKeysRef.current.add(mutationKey);

    let cancelled = false;
    setMutatingId(activeCard.id);
    void mutateTrainCard(activeCard.id)
      .then((updated) => {
        if (cancelled) return;
        setDueCards((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
        setShowVariant(true);
        loadedMcqKeyRef.current = "";
      })
      .catch(() => {
        // Fallback silently to base scenario when offline or verification rejects mutation
      })
      .finally(() => {
        autoMutationSettledRef.current.add(mutationKey);
        if (!cancelled) setMutatingId(null);
      });

    return () => {
      cancelled = true;
    };
  }, [activeCard]);

  // Auto-load MCQ choices for the settled active card when in MCQ mode
  useEffect(() => {
    if (subView !== "review" || answerStyle !== "mcq" || !activeCard) return;
    if (mutatingId === activeCard.id) return;
    const mutationKey = `${activeCard.id}:${activeCard.fsrs_state.reps}`;
    const waitingOnAutoMutate =
      activeCard.needs_auto_mutation &&
      (typeof navigator === "undefined" || navigator.onLine) &&
      !autoMutationSettledRef.current.has(mutationKey);
    if (waitingOnAutoMutate) return;

    const useVariant = Boolean(showVariant && activeCard.active_variant);
    const variantStamp = useVariant ? activeCard.active_variant?.updated_at ?? "var" : "base";
    const key = `${activeCard.id}:${variantStamp}`;
    if (loadedMcqKeyRef.current === key) return;
    loadedMcqKeyRef.current = key;
    void loadCardMcq(activeCard.id, useVariant, false);
  }, [activeCard, answerStyle, loadCardMcq, mutatingId, showVariant, subView]);

  async function handleManualMutate(cardId: string) {
    setMutatingId(cardId);
    setReviewError(null);
    try {
      const updated = await mutateTrainCard(cardId);
      setDueCards((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
      setDeckCards((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
      setShowVariant(true);
      setStep2Revealed(false);
      setAnswerRevealed(false);
      setAnswerFeedback(null);
      setSelectedMcqIndex(null);
      setMcqData(null);
      setMcqError(null);
      loadedMcqKeyRef.current = "";
    } catch (err) {
      setReviewError(err instanceof Error ? err.message : "Could not mutate scenario.");
    } finally {
      setMutatingId(null);
    }
  }

  async function handleCheckAnswer() {
    if (!activeCard || !userAnswer.trim()) return;
    setCheckingAnswer(true);
    setReviewError(null);
    try {
      const fb = await checkTrainAnswer(
        activeCard.id,
        userAnswer.trim(),
        Boolean(showVariant && activeCard.active_variant)
      );
      setAnswerFeedback(fb);
    } catch (err) {
      setReviewError(err instanceof Error ? err.message : "Answer check failed.");
    } finally {
      setCheckingAnswer(false);
    }
  }

  const handleRateCard = useCallback(
    async (rating: 1 | 2 | 3 | 4) => {
      if (!activeCard || submittingRating) return;
      setSubmittingRating(true);
      setReviewError(null);
      setReviewNotice(null);
      const usingVariant = Boolean(showVariant && activeCard.active_variant);
      const selectedMcq =
        mcqData && selectedMcqIndex !== null ? mcqData.options[selectedMcqIndex] : null;
      const recordedResponse =
        userAnswer.trim() ||
        (selectedMcq
          ? `MCQ (${selectedMcq.is_correct ? "Correct" : "Incorrect"}): ${selectedMcq.text}`
          : undefined);
      try {
        const res = await reviewTrainCard(activeCard.id, {
          rating,
          response_text: recordedResponse,
          card_mutated: usingVariant
        });
        setReviewNotice(
          `Scheduled next review in ${res.interval_label}${
            res.script_times_tested !== null ? ` • Script tested ${res.script_times_tested}×` : ""
          }`
        );
        resetCardUiState();
        await Promise.all([loadDueQueue(), loadMetaAndSummary()]);
      } catch (err) {
        setReviewError(err instanceof Error ? err.message : "Failed to save rating.");
      } finally {
        setSubmittingRating(false);
      }
    },
    [
      activeCard,
      loadDueQueue,
      loadMetaAndSummary,
      mcqData,
      resetCardUiState,
      selectedMcqIndex,
      showVariant,
      submittingRating,
      userAnswer
    ]
  );

  useEffect(() => {
    if (subView !== "review" || !answerRevealed || !activeCard || submittingRating) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (event.key === "1" || event.key === "2" || event.key === "3" || event.key === "4") {
        event.preventDefault();
        void handleRateCard(Number(event.key) as 1 | 2 | 3 | 4);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeCard, answerRevealed, handleRateCard, subView, submittingRating]);

  async function handleSeedFromScripts() {
    setSeeding(true);
    setForgeError(null);
    setForgeResultMsg(null);
    setReviewError(null);
    try {
      const res = await seedTrainFromScripts();
      setForgeResultMsg(
        `Seeded ${res.created_count} Cold-Recall cards from your Notion Illness Scripts (${res.skipped_existing} already in deck).`
      );
      await Promise.all([loadMetaAndSummary(), loadDueQueue()]);
      if (res.created_count > 0) {
        setSubView("review");
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to seed Notion prompts.";
      setForgeError(msg);
      setReviewError(msg);
    } finally {
      setSeeding(false);
    }
  }

  async function handleForgeSubmit(e: FormEvent) {
    e.preventDefault();
    setForging(true);
    setForgeError(null);
    setForgeResultMsg(null);
    try {
      const payload = {
        script_id: forgeTargetType === "script" ? forgeScriptId : null,
        guideline_id: forgeTargetType === "guideline" ? forgeGuidelineId : null,
        system: forgeTargetType === "system" ? forgeSystem : null,
        mode: forgeMode,
        count: forgeCount,
        auto_approve_if_grounded: true
      };
      const res = await generateTrainScenarios(payload);
      setForgeResultMsg(
        `Forged ${res.created_count} scenarios (${res.auto_approved_count} auto-approved & due now${
          res.draft_count > 0 ? `, ${res.draft_count} ungrounded Drafts` : ""
        }).${res.warning ? ` ${res.warning}` : ""}`
      );
      await Promise.all([loadMetaAndSummary(), loadDueQueue()]);
    } catch (err) {
      setForgeError(err instanceof Error ? err.message : "Scenario generation failed.");
    } finally {
      setForging(false);
    }
  }

  function handleOpenCitationPage(cit: VerifiedCitation) {
    const match = guidelines.find((g) => g.id === cit.guideline_id);
    if (match) {
      setInspectTarget({ guideline: match, page: cit.page_number });
    }
  }

  async function handleDeckStatusChange(cardId: string, status: "approved" | "archived") {
    setDeckBusyId(cardId);
    setDeckError(null);
    try {
      await updateTrainCard(cardId, { status });
      await Promise.all([loadDeck(), loadDueQueue(), loadMetaAndSummary()]);
    } catch (err) {
      setDeckError(err instanceof Error ? err.message : "Failed to update card status.");
    } finally {
      setDeckBusyId(null);
    }
  }

  async function handleDeckDelete(cardId: string) {
    setDeckBusyId(cardId);
    setDeckError(null);
    try {
      await deleteTrainCard(cardId);
      await Promise.all([loadDeck(), loadDueQueue(), loadMetaAndSummary()]);
    } catch (err) {
      setDeckError(err instanceof Error ? err.message : "Failed to delete card.");
    } finally {
      setDeckBusyId(null);
    }
  }

  // Active display fields for Review card
  const usingVariant = Boolean(showVariant && activeCard?.active_variant);
  const displayScenario = activeCard
    ? usingVariant
      ? activeCard.active_variant!.scenario
      : activeCard.base_scenario
    : "";
  const displayPrompt = activeCard
    ? usingVariant
      ? activeCard.active_variant!.prompt_question
      : activeCard.prompt_question
    : "";
  const displayStep2 = activeCard
    ? usingVariant && activeCard.active_variant?.escalation_step2
      ? activeCard.active_variant.escalation_step2
      : activeCard.escalation_step2
    : null;
  const displayCitations: VerifiedCitation[] = activeCard
    ? usingVariant && (activeCard.active_variant?.citations.length ?? 0) > 0
      ? activeCard.active_variant!.citations
      : activeCard.citations
    : [];

  return (
    <div className="space-y-4">
      {/* Compact Stats + Sub-view Switcher */}
      <section className="bg-surface border border-borderSubtle rounded-2xl p-3.5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <BrainCircuit className="w-4 h-4 text-sky-400" />
            <h2 className="text-sm font-bold text-white">Active Recall &amp; Scenarios</h2>
          </div>
          {summary && (
            <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
              <span className="px-2 py-0.5 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/35 font-semibold">
                Due: {summary.due_count}
              </span>
              {summary.personal_miss_due > 0 && (
                <span className="px-2 py-0.5 rounded-full bg-rose-500/15 text-rose-200 border border-rose-500/40 font-semibold">
                  {summary.personal_miss_due} Priority / Mimic
                </span>
              )}
              <span className="px-2 py-0.5 rounded-full bg-bg border border-borderSubtle text-slate-300">
                {summary.total_reviews} reviews
              </span>
            </div>
          )}
        </div>

        <div className="grid grid-cols-3 gap-2">
          <button
            type="button"
            onClick={() => setSubView("review")}
            className={`h-10 rounded-xl text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors ${
              subView === "review"
                ? "bg-sky-500 text-slate-950"
                : "bg-bg border border-borderSubtle text-slate-300 hover:border-slate-500"
            }`}
          >
            <Flame className="w-3.5 h-3.5" />
            Review ({summary?.due_count ?? dueCards.length})
          </button>
          <button
            type="button"
            onClick={() => setSubView("forge")}
            className={`h-10 rounded-xl text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors ${
              subView === "forge"
                ? "bg-sky-500 text-slate-950"
                : "bg-bg border border-borderSubtle text-slate-300 hover:border-slate-500"
            }`}
          >
            <Wand2 className="w-3.5 h-3.5" />
            Forge Cases
          </button>
          <button
            type="button"
            onClick={() => setSubView("deck")}
            className={`h-10 rounded-xl text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors ${
              subView === "deck"
                ? "bg-sky-500 text-slate-950"
                : "bg-bg border border-borderSubtle text-slate-300 hover:border-slate-500"
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            Deck ({summary ? summary.approved_count + summary.draft_count : 0})
          </button>
        </div>
      </section>

      {/* SUB-VIEW 1: REVIEW SESSION */}
      {subView === "review" && (
        <div className="space-y-3">
          <div className="bg-surface border border-borderSubtle rounded-2xl p-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 min-w-0 flex-1">
              <select
                aria-label="Filter review queue by source"
                value={reviewSource}
                onChange={(e) => {
                  resetCardUiState();
                  setReviewSource(e.target.value);
                }}
                className="h-8 max-w-full sm:max-w-[240px] px-2.5 rounded-lg bg-bg border border-borderSubtle text-xs text-slate-200 truncate"
              >
                {sourceOptions}
              </select>
              <select
                aria-label="Filter review queue by system"
                value={reviewSystem}
                onChange={(e) => {
                  resetCardUiState();
                  setReviewSystem(e.target.value);
                }}
                className="h-8 px-2.5 rounded-lg bg-bg border border-borderSubtle text-xs text-slate-200"
              >
                <option value="all">All systems</option>
                {availableSystems.map((sys) => (
                  <option key={sys} value={sys}>
                    {sys}
                  </option>
                ))}
              </select>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <div
                role="group"
                aria-label="Recall answer mode"
                className="inline-flex rounded-lg bg-bg border border-borderSubtle p-0.5"
              >
                <button
                  type="button"
                  onClick={() => changeAnswerStyle("mcq")}
                  className={`h-7 px-2.5 rounded-md text-[11px] font-semibold transition-colors ${
                    answerStyle === "mcq"
                      ? "bg-sky-500 text-slate-950"
                      : "text-slate-300 hover:text-white"
                  }`}
                >
                  MCQ
                </button>
                <button
                  type="button"
                  onClick={() => changeAnswerStyle("typing")}
                  className={`h-7 px-2.5 rounded-md text-[11px] font-semibold transition-colors ${
                    answerStyle === "typing"
                      ? "bg-sky-500 text-slate-950"
                      : "text-slate-300 hover:text-white"
                  }`}
                >
                  Type
                </button>
              </div>
              <span className="text-[11px] text-slate-400">
                {queueMatchingCount} due{reviewSource !== "all" || reviewSystem !== "all" ? " (filtered)" : ""}
              </span>
              <button
                type="button"
                disabled={loadingQueue}
                onClick={() => {
                  resetCardUiState();
                  void loadDueQueue();
                }}
                className="h-9 px-2.5 rounded-lg bg-bg hover:bg-surfaceElevated border border-borderSubtle text-xs font-semibold text-slate-200 flex items-center gap-1.5 disabled:opacity-60"
                aria-label="Shuffle next due card"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${loadingQueue ? "animate-spin" : ""}`} />
                Shuffle
              </button>
            </div>
          </div>

          {reviewNotice && (
            <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/35 px-3.5 py-2 text-xs text-emerald-200 flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
              <span>{reviewNotice}</span>
            </div>
          )}
          {reviewError && (
            <div className="rounded-xl bg-rose-950/60 border border-rose-800 px-3.5 py-2.5 text-xs text-rose-200 flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
              <span>{reviewError}</span>
            </div>
          )}

          {loadingQueue ? (
            <div className="bg-surface border border-borderSubtle rounded-2xl p-8 flex items-center justify-center gap-2 text-sm text-slate-400">
              <Loader2 className="w-4 h-4 animate-spin" />
              Loading due scenarios...
            </div>
          ) : !activeCard ? (
            <section className="bg-surface border border-borderSubtle rounded-2xl p-6 text-center space-y-4">
              <div className="space-y-1">
                <h3 className="text-base font-bold text-white">
                  {reviewSource !== "all" || reviewSystem !== "all"
                    ? "No due cards match this filter"
                    : "No cards due right now"}
                </h3>
                <p className="text-xs sm:text-sm text-slate-400">
                  {reviewSource !== "all" || reviewSystem !== "all"
                    ? "Reset the source or system filter, or forge new scenarios from that source."
                    : summary && summary.approved_count > 0
                      ? `All ${summary.approved_count} approved cards are caught up. Generate fresh scenarios or drill offline Rapid Fire.`
                      : "Seed your 18 Notion Illness Scripts or forge guideline-grounded scenarios to start."}
                </p>
              </div>
              <div className="flex flex-wrap items-center justify-center gap-2.5">
                {(reviewSource !== "all" || reviewSystem !== "all") && (
                  <button
                    type="button"
                    onClick={() => {
                      resetCardUiState();
                      setReviewSource("all");
                      setReviewSystem("all");
                    }}
                    className="h-11 px-4 rounded-xl bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-sm flex items-center gap-2"
                  >
                    Show All Sources
                  </button>
                )}
                {scripts.length > 0 && reviewSource === "all" && reviewSystem === "all" && (
                  <button
                    type="button"
                    disabled={seeding}
                    onClick={() => void handleSeedFromScripts()}
                    className="h-11 px-4 rounded-xl bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-sm flex items-center gap-2 disabled:opacity-60"
                  >
                    {seeding ? (
                      <Loader2 className="w-4 h-4 animate-spin" />
                    ) : (
                      <BookOpen className="w-4 h-4" />
                    )}
                    Seed Notion Cold-Recall Prompts
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setSubView("forge")}
                  className="h-11 px-4 rounded-xl bg-bg hover:bg-surfaceElevated border border-borderSubtle text-sky-300 font-semibold text-sm flex items-center gap-2"
                >
                  <Wand2 className="w-4 h-4" />
                  Forge New Scenarios
                </button>
              </div>
            </section>
          ) : (
            <article className="bg-surface border border-borderSubtle rounded-2xl p-4 sm:p-5 space-y-4">
              {/* Card Meta Bar */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                  <span className="px-2 py-0.5 rounded-md bg-bg border border-borderSubtle text-slate-200 font-semibold">
                    {activeCard.specialty}
                  </span>
                  <span className="px-2 py-0.5 rounded-md bg-sky-500/15 border border-sky-500/35 text-sky-300 font-medium">
                    {MODE_LABELS[activeCard.card_mode]}
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded-md border font-medium ${
                      PRIORITY_STYLES[activeCard.priority_tag] ?? PRIORITY_STYLES["High-frequency"]
                    }`}
                  >
                    {activeCard.priority_tag}
                  </span>
                  {activeCard.mutation_count > 0 && activeCard.active_variant && (
                    <span className="px-2 py-0.5 rounded-md bg-violet-500/15 border border-violet-500/35 text-violet-300 font-medium">
                      Mutated ×{activeCard.mutation_count}
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-1.5">
                  {activeCard.active_variant && (
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedMcqIndex(null);
                        setAnswerRevealed(false);
                        setStep2Revealed(false);
                        setShowVariant((v) => !v);
                      }}
                      className="h-8 px-2.5 rounded-lg bg-bg border border-borderSubtle text-[11px] text-slate-300 hover:text-white"
                    >
                      {showVariant ? "View Base Case" : "View Variant"}
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={mutatingId === activeCard.id}
                    onClick={() => void handleManualMutate(activeCard.id)}
                    aria-label="Mutate Case: generate a fresh clinical twist using the same guideline rules"
                    className="h-9 px-2.5 rounded-lg bg-bg hover:bg-surfaceElevated border border-borderSubtle text-[11px] font-semibold text-violet-300 flex items-center gap-1 disabled:opacity-60"
                  >
                    {mutatingId === activeCard.id ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <RefreshCw className="w-3.5 h-3.5" />
                    )}
                    Mutate Case
                  </button>
                </div>
              </div>

              {mutatingId === activeCard.id && (
                <div className="rounded-xl bg-violet-500/10 border border-violet-500/30 px-3 py-1.5 text-[11px] text-violet-200 flex items-center gap-2">
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-violet-300" />
                  Adapting surface clinical parameters for repeat recall...
                </div>
              )}

              {usingVariant && activeCard.active_variant?.key_mutation && (
                <div className="rounded-xl bg-violet-500/10 border border-violet-500/30 px-3 py-1.5 text-[11px] text-violet-200">
                  <strong>Case Twist:</strong> {activeCard.active_variant.key_mutation}
                </div>
              )}

              {/* Scenario Stem */}
              <div className="rounded-xl bg-bg border border-borderSubtle p-4 space-y-2.5">
                <p className="text-sm sm:text-base text-slate-100 leading-relaxed whitespace-pre-wrap">
                  {displayScenario}
                </p>
                <div className="pt-2 border-t border-borderSubtle/70">
                  <p className="text-sm font-semibold text-sky-300 leading-snug">
                    {displayPrompt}
                  </p>
                </div>
              </div>

              {/* Step 2 Escalation Box when unlocked */}
              {displayStep2 && step2Revealed && (
                <div className="rounded-xl bg-amber-500/10 border border-amber-500/40 p-3.5 space-y-1.5">
                  <div className="text-xs font-bold uppercase tracking-wider text-amber-300">
                    2 AM Update / New Investigation
                  </div>
                  <p className="text-sm text-amber-100 leading-relaxed">{displayStep2.finding}</p>
                  <p className="text-sm font-semibold text-white">{displayStep2.question}</p>
                </div>
              )}

              {/* MCQ Choices OR Optional Recall Scratchpad & AI Check */}
              {answerStyle === "mcq" ? (
                <div className="space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                    <span>
                      {selectedMcqIndex !== null ? (
                        mcqData?.options[selectedMcqIndex]?.is_correct ? (
                          <strong className="text-emerald-300">Correct choice</strong>
                        ) : (
                          <strong className="text-rose-300">Incorrect choice — review rule below</strong>
                        )
                      ) : (
                        "Choose the single best clinical option:"
                      )}
                      {mcqData?.source === "deck_fallback" && (
                        <span className="ml-1.5 text-amber-300">(Offline deck distractors)</span>
                      )}
                    </span>
                    <button
                      type="button"
                      disabled={loadingMcq}
                      onClick={() => {
                        loadedMcqKeyRef.current = "";
                        void loadCardMcq(activeCard.id, usingVariant, true);
                      }}
                      className="text-slate-300 hover:text-sky-300 underline disabled:opacity-50"
                    >
                      New options
                    </button>
                  </div>

                  {loadingMcq ? (
                    <div className="rounded-xl bg-bg border border-borderSubtle p-4 flex items-center justify-center gap-2 text-xs text-slate-300">
                      <Loader2 className="w-4 h-4 animate-spin text-sky-400" />
                      Building surgical MCQ options...
                    </div>
                  ) : mcqError ? (
                    <div className="rounded-xl bg-rose-950/50 border border-rose-800 p-3 space-y-2 text-xs text-rose-200">
                      <div>{mcqError}</div>
                      <div className="flex flex-wrap gap-2">
                        <button
                          type="button"
                          onClick={() => void loadCardMcq(activeCard.id, usingVariant, false)}
                          className="h-8 px-3 rounded-lg bg-bg border border-borderSubtle text-sky-300 font-semibold"
                        >
                          Retry MCQ
                        </button>
                        <button
                          type="button"
                          onClick={() => changeAnswerStyle("typing")}
                          className="h-8 px-3 rounded-lg bg-bg border border-borderSubtle text-slate-200 font-semibold"
                        >
                          Switch to Type Answer
                        </button>
                      </div>
                    </div>
                  ) : mcqData ? (
                    <div className="space-y-2">
                      {mcqData.options.map((opt, idx) => {
                        const letter = String.fromCharCode(65 + idx);
                        const locked = selectedMcqIndex !== null;
                        const isPicked = selectedMcqIndex === idx;
                        const isCorrect = opt.is_correct;

                        let cardCls =
                          "bg-bg border-borderSubtle hover:border-sky-400/70";
                        let mainTextCls = "text-slate-100";
                        let expTextCls = "text-slate-300";
                        if (locked || answerRevealed) {
                          if (isCorrect) {
                            cardCls = "bg-emerald-500/15 border-emerald-500/70";
                            mainTextCls = "text-slate-100";
                            expTextCls = "text-emerald-200";
                          } else if (isPicked) {
                            cardCls = "bg-rose-500/15 border-rose-500/70";
                            mainTextCls = "text-slate-100";
                            expTextCls = "text-rose-200";
                          } else {
                            cardCls = "bg-bg/60 border-borderSubtle/60";
                            mainTextCls = "text-slate-400";
                            expTextCls = "text-slate-400";
                          }
                        }

                        return (
                          <button
                            key={`${activeCard.id}-opt-${idx}`}
                            type="button"
                            disabled={locked || answerRevealed}
                            onClick={() => handleSelectMcqOption(idx)}
                            className={`w-full text-left rounded-xl border p-3 transition-colors flex items-start gap-2.5 disabled:opacity-100 ${cardCls}`}
                          >
                            <span
                              className={`w-6 h-6 rounded-md text-xs font-bold shrink-0 flex items-center justify-center border ${
                                (locked || answerRevealed) && isCorrect
                                  ? "bg-emerald-500 text-slate-950 border-emerald-400"
                                  : (locked || answerRevealed) && isPicked
                                    ? "bg-rose-600 text-white border-rose-500"
                                    : "bg-surfaceElevated border-borderSubtle text-slate-200"
                              }`}
                            >
                              {letter}
                            </span>
                            <div className="min-w-0 flex-1 space-y-1">
                              <div className={`text-xs sm:text-sm font-medium leading-snug ${mainTextCls}`}>
                                {opt.text}
                              </div>
                              {(locked || answerRevealed) && (
                                <p className={`text-[11px] leading-snug ${expTextCls}`}>
                                  {opt.explanation}
                                </p>
                              )}
                            </div>
                            {(locked || answerRevealed) && isCorrect && (
                              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                            )}
                            {(locked || answerRevealed) && isPicked && !isCorrect && (
                              <XCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                            )}
                          </button>
                        );
                      })}
                    </div>
                  ) : null}

                  {!answerRevealed && (
                    <div className="flex flex-wrap items-center gap-2">
                      {displayStep2 && !step2Revealed && (
                        <button
                          type="button"
                          onClick={() => setStep2Revealed(true)}
                          className="h-10 flex-1 min-w-[160px] px-4 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-xs sm:text-sm"
                        >
                          Reveal Step 2 (Scan / Trend)
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          setStep2Revealed(true);
                          setAnswerRevealed(true);
                        }}
                        className="h-10 px-4 rounded-xl bg-surfaceElevated hover:bg-slate-700 border border-borderSubtle text-slate-200 font-semibold text-xs sm:text-sm flex items-center justify-center gap-1.5"
                      >
                        <Eye className="w-4 h-4" />
                        Reveal Answer
                      </button>
                    </div>
                  )}
                </div>
              ) : (
                !answerRevealed && (
                  <div className="space-y-2">
                      <label htmlFor="train-recall-scratchpad" className="sr-only">
                        Recall answer scratchpad
                      </label>
                      <textarea
                        id="train-recall-scratchpad"
                        rows={2}
                        value={userAnswer}
                        onChange={(e) => setUserAnswer(e.target.value)}
                        placeholder="Optional: jot your diagnosis, test & operative threshold before flipping..."
                        className="auto-grow w-full p-3 rounded-xl bg-bg border border-borderSubtle text-base sm:text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400"
                      />
                    <div className="flex flex-wrap items-center gap-2">
                      {userAnswer.trim() && (
                        <button
                          type="button"
                          disabled={checkingAnswer}
                          onClick={() => void handleCheckAnswer()}
                          className="h-10 px-3.5 rounded-xl bg-surfaceElevated hover:bg-slate-700 border border-borderSubtle text-sky-300 text-xs font-semibold flex items-center gap-1.5 disabled:opacity-60"
                        >
                          {checkingAnswer ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          ) : (
                            <Sparkles className="w-3.5 h-3.5" />
                          )}
                          Check My Answer
                        </button>
                      )}

                      {displayStep2 && !step2Revealed && (
                        <button
                          type="button"
                          onClick={() => setStep2Revealed(true)}
                          className="h-11 flex-1 min-w-[160px] px-4 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-sm"
                        >
                          Reveal Step 2 (Scan / Trend)
                        </button>
                      )}

                      <button
                        type="button"
                        onClick={() => {
                          setStep2Revealed(true);
                          setAnswerRevealed(true);
                        }}
                        className="h-11 flex-1 min-w-[160px] px-4 rounded-xl bg-sky-500 hover:bg-sky-400 text-slate-950 font-bold text-sm flex items-center justify-center gap-2"
                      >
                        <Eye className="w-4 h-4" />
                        Show Verified Answer
                      </button>
                    </div>
                  </div>
                )
              )}

              {/* Optional AI Feedback Banner */}
              {answerFeedback && (
                <div
                  className={`rounded-xl border p-3 text-xs space-y-1 ${
                    answerFeedback.verdict === "Strong"
                      ? "bg-emerald-500/10 border-emerald-500/40 text-emerald-100"
                      : answerFeedback.verdict === "Partial"
                      ? "bg-amber-500/10 border-amber-500/40 text-amber-100"
                      : "bg-rose-500/15 border-rose-500/45 text-rose-100"
                  }`}
                >
                  <div className="font-bold">AI Recall Check: {answerFeedback.verdict}</div>
                  <p>
                    <strong>Nailed:</strong> {answerFeedback.what_you_nailed}
                  </p>
                  <p>
                    <strong>Missed:</strong> {answerFeedback.what_you_missed}
                  </p>
                  <p>
                    <strong>Rule:</strong> {answerFeedback.critical_rule}
                  </p>
                </div>
              )}

              {/* Revealed Verified Answer & FSRS Rating Bar */}
              {answerRevealed && (
                <div className="space-y-3 pt-2 border-t border-borderSubtle">
                  <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/35 p-3.5 space-y-2">
                    <div>
                      <div className="text-[11px] font-bold uppercase tracking-wider text-emerald-300">
                        Target Diagnosis / Concept
                      </div>
                      <p className="text-sm font-semibold text-white mt-0.5">
                        {activeCard.target_diagnosis}
                      </p>
                    </div>
                    <div>
                      <div className="text-[11px] font-bold uppercase tracking-wider text-emerald-300">
                        Management Threshold &amp; Trigger
                      </div>
                      <p className="text-xs sm:text-sm text-slate-100 whitespace-pre-wrap leading-relaxed mt-0.5">
                        {activeCard.management_threshold}
                      </p>
                    </div>
                    {displayStep2 && (
                      <div className="pt-1.5 border-t border-emerald-500/25">
                        <div className="text-[11px] font-bold uppercase tracking-wider text-amber-300">
                          Step 2 Decision
                        </div>
                        <p className="text-xs sm:text-sm text-amber-100 mt-0.5">
                          {displayStep2.expected_decision}
                        </p>
                      </div>
                    )}
                    {activeCard.rationale_and_citation && (
                      <div className="pt-1.5 border-t border-emerald-500/25">
                        <div className="text-[11px] font-bold uppercase tracking-wider text-slate-300">
                          Rationale &amp; Traps
                        </div>
                        <p className="text-xs text-slate-300 whitespace-pre-wrap leading-relaxed mt-0.5">
                          {activeCard.rationale_and_citation}
                        </p>
                      </div>
                    )}
                  </div>

                  {/* Verified Citations with direct PageInspector jump */}
                  <div className="space-y-2">
                    <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-300">
                      {activeCard.grounded ? (
                        <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                      ) : (
                        <ShieldAlert className="w-4 h-4 text-amber-400" />
                      )}
                      <span>
                        {displayCitations.length} verified citation
                        {displayCitations.length === 1 ? "" : "s"}
                        {displayCitations.some((cit) => guidelines.some((g) => g.id === cit.guideline_id))
                          ? " (tap source to inspect PDF page)"
                          : ""}
                      </span>
                    </div>
                    {displayCitations.map((cit, idx) => {
                      const canOpen = guidelines.some((g) => g.id === cit.guideline_id);
                      const body = (
                        <>
                          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                            <span className={canOpen ? "font-semibold text-sky-300" : "font-semibold text-slate-300"}>
                              {cit.guideline_title} • p.{cit.page_number}
                            </span>
                            <span className="text-slate-400">
                              {cit.section}
                              {!canOpen ? " • Source PDF removed" : ""}
                            </span>
                          </div>
                          <blockquote className="text-xs text-slate-300 italic leading-relaxed border-l-2 border-emerald-500/50 pl-2">
                            “{cit.exact_excerpt}”
                          </blockquote>
                        </>
                      );
                      return canOpen ? (
                        <button
                          key={`${cit.chunk_id}-${idx}`}
                          type="button"
                          onClick={() => handleOpenCitationPage(cit)}
                          className="w-full text-left rounded-xl bg-bg hover:bg-surfaceElevated border border-borderSubtle p-2.5 space-y-1 transition-colors"
                        >
                          {body}
                        </button>
                      ) : (
                        <div
                          key={`${cit.chunk_id}-${idx}`}
                          className="w-full text-left rounded-xl bg-bg/70 border border-borderSubtle/70 p-2.5 space-y-1"
                        >
                          {body}
                        </div>
                      );
                    })}
                  </div>

                  {/* FSRS Rating Buttons */}
                  <div className="grid grid-cols-4 gap-2 pt-1">
                    {(
                      [
                        {
                          rating: 1 as const,
                          label: "Again",
                          cls: "bg-rose-500/20 hover:bg-rose-500/30 border-rose-500/50 text-rose-200"
                        },
                        {
                          rating: 2 as const,
                          label: "Hard",
                          cls: "bg-amber-500/20 hover:bg-amber-500/30 border-amber-500/50 text-amber-200"
                        },
                        {
                          rating: 3 as const,
                          label: "Good",
                          cls: "bg-emerald-500/20 hover:bg-emerald-500/30 border-emerald-500/50 text-emerald-200"
                        },
                        {
                          rating: 4 as const,
                          label: "Easy",
                          cls: "bg-sky-500/20 hover:bg-sky-500/30 border-sky-500/50 text-sky-200"
                        }
                      ] as const
                    ).map(({ rating, label, cls }) => (
                      <button
                        key={rating}
                        type="button"
                        disabled={submittingRating}
                        onClick={() => void handleRateCard(rating)}
                        className={`relative min-h-[52px] rounded-xl border px-2 py-1.5 flex flex-col items-center justify-center transition-colors disabled:opacity-60 ${cls}`}
                      >
                        <kbd
                          aria-hidden="true"
                          className="hidden sm:inline-block absolute top-1 right-1.5 text-[10px] font-mono opacity-60"
                        >
                          {rating}
                        </kbd>
                        <span className="text-xs sm:text-sm font-bold">{label}</span>
                        <span className="text-[11px] opacity-85 font-mono">
                          {activeCard.interval_previews[String(rating)] ?? ""}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </article>
          )}
        </div>
      )}

      {/* SUB-VIEW 2: SCENARIO FORGE */}
      {subView === "forge" && (
        <div className="space-y-4">
          {/* Quick Seed From Notion */}
          {scripts.length > 0 && (
            <section className="bg-surface border border-borderSubtle rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-0.5 min-w-0 flex-1">
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <BookOpen className="w-4 h-4 text-sky-400" />
                  Notion Illness Scripts ({scripts.length})
                </h3>
                <p className="text-xs text-slate-400">
                  Import all Cold-Recall &amp; Second prompts directly into FSRS (zero LLM tokens).
                </p>
              </div>
              <button
                type="button"
                disabled={seeding}
                onClick={() => void handleSeedFromScripts()}
                className="h-10 px-4 rounded-xl bg-surfaceElevated hover:bg-slate-700 border border-borderSubtle text-sky-300 text-xs font-semibold flex items-center gap-1.5 disabled:opacity-60"
              >
                {seeding ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <BookOpen className="w-3.5 h-3.5" />}
                Seed Prompts
              </button>
            </section>
          )}

          <form
            onSubmit={handleForgeSubmit}
            className="bg-surface border border-borderSubtle rounded-2xl p-4 space-y-4"
          >
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Wand2 className="w-4 h-4 text-sky-400" />
              Forge Grounded Bedside Scenarios
            </h3>

            {/* Target Picker */}
            <div className="space-y-2">
              <label className="block text-xs font-medium text-slate-300">Knowledge Source</label>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                {(
                  [
                    { id: "auto", label: "Auto Priority" },
                    { id: "script", label: "Notion Script" },
                    { id: "guideline", label: "Guideline PDF" },
                    { id: "system", label: "By System" }
                  ] as const
                ).map(({ id, label }) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setForgeTargetType(id)}
                    className={`h-9 rounded-xl text-xs font-semibold border transition-colors ${
                      forgeTargetType === id
                        ? "bg-sky-500/20 border-sky-400 text-sky-200"
                        : "bg-bg border-borderSubtle text-slate-300"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {forgeTargetType === "script" && (
                <select
                  aria-label="Choose Illness Script"
                  value={forgeScriptId}
                  onChange={(e) => setForgeScriptId(e.target.value)}
                  className="w-full h-11 px-3 rounded-xl bg-bg border border-borderSubtle text-sm text-slate-100"
                >
                  {scripts.map((sc) => (
                    <option key={sc.id} value={sc.id}>
                      [{sc.system}] {sc.condition} ({sc.priority})
                    </option>
                  ))}
                </select>
              )}

              {forgeTargetType === "guideline" && (
                <select
                  aria-label="Choose Guideline PDF"
                  value={forgeGuidelineId}
                  onChange={(e) => setForgeGuidelineId(e.target.value)}
                  className="w-full h-11 px-3 rounded-xl bg-bg border border-borderSubtle text-sm text-slate-100"
                >
                  {guidelines.map((g) => (
                    <option key={g.id} value={g.id}>
                      {g.title} ({g.year})
                    </option>
                  ))}
                </select>
              )}

              {forgeTargetType === "system" && (
                <select
                  aria-label="Choose System"
                  value={forgeSystem}
                  onChange={(e) => setForgeSystem(e.target.value)}
                  className="w-full h-11 px-3 rounded-xl bg-bg border border-borderSubtle text-sm text-slate-100"
                >
                  {availableSystems.map((sys) => (
                    <option key={sys} value={sys}>
                      {sys}
                    </option>
                  ))}
                </select>
              )}
            </div>

            {/* Mode Selector */}
            <div className="space-y-2">
              <label className="block text-xs font-medium text-slate-300">Scenario Style</label>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {FORGE_MODES.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setForgeMode(m.id)}
                    className={`p-3 rounded-xl border text-left transition-colors ${
                      forgeMode === m.id
                        ? "bg-sky-500/15 border-sky-400"
                        : "bg-bg border-borderSubtle hover:border-slate-500"
                    }`}
                  >
                    <div className="text-xs font-bold text-white">{m.label}</div>
                    <div className="text-[11px] text-slate-400 mt-0.5">{m.desc}</div>
                  </button>
                ))}
              </div>
            </div>

            {/* Count & Submit */}
            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <div className="flex items-center gap-2">
                <span className="text-xs text-slate-300 font-medium">Cards:</span>
                {[1, 3, 5].map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => setForgeCount(n)}
                    className={`h-9 w-10 rounded-xl text-xs font-bold border ${
                      forgeCount === n
                        ? "bg-sky-500 text-slate-950 border-sky-400"
                        : "bg-bg border-borderSubtle text-slate-300"
                    }`}
                  >
                    {n}
                  </button>
                ))}
              </div>

              <button
                type="submit"
                disabled={forging}
                className="h-11 px-5 rounded-xl bg-sky-500 hover:bg-sky-400 text-slate-950 font-bold text-sm flex items-center gap-2 disabled:opacity-60"
              >
                {forging ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Generating &amp; Verifying...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4" />
                    Forge &amp; Auto-Approve
                  </>
                )}
              </button>
            </div>

            {forgeError && (
              <div className="rounded-xl bg-rose-950/60 border border-rose-800 px-3 py-2 text-xs text-rose-200">
                {forgeError}
              </div>
            )}
            {forgeResultMsg && (
              <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/35 px-3 py-2.5 text-xs text-emerald-200 flex flex-wrap items-center justify-between gap-2">
                <span>{forgeResultMsg}</span>
                <button
                  type="button"
                  onClick={() => {
                    setReviewSource("all");
                    setReviewSystem("all");
                    setSubView("review");
                  }}
                  className="font-bold underline text-sky-300"
                >
                  Review Now →
                </button>
              </div>
            )}
          </form>
        </div>
      )}

      {/* SUB-VIEW 3: DECK & DRAFTS */}
      {subView === "deck" && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 bg-surface border border-borderSubtle rounded-2xl p-3">
            <div className="flex flex-wrap gap-1.5">
              {(["all", "due", "draft", "archived"] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setDeckFilter(f)}
                  className={`h-8 px-3 rounded-lg text-xs font-semibold capitalize ${
                    deckFilter === f
                      ? "bg-sky-500 text-slate-950"
                      : "bg-bg border border-borderSubtle text-slate-300"
                  }`}
                >
                  {f}
                </button>
              ))}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Filter deck by source"
                value={deckSource}
                onChange={(e) => setDeckSource(e.target.value)}
                className="h-8 max-w-[200px] px-2.5 rounded-lg bg-bg border border-borderSubtle text-xs text-slate-200 truncate"
              >
                {sourceOptions}
              </select>
              <select
                aria-label="Filter deck by system"
                value={deckSystem}
                onChange={(e) => setDeckSystem(e.target.value)}
                className="h-8 px-2.5 rounded-lg bg-bg border border-borderSubtle text-xs text-slate-200"
              >
                <option value="all">All systems</option>
                {availableSystems.map((sys) => (
                  <option key={sys} value={sys}>
                    {sys}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {deckError && (
            <div className="rounded-xl bg-rose-950/60 border border-rose-800 px-3.5 py-2.5 text-xs text-rose-200 flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
              <span>{deckError}</span>
            </div>
          )}

          {loadingDeck ? (
            <div className="bg-surface border border-borderSubtle rounded-2xl p-6 flex items-center justify-center gap-2 text-sm text-slate-400">
              <Loader2 className="w-4 h-4 animate-spin" />
              Loading deck...
            </div>
          ) : deckCards.length === 0 ? (
            <div className="bg-surface border border-borderSubtle rounded-2xl p-6 text-center text-xs sm:text-sm text-slate-400">
              No cards match this filter.
            </div>
          ) : (
            <div className="space-y-2.5">
              {deckCards.map((card) => (
                <article
                  key={card.id}
                  className="bg-surface border border-borderSubtle rounded-2xl p-3.5 space-y-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                      <span className="font-bold text-white">{card.target_diagnosis}</span>
                      <span className="px-1.5 py-0.5 rounded bg-bg border border-borderSubtle text-slate-300">
                        {card.specialty}
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-300">
                        {MODE_LABELS[card.card_mode]}
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded border ${
                          card.status === "approved"
                            ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/35"
                            : card.status === "draft"
                            ? "bg-amber-500/15 text-amber-300 border-amber-500/35"
                            : "bg-slate-800 text-slate-400 border-slate-700"
                        }`}
                      >
                        {card.status}
                      </span>
                      {!card.grounded && (
                        <span className="px-1.5 py-0.5 rounded bg-rose-500/15 text-rose-300 border border-rose-500/35">
                          Ungrounded
                        </span>
                      )}
                    </div>
                    <span className="text-[11px] font-mono text-slate-400">
                      reps {card.fsrs_state.reps} • due {card.due_date.slice(0, 10)}
                    </span>
                  </div>

                  <p className="text-xs text-slate-300 line-clamp-2">{card.base_scenario}</p>

                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    {card.status !== "approved" && (
                      <button
                        type="button"
                        disabled={deckBusyId === card.id}
                        onClick={() => void handleDeckStatusChange(card.id, "approved")}
                        className="h-8 px-2.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-200 text-xs font-semibold flex items-center gap-1 disabled:opacity-60"
                      >
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        Approve
                      </button>
                    )}
                    {card.status !== "archived" && (
                      <button
                        type="button"
                        disabled={deckBusyId === card.id}
                        onClick={() => void handleDeckStatusChange(card.id, "archived")}
                        className="h-8 px-2.5 rounded-lg bg-bg hover:bg-surfaceElevated border border-borderSubtle text-slate-300 text-xs flex items-center gap-1 disabled:opacity-60"
                      >
                        <Archive className="w-3.5 h-3.5" />
                        Archive
                      </button>
                    )}
                    <ConfirmDeleteButton
                      compact
                      itemLabel={card.target_diagnosis}
                      busy={deckBusyId === card.id}
                      onConfirm={() => handleDeckDelete(card.id)}
                    />
                  </div>
                </article>
              ))}
            </div>
          )}
        </div>
      )}

      {inspectTarget && (
        <PageInspector
          guideline={inspectTarget.guideline}
          initialPage={inspectTarget.page}
          onClose={() => setInspectTarget(null)}
          onNoteAdded={() => {
            void loadMetaAndSummary();
            onGuidelinesMutated?.();
          }}
        />
      )}
    </div>
  );
}
