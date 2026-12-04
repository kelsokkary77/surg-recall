import { useCallback, useEffect, useState } from "react";
import { BookMarked, BrainCircuit, ClipboardCheck, Lock, Stethoscope, Wifi, WifiOff } from "lucide-react";
import { ApiError, fetchHealth, fetchTrainSummary, getStoredToken, onUnauthorized, setStoredToken } from "./api";
import { CasesTab } from "./components/CasesTab";
import { ConsultTab } from "./components/ConsultTab";
import { LibraryTab } from "./components/LibraryTab";
import { TokenGate } from "./components/TokenGate";
import { ThemeToggle } from "./components/ThemeToggle";
import { TrainTab } from "./components/TrainTab";

type TabId = "consult" | "cases" | "train" | "library";

const TAB_TITLES: Record<TabId, string> = {
  consult: "Consult — SurgRecall",
  cases: "Cases — SurgRecall",
  train: "Train — SurgRecall",
  library: "Library — SurgRecall"
};

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("consult");
  const [visitedTabs, setVisitedTabs] = useState<Record<TabId, boolean>>({
    consult: true,
    cases: false,
    train: false,
    library: false
  });
  const [guidelinesVersion, setGuidelinesVersion] = useState(0);
  const [online, setOnline] = useState<boolean>(
    typeof navigator !== "undefined" ? navigator.onLine : true
  );
  const [authState, setAuthState] = useState<"checking" | "authenticated" | "locked">("checking");
  const [authError, setAuthError] = useState<string | null>(null);
  const [trainDueCount, setTrainDueCount] = useState<number>(0);

  const selectTab = useCallback((tab: TabId) => {
    setActiveTab(tab);
    setVisitedTabs((prev) => (prev[tab] ? prev : { ...prev, [tab]: true }));
  }, []);

  const notifyGuidelinesChanged = useCallback(() => {
    setGuidelinesVersion((v) => v + 1);
  }, []);

  const refreshTrainDueCount = useCallback(() => {
    void fetchTrainSummary()
      .then((summary) => setTrainDueCount(summary.due_count))
      .catch(() => {
        // Non-blocking badge refresh.
      });
  }, []);

  const verifyAuth = useCallback(async () => {
    const token = getStoredToken();
    if (!token) {
      setAuthState("locked");
      return;
    }
    setAuthState("checking");
    try {
      await fetchHealth(token);
      setAuthState("authenticated");
      setAuthError(null);
      refreshTrainDueCount();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setAuthState("locked");
        setAuthError("Session token invalid or rotated.");
      } else {
        // Allow offline PWA view if token already stored and server unreachable
        setAuthState("authenticated");
      }
    }
  }, [refreshTrainDueCount]);

  useEffect(() => {
    onUnauthorized(() => {
      setAuthState("locked");
      setAuthError("Session expired or token rejected by server.");
    });
    void verifyAuth();
  }, [verifyAuth]);

  useEffect(() => {
    if (typeof document !== "undefined") {
      document.title = authState === "authenticated" ? TAB_TITLES[activeTab] : "SurgRecall — Surgical Guideline Recall Aid";
    }
  }, [activeTab, authState]);

  useEffect(() => {
    const handleOnline = () => setOnline(true);
    const handleOffline = () => setOnline(false);
    window.addEventListener("online", handleOnline);
    window.addEventListener("offline", handleOffline);
    return () => {
      window.removeEventListener("online", handleOnline);
      window.removeEventListener("offline", handleOffline);
    };
  }, []);

  function handleLock() {
    setStoredToken("");
    setAuthError(null);
    setAuthState("locked");
  }

  if (authState === "checking") {
    return (
      <div className="min-h-screen bg-bg text-slate-300 flex items-center justify-center text-sm">
        Connecting to SurgRecall...
      </div>
    );
  }

  if (authState === "locked") {
    return <TokenGate onAuthenticated={() => void verifyAuth()} initialError={authError} />;
  }

  return (
    <div className="min-h-screen bg-bg text-slate-100 flex flex-col">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 bg-surface/95 backdrop-blur border-b border-borderSubtle safe-top">
        <div className="max-w-4xl mx-auto px-4 py-2.5 flex items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="text-base sm:text-lg font-bold tracking-tight text-white">
                SurgRecall
              </h1>
              <span className="hidden xs:inline-flex sm:inline-flex text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
                Recall Aid • Not Diagnostic
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <span
              className={`inline-flex items-center gap-1.5 text-xs font-semibold px-2.5 py-1 rounded-full border ${
                online
                  ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/35"
                  : "bg-amber-500/10 text-amber-300 border-amber-500/35"
              }`}
            >
              {online ? (
                <Wifi className="w-3.5 h-3.5" aria-hidden="true" />
              ) : (
                <WifiOff className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              {online ? "Online" : "Offline"}
            </span>

            <ThemeToggle />

            <button
              type="button"
              onClick={handleLock}
              aria-label="Lock session and change access token"
              className="h-10 w-10 sm:h-9 sm:w-9 rounded-xl bg-bg border border-borderSubtle flex items-center justify-center text-slate-400 hover:text-white transition-colors"
            >
              <Lock className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>
        </div>
      </header>

      {/* Main Content (keeps visited tabs mounted to preserve scroll/state and prevent duplicate fetches) */}
      <main className="flex-1 max-w-4xl w-full mx-auto px-4 pt-4 pb-24 flex flex-col justify-between gap-6">
        <div>
          {visitedTabs.consult && (
            <div className={activeTab === "consult" ? "" : "hidden"} hidden={activeTab !== "consult"}>
              <ConsultTab
                onCardCreated={refreshTrainDueCount}
                guidelinesVersion={guidelinesVersion}
              />
            </div>
          )}

          {visitedTabs.cases && (
            <div className={activeTab === "cases" ? "" : "hidden"} hidden={activeTab !== "cases"}>
              <CasesTab
                guidelinesVersion={guidelinesVersion}
                onGuidelinesMutated={notifyGuidelinesChanged}
              />
            </div>
          )}

          {visitedTabs.train && (
            <div className={activeTab === "train" ? "" : "hidden"} hidden={activeTab !== "train"}>
              <TrainTab
                onDueCountChange={setTrainDueCount}
                guidelinesVersion={guidelinesVersion}
                onGuidelinesMutated={notifyGuidelinesChanged}
              />
            </div>
          )}

          {visitedTabs.library && (
            <div className={activeTab === "library" ? "" : "hidden"} hidden={activeTab !== "library"}>
              <LibraryTab
                guidelinesVersion={guidelinesVersion}
                onGuidelinesMutated={notifyGuidelinesChanged}
              />
            </div>
          )}
        </div>

        <p className="text-center text-[11px] text-slate-400 pt-2">
          Recall aid only • Verify against source guidelines • De-identified data only
        </p>
      </main>

      {/* Single-Row Fixed Bottom Navigation */}
      <div className="fixed bottom-0 inset-x-0 z-30 bg-surface/95 backdrop-blur border-t border-borderSubtle safe-bottom">
        <nav
          aria-label="Primary navigation"
          className="max-w-4xl mx-auto grid grid-cols-4 h-14 px-2 gap-1"
        >
          {(
            [
              { id: "consult", label: "Consult", icon: Stethoscope },
              { id: "cases", label: "Cases", icon: ClipboardCheck },
              { id: "train", label: "Train", icon: BrainCircuit },
              { id: "library", label: "Library", icon: BookMarked }
            ] as const
          ).map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                aria-current={active ? "page" : undefined}
                onClick={() => selectTab(id)}
                className={`relative flex flex-col items-center justify-center gap-0.5 rounded-xl my-1 transition-colors ${
                  active
                    ? "text-sky-400 bg-sky-500/12 border border-sky-500/35"
                    : "text-slate-400 hover:text-slate-200 border border-transparent"
                }`}
              >
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute top-0 inset-x-4 h-0.5 rounded-full bg-sky-400"
                  />
                )}
                <Icon className="w-4 h-4 sm:w-5 sm:h-5" aria-hidden="true" />
                <span className="text-[11px] sm:text-xs font-semibold inline-flex items-center gap-1">
                  {label}
                  {id === "train" && trainDueCount > 0 && (
                    <span className="px-1.5 py-0.5 rounded-full bg-sky-500/20 text-sky-300 border border-sky-500/40 text-[10px] font-mono leading-none">
                      {trainDueCount}
                    </span>
                  )}
                </span>
              </button>
            );
          })}
        </nav>
      </div>
    </div>
  );
}

export default App;
