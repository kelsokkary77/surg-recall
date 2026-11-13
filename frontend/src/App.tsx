import { useCallback, useEffect, useState } from "react";
import { BookMarked, BrainCircuit, Lock, Stethoscope, Wifi, WifiOff } from "lucide-react";
import { ApiError, fetchHealth, getStoredToken, onUnauthorized, setStoredToken } from "./api";
import { LibraryTab } from "./components/LibraryTab";
import { TokenGate } from "./components/TokenGate";

type TabId = "consult" | "train" | "library";

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("library");
  const [online, setOnline] = useState<boolean>(
    typeof navigator !== "undefined" ? navigator.onLine : true
  );
  const [authState, setAuthState] = useState<"checking" | "authenticated" | "locked">("checking");
  const [authError, setAuthError] = useState<string | null>(null);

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
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setAuthState("locked");
        setAuthError("Session token invalid or rotated.");
      } else {
        // Allow offline PWA view if token already stored and server unreachable
        setAuthState("authenticated");
      }
    }
  }, []);

  useEffect(() => {
    onUnauthorized(() => {
      setAuthState("locked");
      setAuthError("Token rejected by server.");
    });
    void verifyAuth();
  }, [verifyAuth]);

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
        <div className="max-w-4xl mx-auto px-4 py-3 flex items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="text-base sm:text-lg font-bold tracking-tight text-white">
                SurgRecall
              </h1>
              <span className="text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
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
              {online ? <Wifi className="w-3.5 h-3.5" /> : <WifiOff className="w-3.5 h-3.5" />}
              {online ? "Online" : "Offline"}
            </span>

            <button
              type="button"
              onClick={handleLock}
              title="Lock / change APP_TOKEN"
              aria-label="Lock session"
              className="h-9 w-9 rounded-xl bg-bg border border-borderSubtle flex items-center justify-center text-slate-400 hover:text-white"
            >
              <Lock className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-4xl w-full mx-auto px-4 pt-4 pb-32">
        {activeTab === "library" && <LibraryTab />}

        {activeTab === "consult" && (
          <section className="bg-surface border border-borderSubtle rounded-2xl p-6 space-y-3">
            <div className="flex items-center gap-2.5 text-sky-400">
              <Stethoscope className="w-5 h-5" />
              <h2 className="text-base font-bold text-white">Consult — Phase 2</h2>
            </div>
            <p className="text-sm text-slate-300 leading-relaxed">
              Guideline-grounded clinical decision support with strict citation verification and
              abstention checks activates in Phase 2. Upload and inspect your guideline PDFs in the{" "}
              <button
                type="button"
                onClick={() => setActiveTab("library")}
                className="text-sky-400 underline font-medium"
              >
                Library
              </button>{" "}
              tab first.
            </p>
          </section>
        )}

        {activeTab === "train" && (
          <section className="bg-surface border border-borderSubtle rounded-2xl p-6 space-y-3">
            <div className="flex items-center gap-2.5 text-sky-400">
              <BrainCircuit className="w-5 h-5" />
              <h2 className="text-base font-bold text-white">Train — Phase 3</h2>
            </div>
            <p className="text-sm text-slate-300 leading-relaxed">
              Active-recall surgical flashcards scheduled by FSRS with guideline-grounded case
              mutations activate in Phase 3.
            </p>
          </section>
        )}
      </main>

      {/* Persistent Footer + Bottom Tabs */}
      <div className="fixed bottom-0 inset-x-0 z-30 bg-surface/95 backdrop-blur border-t border-borderSubtle safe-bottom">
        <div className="text-center text-[11px] text-slate-400 px-3 py-1 border-b border-borderSubtle/60 bg-bg/70">
          Recall aid. Verify against the source. De-identified data only.
        </div>
        <nav
          aria-label="Primary navigation"
          className="max-w-4xl mx-auto grid grid-cols-3 h-16 px-2"
        >
          {(
            [
              { id: "consult", label: "Consult", icon: Stethoscope },
              { id: "train", label: "Train", icon: BrainCircuit },
              { id: "library", label: "Library", icon: BookMarked }
            ] as const
          ).map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`flex flex-col items-center justify-center gap-1 rounded-xl my-1 transition-colors ${
                  active ? "text-sky-400 bg-sky-500/10" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Icon className="w-5 h-5" />
                <span className="text-xs font-semibold">{label}</span>
              </button>
            );
          })}
        </nav>
      </div>
    </div>
  );
}

export default App;
