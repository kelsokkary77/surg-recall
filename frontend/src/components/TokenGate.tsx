import { useState, type FormEvent } from "react";
import { KeyRound, ShieldAlert } from "lucide-react";
import { ApiError, fetchHealth, setStoredToken } from "../api";
import { ThemeToggle } from "./ThemeToggle";

interface TokenGateProps {
  onAuthenticated: () => void;
  initialError?: string | null;
}

export function TokenGate({ onAuthenticated, initialError }: TokenGateProps) {
  const [token, setToken] = useState("");
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState<string | null>(initialError ?? null);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = token.trim();
    if (!trimmed) {
      setError("Enter your server access token to continue.");
      return;
    }
    setChecking(true);
    setError(null);
    try {
      await fetchHealth(trimmed);
      setStoredToken(trimmed);
      onAuthenticated();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setError("Access token was rejected. Verify it matches your server configuration.");
      } else if (err instanceof Error) {
        setError(err.message);
      } else {
        setError("Unable to reach server. Check your connection and try again.");
      }
    } finally {
      setChecking(false);
    }
  }

  return (
    <div className="min-h-screen bg-bg text-slate-100 flex flex-col justify-between px-5 py-8 safe-top safe-bottom">
      <div className="max-w-md w-full mx-auto my-auto bg-surface border border-borderSubtle rounded-2xl p-6 shadow-2xl">
        <div className="flex items-start justify-between gap-3 mb-4">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-11 h-11 shrink-0 rounded-xl bg-sky-500/15 border border-sky-500/30 flex items-center justify-center text-sky-400">
              <KeyRound className="w-5 h-5" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <h1 className="text-xl font-bold tracking-tight text-white">SurgRecall</h1>
              <p className="text-xs text-slate-400">Surgical guideline recall aid</p>
            </div>
          </div>
          <ThemeToggle />
        </div>

        <p className="text-sm text-slate-300 mb-5 leading-relaxed">
          Enter your personal access token to unlock this device. Your token is saved locally in this
          browser.
        </p>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="app-token" className="block text-xs font-medium text-slate-300 mb-1.5">
              Access Passcode
            </label>
            <input
              id="app-token"
              type="password"
              autoComplete="current-password"
              value={token}
              onChange={(e) => setToken(e.target.value)}
              placeholder="Enter access token..."
              className="w-full h-12 px-3.5 rounded-xl bg-bg border border-borderSubtle text-slate-100 placeholder-slate-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80 focus:border-sky-400 text-base"
            />
          </div>

          {error && (
            <div
              role="alert"
              className="flex items-start gap-2 text-xs text-rose-300 bg-rose-950/50 border border-rose-800/60 rounded-xl p-3"
            >
              <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{error}</span>
            </div>
          )}

          <button
            type="submit"
            disabled={checking}
            className="w-full h-12 rounded-xl bg-sky-500 hover:bg-sky-400 active:bg-sky-600 disabled:opacity-60 text-slate-950 font-semibold text-base transition-colors"
          >
            {checking ? "Verifying..." : "Unlock SurgRecall"}
          </button>
        </form>
      </div>

      <p className="text-center text-[11px] text-slate-500 mt-6">
        Recall aid. Verify against source guidelines. De-identified data only.
      </p>
    </div>
  );
}
