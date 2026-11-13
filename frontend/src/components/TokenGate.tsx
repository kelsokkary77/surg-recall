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
      setError("Enter your APP_TOKEN from .env or server config.");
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
        setError("Token rejected. Verify APP_TOKEN matches your server.");
      } else if (err instanceof Error) {
        setError(err.message);
      } else {
        setError("Unable to reach server.");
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
              <KeyRound className="w-5 h-5" />
            </div>
            <div className="min-w-0">
              <h1 className="text-xl font-bold tracking-tight text-white">SurgRecall</h1>
              <p className="text-xs text-slate-400">Single-user surgical guideline recall aid</p>
            </div>
          </div>
          <ThemeToggle />
        </div>

        <p className="text-sm text-slate-300 mb-5 leading-relaxed">
          Enter your <code className="text-sky-300 bg-bg px-1.5 py-0.5 rounded">APP_TOKEN</code> to
          unlock API access from this device. Stored locally in your browser.
        </p>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="app-token" className="block text-xs font-medium text-slate-300 mb-1.5">
              Access Token (X-App-Token)
            </label>
            <input
              id="app-token"
              type="password"
              autoComplete="current-password"
              value={token}
              onChange={(e) => setToken(e.target.value)}
              placeholder="Paste APP_TOKEN..."
              className="w-full h-12 px-3.5 rounded-xl bg-bg border border-borderSubtle text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-400 text-base"
            />
          </div>

          {error && (
            <div className="flex items-start gap-2 text-xs text-rose-300 bg-rose-950/50 border border-rose-800/60 rounded-xl p-3">
              <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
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
        Recall aid. Verify against the source. De-identified data only.
      </p>
    </div>
  );
}
