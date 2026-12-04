import { useState } from "react";
import { Trash2 } from "lucide-react";

interface ConfirmDeleteButtonProps {
  /** Human-readable object name for screen readers (e.g., case title or guideline title). */
  itemLabel: string;
  onConfirm: () => Promise<void> | void;
  disabled?: boolean;
  busy?: boolean;
  compact?: boolean;
}

/**
 * Two-step inline destructive confirmation control.
 * Places autoFocus on the safe Cancel button to prevent accidental deletion via keyboard.
 */
export function ConfirmDeleteButton({
  itemLabel,
  onConfirm,
  disabled = false,
  busy = false,
  compact = false
}: ConfirmDeleteButtonProps) {
  const [confirming, setConfirming] = useState(false);

  if (confirming) {
    return (
      <div className="inline-flex items-center gap-1.5" role="group" aria-label={`Confirm deletion of ${itemLabel}`}>
        <button
          type="button"
          autoFocus
          disabled={busy}
          onClick={() => setConfirming(false)}
          className={`${
            compact ? "h-9 px-2.5 text-xs" : "h-11 px-3 text-xs"
          } rounded-xl bg-bg hover:bg-surfaceElevated border border-borderSubtle text-slate-300 font-medium focus-visible:ring-2 focus-visible:ring-sky-400`}
        >
          Cancel
        </button>
        <button
          type="button"
          disabled={busy || disabled}
          onClick={async () => {
            try {
              await onConfirm();
            } finally {
              setConfirming(false);
            }
          }}
          className={`${
            compact ? "h-9 px-3 text-xs" : "h-11 px-3.5 text-xs"
          } rounded-xl bg-rose-600 hover:bg-rose-500 text-white font-semibold disabled:opacity-60 focus-visible:ring-2 focus-visible:ring-rose-400`}
        >
          {busy ? "Deleting..." : "Confirm Delete"}
        </button>
      </div>
    );
  }

  return (
    <button
      type="button"
      disabled={disabled || busy}
      onClick={() => setConfirming(true)}
      aria-label={`Delete ${itemLabel}`}
      className={`${
        compact ? "h-9 px-2.5 text-xs" : "h-11 px-3.5 text-sm"
      } rounded-xl bg-bg hover:bg-rose-950/50 border border-borderSubtle text-slate-400 hover:text-rose-300 inline-flex items-center gap-1.5 disabled:opacity-60 transition-colors focus-visible:ring-2 focus-visible:ring-sky-400`}
    >
      <Trash2 className={compact ? "w-3.5 h-3.5" : "w-4 h-4"} aria-hidden="true" />
      <span>Delete</span>
    </button>
  );
}
