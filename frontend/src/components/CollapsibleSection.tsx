import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";

interface CollapsibleSectionProps {
  open: boolean;
  onToggle: () => void;
  title: ReactNode;
  rightLabel?: ReactNode;
  children: ReactNode;
}

/** Accessible accordion section that animates smoothly to its intrinsic content height. */
export function CollapsibleSection({
  open,
  onToggle,
  title,
  rightLabel,
  children
}: CollapsibleSectionProps) {
  const panelId = useId();
  const panelRef = useRef<HTMLDivElement>(null);
  const [hidden, setHidden] = useState(!open);
  const [dataOpen, setDataOpen] = useState(open);

  useEffect(() => {
    let cancelled = false;
    const el = panelRef.current;

    if (open) {
      setHidden(false);
      const frame = requestAnimationFrame(() => {
        if (!cancelled) {
          setDataOpen(true);
        }
      });
      return () => {
        cancelled = true;
        cancelAnimationFrame(frame);
      };
    }

    setDataOpen(false);
    if (!el) {
      setHidden(true);
      return;
    }

    const frame = requestAnimationFrame(() => {
      if (cancelled) return;
      const transitions =
        typeof el.getAnimations === "function"
          ? el.getAnimations().filter((anim) => anim instanceof CSSTransition)
          : [];
      if (transitions.length === 0) {
        setHidden(true);
        return;
      }
      void Promise.allSettled(transitions.map((t) => t.finished)).then(() => {
        if (!cancelled) {
          setHidden(true);
        }
      });
    });

    return () => {
      cancelled = true;
      cancelAnimationFrame(frame);
    };
  }, [open]);

  return (
    <section className="bg-surface border border-borderSubtle rounded-2xl overflow-hidden">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        aria-controls={panelId}
        className="w-full px-4 py-3 flex items-center justify-between gap-3 text-left hover:bg-surfaceElevated/40 transition-colors"
      >
        <div className="flex items-center gap-2 text-sm font-bold text-white min-w-0">
          {open ? (
            <ChevronDown className="w-4 h-4 text-slate-400 shrink-0" aria-hidden="true" />
          ) : (
            <ChevronRight className="w-4 h-4 text-slate-400 shrink-0" aria-hidden="true" />
          )}
          {title}
        </div>
        {rightLabel ? (
          <span className="text-xs text-slate-400 shrink-0">{rightLabel}</span>
        ) : null}
      </button>

      <div
        id={panelId}
        ref={panelRef}
        hidden={hidden}
        data-open={dataOpen ? "true" : "false"}
        className="collapsible-panel"
      >
        <div className="px-4 pb-4 space-y-2.5 border-t border-borderSubtle pt-3">{children}</div>
      </div>
    </section>
  );
}
