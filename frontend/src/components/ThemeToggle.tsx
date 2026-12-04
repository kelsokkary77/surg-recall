import { Monitor, Moon, Sun } from "lucide-react";
import { useTheme } from "../theme";

interface ThemeToggleProps {
  className?: string;
}

/** Compact theme switcher cycling through dark, light, and system appearance modes. */
export function ThemeToggle({ className = "" }: ThemeToggleProps) {
  const [theme, resolvedTheme, cycleTheme] = useTheme();
  const label =
    theme === "dark"
      ? "Theme: Dark (switch to Light)"
      : theme === "light"
        ? "Theme: Light (switch to System)"
        : `Theme: System (${resolvedTheme}; switch to Dark)`;

  return (
    <button
      type="button"
      onClick={cycleTheme}
      aria-label={label}
      className={`h-10 w-10 sm:h-9 sm:w-9 shrink-0 rounded-xl bg-bg border border-borderSubtle flex items-center justify-center text-slate-400 hover:text-white transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400 ${className}`.trim()}
    >
      {theme === "dark" ? (
        <Sun className="w-4 h-4" aria-hidden="true" />
      ) : theme === "light" ? (
        <Monitor className="w-4 h-4" aria-hidden="true" />
      ) : (
        <Moon className="w-4 h-4" aria-hidden="true" />
      )}
    </button>
  );
}
