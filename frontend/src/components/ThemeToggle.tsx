import { Moon, Sun } from "lucide-react";
import { useTheme } from "../theme";

interface ThemeToggleProps {
  className?: string;
}

/** Compact theme switcher toggling between dark and crisp clinical light mode. */
export function ThemeToggle({ className = "" }: ThemeToggleProps) {
  const [theme, toggleTheme] = useTheme();
  const isDark = theme === "dark";
  const label = isDark ? "Switch to light mode" : "Switch to dark mode";

  return (
    <button
      type="button"
      onClick={toggleTheme}
      title={label}
      aria-label={label}
      className={`h-9 w-9 shrink-0 rounded-xl bg-bg border border-borderSubtle flex items-center justify-center text-slate-400 hover:text-white transition-colors ${className}`.trim()}
    >
      {isDark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
    </button>
  );
}
