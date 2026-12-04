import { useCallback, useEffect, useState } from "react";

export type ThemeMode = "light" | "dark" | "system";
export type ResolvedTheme = "light" | "dark";

const THEME_STORAGE_KEY = "surgrecall.theme";
const THEME_CHANGE_EVENT = "surgrecall-theme-change";

const THEME_META_COLOR: Record<ResolvedTheme, string> = {
  dark: "#090d14",
  light: "#f4f7fb"
};

const APPLE_STATUS_BAR_STYLE: Record<ResolvedTheme, string> = {
  dark: "black-translucent",
  light: "default"
};

function isValidThemeMode(value: unknown): value is ThemeMode {
  return value === "light" || value === "dark" || value === "system";
}

export function resolveTheme(mode: ThemeMode): ResolvedTheme {
  if (mode === "light" || mode === "dark") return mode;
  if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
    return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  return "dark";
}

export function getInitialTheme(): ThemeMode {
  if (typeof window === "undefined") return "dark";
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (isValidThemeMode(saved)) return saved;
  } catch {
    // Ignore storage access errors in restricted webviews.
  }
  if (typeof document !== "undefined" && document.documentElement.classList.contains("light")) {
    return "light";
  }
  return "dark";
}

export function applyTheme(mode: ThemeMode): void {
  const resolved = resolveTheme(mode);

  if (typeof document !== "undefined") {
    const root = document.documentElement;
    root.classList.remove("dark", "light");
    root.classList.add(resolved);
    root.style.colorScheme = resolved;

    const themeColorMeta = document.querySelector('meta[name="theme-color"]');
    if (themeColorMeta) {
      themeColorMeta.setAttribute("content", THEME_META_COLOR[resolved]);
    }

    const statusBarMeta = document.querySelector('meta[name="apple-mobile-web-app-status-bar-style"]');
    if (statusBarMeta) {
      statusBarMeta.setAttribute("content", APPLE_STATUS_BAR_STYLE[resolved]);
    }
  }

  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, mode);
    } catch {
      // Ignore storage access errors in restricted webviews.
    }
  }
}

export function useTheme(): [ThemeMode, ResolvedTheme, () => void] {
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [resolvedTheme, setResolvedTheme] = useState<ResolvedTheme>(() => resolveTheme(getInitialTheme()));

  useEffect(() => {
    applyTheme(theme);
    setResolvedTheme(resolveTheme(theme));
  }, [theme]);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const media = window.matchMedia("(prefers-color-scheme: light)");
    const handleMediaChange = () => {
      if (theme === "system") {
        applyTheme("system");
        setResolvedTheme(resolveTheme("system"));
      }
    };
    media.addEventListener("change", handleMediaChange);
    return () => media.removeEventListener("change", handleMediaChange);
  }, [theme]);

  useEffect(() => {
    const handleSync = (event: Event) => {
      const next = (event as CustomEvent<ThemeMode>).detail;
      if (isValidThemeMode(next)) {
        setTheme(next);
      }
    };
    const handleStorage = (event: StorageEvent) => {
      if (event.key === THEME_STORAGE_KEY && isValidThemeMode(event.newValue)) {
        setTheme(event.newValue);
      }
    };
    window.addEventListener(THEME_CHANGE_EVENT, handleSync);
    window.addEventListener("storage", handleStorage);
    return () => {
      window.removeEventListener(THEME_CHANGE_EVENT, handleSync);
      window.removeEventListener("storage", handleStorage);
    };
  }, []);

  const cycleTheme = useCallback(() => {
    setTheme((prev) => {
      const next: ThemeMode = prev === "dark" ? "light" : prev === "light" ? "system" : "dark";
      applyTheme(next);
      setResolvedTheme(resolveTheme(next));
      window.dispatchEvent(new CustomEvent<ThemeMode>(THEME_CHANGE_EVENT, { detail: next }));
      return next;
    });
  }, []);

  return [theme, resolvedTheme, cycleTheme];
}
