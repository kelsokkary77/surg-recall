import { Fragment, useMemo } from "react";

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Deduplicate and sort highlight terms longest-first so longer terms win
 * when building a single word-boundary regex.
 */
export function normalizeHighlightTerms(terms: string[] | undefined): string[] {
  if (!terms || terms.length === 0) return [];
  const seen = new Set<string>();
  const cleaned: string[] = [];
  for (const raw of terms) {
    const t = raw.trim();
    if (!t) continue;
    const key = t.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    cleaned.push(t);
  }
  cleaned.sort((a, b) => b.length - a.length);
  return cleaned;
}

export function buildHighlightRegex(terms: string[]): RegExp | null {
  const normalized = normalizeHighlightTerms(terms);
  if (normalized.length === 0) return null;
  const pattern = normalized.map(escapeRegExp).join("|");
  return new RegExp(`\\b(${pattern})\\b`, "gi");
}

/**
 * Return a readable excerpt centered around the window that matches the most
 * distinct query terms (e.g. "testicular pain" rather than an earlier lone "pain").
 */
export function getMatchCenteredExcerpt(
  text: string,
  terms: string[],
  maxLength = 420
): { excerpt: string; truncated: boolean } {
  if (text.length <= maxLength) {
    return { excerpt: text, truncated: false };
  }

  const regex = buildHighlightRegex(terms);
  const matches: Array<{ index: number; term: string }> = [];
  if (regex) {
    let m: RegExpExecArray | null;
    while ((m = regex.exec(text)) !== null) {
      matches.push({ index: m.index, term: m[0].toLowerCase() });
      if (m[0].length === 0) regex.lastIndex += 1;
    }
  }

  let bestFocusIdx = -1;
  if (matches.length > 0) {
    const leadChars = 120;
    let bestDistinct = -1;
    let bestTotal = -1;

    for (let i = 0; i < matches.length; i += 1) {
      const candidateStart = Math.max(0, matches[i].index - leadChars);
      const candidateEnd = Math.min(text.length, candidateStart + maxLength);
      const distinct = new Set<string>();
      let total = 0;
      for (let j = 0; j < matches.length; j += 1) {
        const pos = matches[j].index;
        if (pos >= candidateStart && pos < candidateEnd) {
          distinct.add(matches[j].term);
          total += 1;
        }
      }
      if (
        distinct.size > bestDistinct ||
        (distinct.size === bestDistinct && total > bestTotal)
      ) {
        bestDistinct = distinct.size;
        bestTotal = total;
        bestFocusIdx = matches[i].index;
      }
    }
  }

  if (bestFocusIdx < 0 || bestFocusIdx <= 200) {
    let end = maxLength;
    const nextSpace = text.indexOf(" ", end);
    if (nextSpace !== -1 && nextSpace - end <= 25) {
      end = nextSpace;
    }
    return {
      excerpt: `${text.slice(0, end).trimEnd()}…`,
      truncated: true
    };
  }

  const leadChars = 120;
  let start = Math.max(0, bestFocusIdx - leadChars);
  if (start > 0) {
    const boundary = text.indexOf(" ", start);
    if (boundary !== -1 && boundary < bestFocusIdx) {
      start = boundary + 1;
    }
  }

  let end = Math.min(text.length, start + maxLength);
  if (end < text.length) {
    const lastSpace = text.lastIndexOf(" ", end);
    if (lastSpace > bestFocusIdx + 20) {
      end = lastSpace;
    }
  }

  const prefix = start > 0 ? "…" : "";
  const suffix = end < text.length ? "…" : "";
  return {
    excerpt: `${prefix}${text.slice(start, end).trim()}${suffix}`,
    truncated: start > 0 || end < text.length
  };
}

interface HighlightTextProps {
  text: string;
  terms: string[];
}

export function HighlightText({ text, terms }: HighlightTextProps) {
  const normalized = useMemo(() => normalizeHighlightTerms(terms), [terms]);
  const regex = useMemo(() => buildHighlightRegex(normalized), [normalized]);

  if (!text || !regex) {
    return <>{text}</>;
  }

  const parts = text.split(regex);
  if (parts.length <= 1) {
    return <>{text}</>;
  }

  const termSet = new Set(normalized.map((t) => t.toLowerCase()));

  return (
    <>
      {parts.map((part, idx) =>
        termSet.has(part.toLowerCase()) ? (
          <mark
            key={idx}
            className="bg-amber-400/25 text-amber-200 font-bold px-0.5 rounded-sm"
          >
            {part}
          </mark>
        ) : (
          <Fragment key={idx}>{part}</Fragment>
        )
      )}
    </>
  );
}
