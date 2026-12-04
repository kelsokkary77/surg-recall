"""PDF extraction, table preservation, heading detection, chunking, and embedding ingestion."""

from __future__ import annotations

import logging
import re
import sqlite3
import statistics
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import pymupdf
import numpy as np

from backend.config import Settings
from backend.models import ChunkOut, GuidelineReport, PageReport


logger = logging.getLogger(__name__)


class EmbeddingClient(Protocol):
    """Protocol for embedding batches of strings into float vectors."""

    def embed(self, texts: Sequence[str], model: str) -> list[list[float]]:
        ...


def _normalize_api_keys(
    api_key: str | Sequence[str],
    fallback_api_keys: Sequence[str] = (),
) -> list[str]:
    """Normalize primary + fallback API keys into an ordered, deduplicated list."""
    raw_items: list[str] = [api_key] if isinstance(api_key, str) else list(api_key)
    raw_items.extend(fallback_api_keys)

    keys: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for part in str(item).replace("\n", ",").split(","):
            key = part.strip()
            if key and key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def _is_daily_or_hard_quota_message(msg: str) -> bool:
    """Return True when a quota/rate-limit error indicates daily or non-transient exhaustion."""
    lower = msg.lower()
    if "per day" in lower or "daily" in lower:
        return True
    if re.search(r"retry in \d+\s*[hm]", msg, re.IGNORECASE):
        return True
    if (
        "exceeded your current quota" in lower
        and "per minute" not in lower
        and "tokens" not in lower
        and not re.search(r"retry in \d+(?:\.\d+)?\s*s\b", msg, re.IGNORECASE)
    ):
        return True
    return False


def _is_splittable_rate_limit_message(msg: str) -> bool:
    """Return True when a transient rate-limit error may succeed with smaller batch sizes."""
    if _is_daily_or_hard_quota_message(msg):
        return False
    lower = msg.lower()
    return any(
        token in lower
        for token in (
            "tokens",
            "30000",
            "rate",
            "tpm",
            "rpm",
            "too many requests",
            "resource has been exhausted",
            "resource_exhausted",
            "quota",
        )
    )


def _parse_short_retry_delay_seconds(msg: str, attempt: int) -> float:
    """Compute backoff delay in seconds for transient per-minute rate limits."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    delay = (float(match.group(1)) + 1.5) if match else (15.0 * (attempt + 1))
    return min(65.0, max(1.0, delay))


def _parse_retry_cooldown_seconds(msg: str) -> float:
    """Estimate cooldown duration in seconds from an API quota/rate-limit error message."""
    hms = re.search(
        r"retry in\s*(?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?\s*(?:(\d+(?:\.\d+)?)\s*s)?",
        msg,
        re.IGNORECASE,
    )
    if hms and any(hms.groups()):
        hours = float(hms.group(1) or 0)
        minutes = float(hms.group(2) or 0)
        seconds = float(hms.group(3) or 0)
        total = hours * 3600.0 + minutes * 60.0 + seconds
        if total > 0:
            return min(24 * 3600.0, total + 1.5)
    if _is_daily_or_hard_quota_message(msg):
        return 3600.0
    return 60.0


class OpenAIEmbeddingClient:
    """OpenAI-compatible embedding client with automatic fallback across backup API keys."""

    def __init__(
        self,
        api_key: str | Sequence[str],
        base_url: str | None = None,
        fallback_api_keys: Sequence[str] = (),
    ) -> None:
        keys = _normalize_api_keys(api_key, fallback_api_keys)
        if not keys:
            raise ValueError(
                "No embedding API key configured. Set EMBEDDING_API_KEY (or LLM_API_KEY) in .env before uploading guidelines or running vector search."
            )
        from openai import OpenAI

        base_kwargs: dict[str, Any] = {}
        if base_url:
            base_kwargs["base_url"] = base_url
        self._clients = [OpenAI(api_key=key, **base_kwargs) for key in keys]
        self._client = self._clients[0]
        self._lock = threading.Lock()
        self._cooldown_until: list[float] = [0.0] * len(self._clients)
        self._last_rate_limit_msgs: list[str] = [""] * len(self._clients)
        self._last_rate_limit_excs: list[Exception | None] = [None] * len(self._clients)

    def _client_pool(self) -> list[Any]:
        clients = getattr(self, "_clients", None)
        if clients:
            return list(clients)
        return [self._client]

    def _ensure_state(
        self, pool_len: int
    ) -> tuple[threading.Lock, list[float], list[str], list[Exception | None]]:
        lock = getattr(self, "_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._lock = lock
        cooldowns = getattr(self, "_cooldown_until", None)
        if cooldowns is None or len(cooldowns) != pool_len:
            cooldowns = [0.0] * pool_len
            self._cooldown_until = cooldowns
        last_msgs = getattr(self, "_last_rate_limit_msgs", None)
        if last_msgs is None or len(last_msgs) != pool_len:
            last_msgs = [""] * pool_len
            self._last_rate_limit_msgs = last_msgs
        last_excs = getattr(self, "_last_rate_limit_excs", None)
        if last_excs is None or len(last_excs) != pool_len:
            last_excs = [None] * pool_len
            self._last_rate_limit_excs = last_excs
        return lock, cooldowns, last_msgs, last_excs

    def _select_candidate_indices(self, pool_len: int) -> list[int]:
        lock, cooldowns, _last_msgs, _last_excs = self._ensure_state(pool_len)
        with lock:
            now = time.monotonic()
            return [i for i in range(pool_len) if cooldowns[i] <= now]

    def embed(self, texts: Sequence[str], model: str) -> list[list[float]]:
        if not texts:
            return []
        items = list(texts)
        pool = self._client_pool()
        if len(pool) == 1:
            return self._embed_with_retry(items, model=model, client=pool[0])
        return self._embed_with_fallback(pool, items, model=model)

    def _embed_single_call(
        self,
        texts: list[str],
        model: str,
        client: Any = None,
    ) -> list[list[float]]:
        active_client = client if client is not None else self._client
        response = active_client.embeddings.create(model=model, input=texts)
        items = list(response.data)
        none_count = sum(1 for item in items if item.index is None)
        if none_count == 0:
            ordered = sorted(items, key=lambda item: int(item.index))  # type: ignore[arg-type]
        elif none_count == 1:
            # Google Gemini's OpenAI-compatible API omits index=0 (returned as None)
            ordered = sorted(items, key=lambda item: 0 if item.index is None else int(item.index))
        else:
            ordered = items
        return [list(item.embedding) for item in ordered]

    def _embed_with_fallback(
        self,
        pool: list[Any],
        texts: list[str],
        model: str,
    ) -> list[list[float]]:
        candidates = self._select_candidate_indices(len(pool))
        lock, cooldowns, last_msgs, last_excs = self._ensure_state(len(pool))

        last_exc: Exception | None = None
        transient_candidates: list[tuple[int, float, str]] = []

        for idx in candidates:
            try:
                result = self._embed_single_call(texts, model=model, client=pool[idx])
                with lock:
                    cooldowns[idx] = 0.0
                    last_msgs[idx] = ""
                    last_excs[idx] = None
                return result
            except Exception as exc:
                if not is_rate_limit_error(exc):
                    raise
                last_exc = exc
                msg = str(exc)
                cooldown = _parse_retry_cooldown_seconds(msg)
                with lock:
                    cooldowns[idx] = time.monotonic() + cooldown
                    last_msgs[idx] = msg
                    last_excs[idx] = exc
                logger.warning(
                    "Embedding key #%d hit quota/rate limit (%s); trying next key if available.",
                    idx + 1,
                    type(exc).__name__,
                )
                if not _is_daily_or_hard_quota_message(msg):
                    transient_candidates.append((idx, cooldown, msg))

        if not transient_candidates:
            with lock:
                now = time.monotonic()
                for idx in range(len(pool)):
                    remaining = cooldowns[idx] - now
                    if 0.0 < remaining <= 70.0:
                        transient_candidates.append((idx, remaining, last_msgs[idx]))
                    if last_exc is None and last_excs[idx] is not None:
                        last_exc = last_excs[idx]

        if transient_candidates:
            retry_idx, wait_hint, transient_msg = min(transient_candidates, key=lambda item: item[1])
            time.sleep(min(65.0, max(1.0, wait_hint)))
            if len(texts) > 16 and _is_splittable_rate_limit_message(transient_msg):
                mid = len(texts) // 2
                left = self._embed_with_retry(
                    texts[:mid], model=model, max_retries=3, client=pool[retry_idx]
                )
                right = self._embed_with_retry(
                    texts[mid:], model=model, max_retries=3, client=pool[retry_idx]
                )
                with lock:
                    cooldowns[retry_idx] = 0.0
                    last_msgs[retry_idx] = ""
                    last_excs[retry_idx] = None
                return left + right
            result = self._embed_with_retry(
                texts, model=model, max_retries=3, client=pool[retry_idx]
            )
            with lock:
                cooldowns[retry_idx] = 0.0
                last_msgs[retry_idx] = ""
                last_excs[retry_idx] = None
            return result

        if last_exc is not None:
            raise last_exc

        # Safety fallback if an external caller manually populated _cooldown_until without a cached exception
        with lock:
            soonest_idx = min(range(len(pool)), key=lambda i: (cooldowns[i], i))
        return self._embed_with_retry(texts, model=model, max_retries=1, client=pool[soonest_idx])

    def _embed_with_retry(
        self,
        texts: list[str],
        model: str,
        max_retries: int = 4,
        client: Any = None,
    ) -> list[list[float]]:
        active_client = client if client is not None else self._client
        for attempt in range(max_retries + 1):
            try:
                return self._embed_single_call(texts, model=model, client=active_client)
            except Exception as exc:
                if not is_rate_limit_error(exc):
                    raise
                msg = str(exc)
                if _is_daily_or_hard_quota_message(msg):
                    raise
                if attempt >= max_retries:
                    raise
                delay = _parse_short_retry_delay_seconds(msg, attempt)
                time.sleep(delay)
                # If a large batch hits a per-minute token/rate ceiling, split it into smaller sub-batches
                if len(texts) > 16 and _is_splittable_rate_limit_message(msg):
                    mid = len(texts) // 2
                    sub_retries = max(2, max_retries - attempt)
                    left = self._embed_with_retry(
                        texts[:mid], model=model, max_retries=sub_retries, client=active_client
                    )
                    right = self._embed_with_retry(
                        texts[mid:], model=model, max_retries=sub_retries, client=active_client
                    )
                    return left + right
        return []


@dataclass
class TextSegment:
    """A logical block/paragraph of extracted prose with provenance."""

    page_number: int
    section_header: str
    text: str


@dataclass
class DraftChunk:
    """Extracted chunk ready for embedding and SQLite insertion."""

    id: str
    page_number: int
    section_header: str
    kind: str  # 'text' | 'table' | 'manual_note' | 'figure_summary'
    content: str


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize_header_footer_key(text: str) -> str:
    collapsed = _normalize_whitespace(text).lower()
    norm = re.sub(r"\d+", "#", collapsed)
    return re.sub(r"^(?:#\s*)+|(?:\s*#)+$", "", norm).strip()


def _rect_intersection_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def _rect_area(r: tuple[float, float, float, float]) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _bbox_overlaps_any(
    bbox: tuple[float, float, float, float],
    targets: Sequence[tuple[float, float, float, float]],
    overlap_threshold: float = 0.35,
) -> bool:
    area = _rect_area(bbox)
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    for target in targets:
        if (target[0] - 2.0) <= cx <= (target[2] + 2.0) and (target[1] - 2.0) <= cy <= (target[3] + 2.0):
            return True
        if area > 0 and (_rect_intersection_area(bbox, target) / area) > overlap_threshold:
            return True
    return False


def compute_image_coverage(
    image_bboxes: Sequence[tuple[float, float, float, float]],
    page_rect: tuple[float, float, float, float],
) -> float:
    """Compute exact union fraction of the page covered by image bounding boxes."""
    px0, py0, px1, py1 = page_rect
    page_area = max(0.0, px1 - px0) * max(0.0, py1 - py0)
    if page_area <= 0.0 or not image_bboxes:
        return 0.0

    clipped: list[tuple[float, float, float, float]] = []
    xs: set[float] = set()
    for bx0, by0, bx1, by1 in image_bboxes:
        cx0 = max(px0, min(px1, bx0))
        cy0 = max(py0, min(py1, by0))
        cx1 = max(px0, min(px1, bx1))
        cy1 = max(py0, min(py1, by1))
        if cx1 > cx0 and cy1 > cy0:
            clipped.append((cx0, cy0, cx1, cy1))
            xs.add(cx0)
            xs.add(cx1)

    if not clipped:
        return 0.0

    sorted_xs = sorted(xs)
    union_area = 0.0
    for i in range(len(sorted_xs) - 1):
        x_left, x_right = sorted_xs[i], sorted_xs[i + 1]
        if x_right <= x_left:
            continue
        intervals = sorted((r[1], r[3]) for r in clipped if r[0] <= x_left and r[2] >= x_right)
        if not intervals:
            continue
        merged_y = 0.0
        cur_start, cur_end = intervals[0]
        for y_start, y_end in intervals[1:]:
            if y_start <= cur_end:
                cur_end = max(cur_end, y_end)
            else:
                merged_y += cur_end - cur_start
                cur_start, cur_end = y_start, y_end
        merged_y += cur_end - cur_start
        union_area += (x_right - x_left) * merged_y

    return min(1.0, max(0.0, union_area / page_area))


_BACK_MATTER_HEADINGS: frozenset[str] = frozenset(
    {
        "references",
        "bibliography",
        "reference list",
        "literature cited",
        "works cited",
        "author details",
        "authors' details",
        "author contributions",
        "authors' contributions",
        "acknowledgement",
        "acknowledgements",
        "acknowledgment",
        "acknowledgments",
        "funding",
        "funding sources",
        "financial support",
        "availability of data and materials",
        "data availability",
        "competing interests",
        "conflict of interest",
        "conflicts of interest",
        "declarations",
        "ethics approval and consent to participate",
        "consent for publication",
        "publisher's note",
        "additional files",
        "supplementary information",
        "supplementary material",
        "supplementary materials",
        "supporting information",
        "author affiliations",
        "authors' affiliations",
        "appendix: author's affiliations",
        "appendix: authors' affiliations",
    }
)

_REFERENCE_BACK_MATTER_KEYS: frozenset[str] = frozenset(
    {
        "references",
        "bibliography",
        "reference list",
        "literature cited",
        "works cited",
    }
)

_BACK_MATTER_NON_EXIT_PREFIXES: tuple[str, ...] = (
    "*correspondence",
    "correspondence",
    "received:",
    "accepted:",
    "published:",
    "copyright",
    "springer nature",
    "publisher",
    "additional file",
)


def normalize_back_matter_key(text: str) -> str:
    """Normalize a candidate standalone back-matter heading key."""
    clean = unicodedata.normalize("NFKC", _normalize_whitespace(text))
    if not clean or len(clean) > 80:
        return ""
    norm = clean.replace("\u2019", "'").replace("\u2018", "'").lower()
    norm = re.sub(r"[\s.:]+$", "", norm)
    norm = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", norm)
    return norm


def is_back_matter_heading(text: str) -> bool:
    """Return True if a standalone line names a bibliography or article back-matter section."""
    return normalize_back_matter_key(text) in _BACK_MATTER_HEADINGS


def _is_citation_or_doi_line(clean: str) -> bool:
    """Detect DOIs, URLs, and journal citation lines that must never become section headers."""
    lower = clean.lower()
    if "doi:" in lower or "doi.org" in lower or "http://" in lower or "https://" in lower:
        return True
    if re.match(r"^(?:10\.\d{4,}|\d{3,}/[A-Za-z])", clean):
        return True
    if re.search(r"\b(?:19|20)\d{2}\s*;\s*\d+", clean):
        return True
    if re.match(r"^\d+\.\s+[A-Z][a-zA-Z\-]+\s+[A-Z]{1,3}(?:[,.]|\s)", clean):
        return True
    return False


def _should_enter_back_matter(
    line_text: str,
    fsize: float,
    is_bold: bool,
    body_median_size: float,
    block_lines: Sequence[tuple[str, float, bool]],
    line_idx: int,
    already_in_back_matter: bool,
) -> bool:
    """Check whether a line triggers bibliography/back-matter filtering (guarding table column headers)."""
    key = normalize_back_matter_key(line_text)
    if key not in _BACK_MATTER_HEADINGS:
        return False
    if key not in _REFERENCE_BACK_MATTER_KEYS or already_in_back_matter:
        return True

    trailing = [_normalize_whitespace(t) for t, _s, _b in block_lines[line_idx + 1 :] if t.strip()]
    if not trailing:
        return True

    first_few = trailing[:4]
    looks_like_bib = any(
        re.match(r"^(?:\[?\d{1,3}\]?[.)]?\s+[A-Z]|\d{1,3}\.\s+)", item)
        or bool(re.search(r"\b(?:19|20)\d{2}\s*;", item))
        for item in first_few
    )
    if looks_like_bib:
        return True

    # Guard against unbordered table column headers like ["References", "Year", "n", "Grade I"]
    if not is_bold and (body_median_size <= 0 or fsize < body_median_size * 1.05):
        return False
    return True


def _can_exit_back_matter(
    line_text: str,
    fsize: float,
    is_bold: bool,
    body_median_size: float,
) -> bool:
    """Allow returning from mid-document back matter only on clear clinical/chapter headings."""
    clean = _normalize_whitespace(line_text)
    if not clean or is_back_matter_heading(clean):
        return False
    lower = unicodedata.normalize("NFKC", clean).lower()
    if lower.startswith(_BACK_MATTER_NON_EXIT_PREFIXES) or clean.startswith("*"):
        return False
    if "affiliation" in lower or "supporting information" in lower:
        return False
    if re.match(r"^(?:\[?\d{1,3}\]?[.)]?\s+)", clean) and not re.match(
        r"^(?:part|chapter|section|appendix)\b", lower
    ):
        return False
    if not is_heading_line(clean, fsize, is_bold, body_median_size):
        return False
    if body_median_size > 0:
        if fsize >= body_median_size * 1.10:
            return True
        if is_bold and fsize >= body_median_size * 0.95:
            return True
        return False
    return is_bold


def is_heading_line(
    text: str,
    font_size: float,
    is_bold: bool,
    body_median_size: float,
) -> bool:
    """Determine if a line is a section heading via size, bold flag, ALL-CAPS, or back-matter title."""
    clean = _normalize_whitespace(text)
    if not clean:
        return False
    if clean.lower() in {"yes", "no", "true", "false"}:
        return False
    alpha_chars = [c for c in clean if c.isalpha()]
    if len(alpha_chars) < 2:
        return False
    words = clean.split()
    if len(clean) > 140 or len(words) > 16:
        return False
    if _is_citation_or_doi_line(clean):
        return False
    if is_back_matter_heading(clean):
        return True

    # Criterion 1: Font size clearly above body median
    if body_median_size > 0 and font_size >= body_median_size * 1.15:
        if clean.endswith(".") and len(words) > 8:
            return False
        return True

    # Criterion 2: Bold standalone short line not ending like a prose sentence
    if is_bold and len(clean) <= 120 and len(words) <= 12 and not clean.endswith("."):
        return True

    # Criterion 3: Short ALL-CAPS line with dominant alphabetic content
    non_space_len = len(clean.replace(" ", ""))
    alpha_ratio = len(alpha_chars) / max(1, non_space_len)
    if (
        len(alpha_chars) >= 4
        and alpha_ratio >= 0.55
        and clean.isupper()
        and len(clean) <= 100
        and len(words) <= 12
        and not clean.endswith(".")
    ):
        return True

    return False


def detect_possible_two_column(
    block_bboxes: Sequence[tuple[float, float, float, float]],
    page_width: float,
    page_height: float,
) -> bool:
    """Heuristic check for two-column page layouts based on left/right block overlap."""
    if page_width <= 0 or page_height <= 0 or len(block_bboxes) < 4:
        return False

    left_blocks = [b for b in block_bboxes if b[2] <= page_width * 0.52 and b[0] < page_width * 0.42]
    right_blocks = [b for b in block_bboxes if b[0] >= page_width * 0.48 and b[2] > page_width * 0.58]

    if len(left_blocks) < 2 or len(right_blocks) < 2:
        return False

    left_y0 = min(b[1] for b in left_blocks)
    left_y1 = max(b[3] for b in left_blocks)
    right_y0 = min(b[1] for b in right_blocks)
    right_y1 = max(b[3] for b in right_blocks)

    overlap_y = max(0.0, min(left_y1, right_y1) - max(left_y0, right_y0))
    return overlap_y > (0.12 * page_height)


def detect_running_headers_footers(
    pages_blocks: Sequence[list[tuple[float, float, float, float, str, int, int]]],
    page_heights: Sequence[float],
) -> tuple[set[str], set[str]]:
    """Identify normalized header/footer text keys recurring on >50% of pages."""
    page_count = len(pages_blocks)
    if page_count <= 1:
        return set(), set()

    header_counts: dict[str, int] = {}
    footer_counts: dict[str, int] = {}

    for blocks, height in zip(pages_blocks, page_heights):
        if height <= 0:
            continue
        seen_header_on_page: set[str] = set()
        seen_footer_on_page: set[str] = set()
        for x0, y0, x1, y1, text, _bno, btype in blocks:
            if btype != 0:
                continue
            key = _normalize_header_footer_key(text)
            if not key:
                continue
            y_mid = (y0 + y1) / 2.0
            if y_mid <= 0.08 * height or (y0 < 0.08 * height and y1 <= 0.12 * height):
                seen_header_on_page.add(key)
            elif y_mid >= 0.92 * height or (y1 > 0.92 * height and y0 >= 0.88 * height):
                seen_footer_on_page.add(key)

        for key in seen_header_on_page:
            header_counts[key] = header_counts.get(key, 0) + 1
        for key in seen_footer_on_page:
            footer_counts[key] = footer_counts.get(key, 0) + 1

    threshold = page_count / 2.0
    drop_headers = {k for k, count in header_counts.items() if count > threshold}
    drop_footers = {k for k, count in footer_counts.items() if count > threshold}
    return drop_headers, drop_footers


def detect_running_margin_watermarks(
    pages_blocks: Sequence[list[tuple[float, float, float, float, str, int, int]]],
    page_widths: Sequence[float],
) -> set[str]:
    """Identify recurring narrow left/right vertical margin watermarks (e.g. publisher stamps)."""
    page_count = len(pages_blocks)
    if page_count <= 1:
        return set()

    margin_counts: dict[str, int] = {}
    for blocks, width in zip(pages_blocks, page_widths):
        if width <= 0:
            continue
        seen_on_page: set[str] = set()
        for x0, _y0, x1, _y1, text, _bno, btype in blocks:
            if btype != 0:
                continue
            x_mid = (x0 + x1) / 2.0
            blk_w = x1 - x0
            if blk_w <= 0.08 * width and (x_mid <= 0.06 * width or x_mid >= 0.94 * width):
                key = _normalize_header_footer_key(text)
                if key:
                    seen_on_page.add(key)
        for key in seen_on_page:
            margin_counts[key] = margin_counts.get(key, 0) + 1

    threshold = page_count / 2.0
    return {k for k, count in margin_counts.items() if count > threshold}


def _chunk_single_section(
    segments: Sequence[TextSegment],
    target_words: int = 400,
    min_words: int = 350,
    max_words: int = 450,
    overlap_words: int = 68,
) -> list[DraftChunk]:
    """Chunk contiguous segments sharing one section_header into 350-450 word chunks."""
    if not segments:
        return []

    # Build a flat list of (word, page_number, section_header, is_para_start)
    word_entries: list[tuple[str, int, str, bool]] = []
    for seg in segments:
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", seg.text) if p.strip()]
        if not paragraphs:
            paragraphs = [seg.text.strip()] if seg.text.strip() else []
        for para in paragraphs:
            words = para.split()
            for idx, w in enumerate(words):
                word_entries.append((w, seg.page_number, seg.section_header, idx == 0))

    total = len(word_entries)
    if total == 0:
        return []

    chunks: list[DraftChunk] = []
    start = 0
    while start < total:
        if total - start <= max_words:
            end = total
        else:
            ideal_end = min(total, start + target_words)
            lo = min(total, start + min_words)
            hi = min(total, start + max_words)

            # Prefer breaking at a paragraph start or sentence boundary within [lo, hi]
            best_end = ideal_end
            best_dist = 1000
            for candidate in range(lo, hi + 1):
                if candidate == total:
                    best_end = candidate
                    break
                prev_word = word_entries[candidate - 1][0]
                is_next_para = word_entries[candidate][3]
                if is_next_para or prev_word.endswith((".", "?", "!")):
                    dist = abs(candidate - ideal_end)
                    if is_next_para:
                        dist -= 10  # Slight preference for paragraph boundaries
                    if dist < best_dist:
                        best_dist = dist
                        best_end = candidate
            end = best_end

        slice_entries = word_entries[start:end]
        # Reconstruct text preserving paragraph breaks
        parts: list[str] = []
        current_para: list[str] = []
        for i, (word, _pg, _sec, is_para_start) in enumerate(slice_entries):
            if i > 0 and is_para_start and current_para:
                parts.append(" ".join(current_para))
                current_para = [word]
            else:
                current_para.append(word)
        if current_para:
            parts.append(" ".join(current_para))

        content = "\n\n".join(parts).strip()
        if content:
            chunks.append(
                DraftChunk(
                    id=str(uuid.uuid4()),
                    page_number=slice_entries[0][1],
                    section_header=slice_entries[0][2],
                    kind="text",
                    content=content,
                )
            )

        if end >= total:
            break
        next_start = max(start + 1, end - overlap_words)
        start = next_start

    return chunks


def chunk_text_segments(
    segments: Sequence[TextSegment],
    target_words: int = 400,
    min_words: int = 350,
    max_words: int = 450,
    overlap_words: int = 68,
) -> list[DraftChunk]:
    """Chunk prose segments into ~350-450 word chunks with 60-75 word overlap per section."""
    if not segments:
        return []

    chunks: list[DraftChunk] = []
    run: list[TextSegment] = [segments[0]]
    for seg in segments[1:]:
        if seg.section_header == run[-1].section_header:
            run.append(seg)
        else:
            chunks.extend(
                _chunk_single_section(
                    run,
                    target_words=target_words,
                    min_words=min_words,
                    max_words=max_words,
                    overlap_words=overlap_words,
                )
            )
            run = [seg]
    chunks.extend(
        _chunk_single_section(
            run,
            target_words=target_words,
            min_words=min_words,
            max_words=max_words,
            overlap_words=overlap_words,
        )
    )
    return chunks


def _join_lines(lines: Sequence[str]) -> str:
    """Join wrapped PDF lines into a paragraph, de-hyphenating soft line-end wraps."""
    if not lines:
        return ""
    out = lines[0].strip()
    for raw_next in lines[1:]:
        nxt = raw_next.strip()
        if not nxt:
            continue
        if (
            out.endswith("-")
            and len(out) >= 2
            and out[-2].isalpha()
            and nxt[0].islower()
        ):
            out = out[:-1] + nxt
        else:
            out = f"{out} {nxt}"
    return _normalize_whitespace(out)


def _extract_table_markdown(page: pymupdf.Page, tab: Any) -> str:
    """Extract a PyMuPDF table as clean Markdown, preserving word spaces inside cells."""
    raw_md = (tab.to_markdown() or "").strip()
    rows = getattr(tab, "rows", None)
    if not rows:
        return raw_md

    # Build grid using clip-text per cell so tight fonts don't lose word boundaries
    table_rows: list[list[str]] = []
    for row in rows:
        row_cells: list[str] = []
        for cell_bbox in row.cells:
            if cell_bbox is None:
                row_cells.append("")
            else:
                cell_text = page.get_text("text", clip=pymupdf.Rect(cell_bbox))
                clean = _join_lines(cell_text.splitlines())
                clean = clean.replace("|", "\\|")
                row_cells.append(clean)
        if any(c for c in row_cells):
            table_rows.append(row_cells)

    if not table_rows:
        return raw_md

    col_count = max(len(r) for r in table_rows)
    if col_count == 0:
        return raw_md

    norm_rows = [r + [""] * (col_count - len(r)) for r in table_rows]
    header = "| " + " | ".join(norm_rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
    return "\n".join([header, sep, *body]).strip()


def _is_font_bold(flags: int, font_name: str, page_bold_fonts: set[str] | None = None) -> bool:
    """Detect bold spans from PyMuPDF font flags or embedded PostScript/TeX font names."""
    if flags & 16:
        return True
    lower = re.sub(r"^[a-z]{6}\+", "", font_name.lower()).strip()
    if (
        "bold" in lower
        or "semibold" in lower
        or "extrabold" in lower
        or "demibold" in lower
        or "heavy" in lower
        or "black" in lower
        or lower.endswith((".b", ".bi"))
        or ".b+" in lower
        or ".bi+" in lower
    ):
        return True
    if page_bold_fonts:
        if lower in page_bold_fonts:
            return True
        if len(lower) >= 20 and any(bf.startswith(lower) for bf in page_bold_fonts):
            return True
    return False


def _extract_page_bold_fonts(page: pymupdf.Page) -> set[str]:
    """Resolve full untruncated bold font names on the page (handles PyMuPDF 24-char truncation)."""
    bold_fonts: set[str] = set()
    try:
        fonts = page.get_fonts(full=True)
    except Exception:
        return bold_fonts
    for entry in fonts:
        if len(entry) < 4:
            continue
        basefont = str(entry[3] or "")
        stripped = re.sub(r"^[A-Z]{6}\+", "", basefont).strip()
        if stripped and _is_font_bold(0, stripped):
            bold_fonts.add(stripped.lower())
    return bold_fonts


def _extract_dict_blocks(
    page: pymupdf.Page,
) -> list[tuple[tuple[float, float, float, float], list[tuple[str, float, bool]]]]:
    """Extract text blocks with bbox and per-line font/bold metadata from PyMuPDF dict."""
    result: list[tuple[tuple[float, float, float, float], list[tuple[str, float, bool]]]] = []
    page_bold_fonts = _extract_page_bold_fonts(page)
    page_dict = page.get_text("dict", sort=True)
    for blk in page_dict.get("blocks", []):
        if blk.get("type", 0) != 0:
            continue
        raw_bbox = blk.get("bbox", (0.0, 0.0, 0.0, 0.0))
        bbox = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
        lines_out: list[tuple[str, float, bool]] = []
        for line in blk.get("lines", []):
            spans = line.get("spans", [])
            line_text_parts: list[str] = []
            weighted_sizes: list[tuple[float, int]] = []
            bold_chars = 0
            total_chars = 0
            for span in spans:
                stext = span.get("text", "")
                if not stext:
                    continue
                line_text_parts.append(stext)
                n_chars = len(stext.strip())
                if n_chars > 0:
                    size = float(span.get("size", 11.0))
                    weighted_sizes.append((size, n_chars))
                    flags = int(span.get("flags", 0))
                    is_span_bold = _is_font_bold(flags, str(span.get("font", "")), page_bold_fonts)
                    if is_span_bold:
                        bold_chars += n_chars
                    total_chars += n_chars
            line_text = "".join(line_text_parts).strip()
            if not line_text or total_chars == 0:
                continue
            dominant_size = max(weighted_sizes, key=lambda x: x[1])[0] if weighted_sizes else 11.0
            is_bold = (bold_chars / total_chars) >= 0.6
            lines_out.append((line_text, dominant_size, is_bold))
        result.append((bbox, lines_out))
    return result


def _match_dict_lines(
    block_bbox: tuple[float, float, float, float],
    dict_blocks: Sequence[tuple[tuple[float, float, float, float], list[tuple[str, float, bool]]]],
    used_indices: set[int],
) -> list[tuple[str, float, bool]]:
    """Match a text block from get_text('blocks') to its dict block by bbox overlap (never by block_no)."""
    best_idx: int | None = None
    best_score = -1.0
    blk_area = _rect_area(block_bbox)

    for idx, (dbbox, _lines) in enumerate(dict_blocks):
        if idx in used_indices:
            continue
        if (
            abs(block_bbox[0] - dbbox[0]) < 1.0
            and abs(block_bbox[1] - dbbox[1]) < 1.0
            and abs(block_bbox[2] - dbbox[2]) < 1.0
            and abs(block_bbox[3] - dbbox[3]) < 1.0
        ):
            used_indices.add(idx)
            return dict_blocks[idx][1]

        inter = _rect_intersection_area(block_bbox, dbbox)
        if inter > 0:
            union = blk_area + _rect_area(dbbox) - inter
            iou = inter / union if union > 0 else 0.0
            if iou > best_score:
                best_score = iou
                best_idx = idx

    if best_idx is not None and best_score >= 0.5:
        used_indices.add(best_idx)
        return dict_blocks[best_idx][1]
    return []


def order_blocks_reading_order(
    blocks: Sequence[tuple[tuple[float, float, float, float], str, list[tuple[str, float, bool]]]],
    page_width: float,
    page_height: float,
    body_median_size: float = 0.0,
) -> list[tuple[tuple[float, float, float, float], str, list[tuple[str, float, bool]]]]:
    """
    Order text blocks cleanly for both single-column and two-column pages.

    On two-column pages, full-width spanning blocks act as horizontal band dividers;
    within each band, all left-column blocks precede all right-column blocks top-to-bottom,
    and small bottom-of-page footnote blocks are deferred after the columns in that band.
    """
    if len(blocks) <= 1 or page_width <= 0:
        return list(blocks)

    bboxes = [b[0] for b in blocks]
    if not detect_possible_two_column(bboxes, page_width, page_height):
        return list(blocks)

    left_edge = page_width * 0.52
    right_edge = page_width * 0.48

    ordered: list[tuple[tuple[float, float, float, float], str, list[tuple[str, float, bool]]]] = []
    band_left: list[tuple[tuple[float, float, float, float], str, list[tuple[str, float, bool]]]] = []
    band_right: list[tuple[tuple[float, float, float, float], str, list[tuple[str, float, bool]]]] = []
    band_footnotes: list[tuple[tuple[float, float, float, float], str, list[tuple[str, float, bool]]]] = []

    def is_bottom_footnote(
        bbox: tuple[float, float, float, float],
        lines: Sequence[tuple[str, float, bool]],
    ) -> bool:
        if page_height <= 0 or body_median_size <= 0 or not lines:
            return False
        if bbox[1] < 0.72 * page_height:
            return False
        max_size = max(sz for _txt, sz, _b in lines)
        return max_size <= body_median_size * 0.84

    def flush_band() -> None:
        if band_left:
            band_left.sort(key=lambda item: (item[0][1], item[0][0]))
            ordered.extend(band_left)
            band_left.clear()
        if band_right:
            band_right.sort(key=lambda item: (item[0][1], item[0][0]))
            ordered.extend(band_right)
            band_right.clear()
        if band_footnotes:
            band_footnotes.sort(key=lambda item: (item[0][1], item[0][0]))
            ordered.extend(band_footnotes)
            band_footnotes.clear()

    # Process in baseline y0, x0 order
    for item in sorted(blocks, key=lambda it: (it[0][1], it[0][0])):
        x0, _y0, x1, _y1 = item[0]
        if is_bottom_footnote(item[0], item[2]):
            band_footnotes.append(item)
        elif x1 <= left_edge and x0 < right_edge:
            band_left.append(item)
        elif x0 >= right_edge and x1 > left_edge:
            band_right.append(item)
        else:
            # Full-width or center-spanning block: flush current left/right band above it
            flush_band()
            ordered.append(item)

    flush_band()
    return ordered


def extract_pdf_document(pdf_bytes: bytes) -> tuple[int, list[tuple[int, str]], list[DraftChunk], GuidelineReport]:
    """Extract text, tables, headings, and per-page quality report from a PDF."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        if doc.page_count == 0:
            raise ValueError("Uploaded PDF has 0 pages.")

        page_count = doc.page_count
        raw_pages_blocks: list[list[tuple[float, float, float, float, str, int, int]]] = []
        page_heights: list[float] = []
        page_widths: list[float] = []
        page_rects: list[tuple[float, float, float, float]] = []
        page_tables: list[list[tuple[tuple[float, float, float, float], str]]] = []
        page_matched_blocks: list[
            list[tuple[tuple[float, float, float, float], str, list[tuple[str, float, bool]]]]
        ] = []
        page_image_bboxes: list[list[tuple[float, float, float, float]]] = []
        all_span_sizes: list[float] = []

        for page in doc:
            rect = (float(page.rect.x0), float(page.rect.y0), float(page.rect.x1), float(page.rect.y1))
            page_rects.append(rect)
            page_widths.append(float(page.rect.width))
            page_heights.append(float(page.rect.height))

            # 1. Detect tables first so their bounding boxes can be excluded from prose blocks
            found_tables: list[tuple[tuple[float, float, float, float], str]] = []
            try:
                finder = page.find_tables()
                for tab in finder.tables:
                    md = _extract_table_markdown(page, tab)
                    if md:
                        tb = tuple(float(v) for v in tab.bbox)
                        found_tables.append((tb, md))
            except Exception:
                found_tables = []
            page_tables.append(found_tables)

            # 2. Extract baseline reading-order blocks and match dict metadata by bbox
            blocks = [tuple(b) for b in page.get_text("blocks", sort=True)]
            raw_pages_blocks.append(blocks)
            dict_blocks = _extract_dict_blocks(page)
            used_dict: set[int] = set()
            matched_page: list[
                tuple[tuple[float, float, float, float], str, list[tuple[str, float, bool]]]
            ] = []

            table_bboxes = [tb for tb, _ in found_tables]
            for x0, y0, x1, y1, raw_text, _bno, btype in blocks:
                if btype != 0:
                    continue
                bbox = (float(x0), float(y0), float(x1), float(y1))
                if _bbox_overlaps_any(bbox, table_bboxes):
                    continue
                lines = _match_dict_lines(bbox, dict_blocks, used_dict)
                matched_page.append((bbox, str(raw_text), lines))
                for line_text, fsize, _bold in lines:
                    if len(line_text) > 10:
                        weight = max(1, min(20, len(line_text.split())))
                        all_span_sizes.extend([fsize] * weight)
            page_matched_blocks.append(matched_page)

            # 3. Collect image bounding boxes on page
            img_boxes: list[tuple[float, float, float, float]] = []
            for info in page.get_image_info(xrefs=False):
                bbox = info.get("bbox")
                if bbox and len(bbox) == 4:
                    img_boxes.append((float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])))
            page_image_bboxes.append(img_boxes)

        body_median_size = statistics.median(all_span_sizes) if all_span_sizes else 11.0
        drop_headers, drop_footers = detect_running_headers_footers(raw_pages_blocks, page_heights)
        drop_margins = detect_running_margin_watermarks(raw_pages_blocks, page_widths)

        current_section_header = ""
        text_segments: list[TextSegment] = []
        table_chunks: list[DraftChunk] = []
        pages_text: list[tuple[int, str]] = []
        page_reports: list[PageReport] = []
        last_was_heading = False
        last_heading_in_segments = False
        in_back_matter = False

        for page_idx in range(page_count):
            page_num = page_idx + 1
            height = page_heights[page_idx]
            width = page_widths[page_idx]
            found_tables = page_tables[page_idx]

            # Filter out running headers/footers and side-margin watermarks before reading order
            filtered_blocks: list[
                tuple[tuple[float, float, float, float], str, list[tuple[str, float, bool]]]
            ] = []
            for bbox, raw_text, lines in page_matched_blocks[page_idx]:
                x0, y0, x1, y1 = bbox
                key = _normalize_header_footer_key(raw_text)
                y_mid = (y0 + y1) / 2.0
                x_mid = (x0 + x1) / 2.0
                if height > 0:
                    in_top = y_mid <= 0.08 * height or (y0 < 0.08 * height and y1 <= 0.12 * height)
                    in_bot = y_mid >= 0.92 * height or (y1 > 0.92 * height and y0 >= 0.88 * height)
                    if (in_top and key in drop_headers) or (in_bot and key in drop_footers):
                        continue
                if width > 0 and (x1 - x0) <= 0.08 * width:
                    if (x_mid <= 0.06 * width or x_mid >= 0.94 * width) and key in drop_margins:
                        continue
                filtered_blocks.append((bbox, raw_text, lines))

            ordered_blocks = order_blocks_reading_order(
                filtered_blocks, width, height, body_median_size=body_median_size
            )
            kept_block_bboxes = [b[0] for b in ordered_blocks]
            page_extracted_parts: list[str] = []
            was_bm_at_page_start = in_back_matter
            bm_entered_y: float | None = None
            bm_exited_y: float | None = None

            for bbox, raw_text, lines in ordered_blocks:
                if not lines:
                    clean_block = _join_lines(raw_text.splitlines())
                    if clean_block:
                        page_extracted_parts.append(clean_block)
                        if not in_back_matter:
                            text_segments.append(
                                TextSegment(
                                    page_number=page_num,
                                    section_header=current_section_header,
                                    text=clean_block,
                                )
                            )
                            last_heading_in_segments = False
                        last_was_heading = False
                    continue

                para_lines: list[str] = []
                for line_idx, (line_text, fsize, is_bold) in enumerate(lines):
                    enters_bm = _should_enter_back_matter(
                        line_text,
                        fsize,
                        is_bold,
                        body_median_size,
                        lines,
                        line_idx,
                        in_back_matter,
                    )
                    exits_bm = (
                        in_back_matter
                        and not enters_bm
                        and _can_exit_back_matter(line_text, fsize, is_bold, body_median_size)
                    )
                    is_clinical_heading = (
                        not in_back_matter
                        and not enters_bm
                        and is_heading_line(line_text, fsize, is_bold, body_median_size)
                    )

                    if enters_bm or exits_bm or is_clinical_heading:
                        if para_lines:
                            para_text = _join_lines(para_lines)
                            page_extracted_parts.append(para_text)
                            if not in_back_matter:
                                text_segments.append(
                                    TextSegment(
                                        page_number=page_num,
                                        section_header=current_section_header,
                                        text=para_text,
                                    )
                                )
                            para_lines = []
                            last_was_heading = False
                            last_heading_in_segments = False

                        heading_piece = _normalize_whitespace(line_text)
                        if enters_bm:
                            if not in_back_matter:
                                in_back_matter = True
                                bm_entered_y = bbox[1] if bm_entered_y is None else min(bm_entered_y, bbox[1])
                            current_section_header = heading_piece
                            page_extracted_parts.append(heading_piece)
                            last_was_heading = True
                            last_heading_in_segments = False
                        else:
                            if exits_bm:
                                in_back_matter = False
                                bm_exited_y = bbox[1]
                            if (
                                last_was_heading
                                and last_heading_in_segments
                                and text_segments
                                and text_segments[-1].page_number == page_num
                            ):
                                current_section_header = f"{current_section_header} {heading_piece}".strip()
                                text_segments[-1].section_header = current_section_header
                                text_segments[-1].text = current_section_header
                                if page_extracted_parts:
                                    page_extracted_parts[-1] = current_section_header
                            else:
                                current_section_header = heading_piece
                                text_segments.append(
                                    TextSegment(
                                        page_number=page_num,
                                        section_header=current_section_header,
                                        text=current_section_header,
                                    )
                                )
                                page_extracted_parts.append(heading_piece)
                            last_was_heading = True
                            last_heading_in_segments = True
                    else:
                        para_lines.append(line_text)

                if para_lines:
                    para_text = _join_lines(para_lines)
                    page_extracted_parts.append(para_text)
                    if not in_back_matter:
                        text_segments.append(
                            TextSegment(
                                page_number=page_num,
                                section_header=current_section_header,
                                text=para_text,
                            )
                        )
                    last_was_heading = False
                    last_heading_in_segments = False

            # Store clinical tables on this page as unsplit standalone chunks (skip back-matter tables)
            for tb, md_table in found_tables:
                page_extracted_parts.append(md_table)
                include_table = False
                if not was_bm_at_page_start and not in_back_matter:
                    include_table = True
                elif not was_bm_at_page_start and in_back_matter:
                    include_table = bm_entered_y is not None and tb[3] <= bm_entered_y + 4.0
                elif was_bm_at_page_start and not in_back_matter:
                    include_table = bm_exited_y is None or tb[1] >= bm_exited_y - 4.0
                if include_table:
                    table_chunks.append(
                        DraftChunk(
                            id=str(uuid.uuid4()),
                            page_number=page_num,
                            section_header=current_section_header,
                            kind="table",
                            content=md_table,
                        )
                    )

            page_full_text = "\n\n".join(page_extracted_parts).strip()
            pages_text.append((page_num, page_full_text))

            char_count = len(page_full_text)
            img_boxes = page_image_bboxes[page_idx]
            image_count = len(img_boxes)
            image_coverage = round(compute_image_coverage(img_boxes, page_rects[page_idx]), 4)
            table_count = len(found_tables)

            flags: list[str] = []
            if char_count < 200 and image_count > 0:
                flags.append("LOW_TEXT")
            if image_coverage > 0.30:
                flags.append("HAS_FIGURE")
            if detect_possible_two_column(kept_block_bboxes, width, height):
                flags.append("POSSIBLE_TWO_COLUMN")

            page_reports.append(
                PageReport(
                    page_number=page_num,
                    char_count=char_count,
                    image_count=image_count,
                    image_coverage=image_coverage,
                    table_count=table_count,
                    flags=flags,
                )
            )

        prose_chunks = chunk_text_segments(text_segments)
        all_chunks = sorted(
            prose_chunks + table_chunks,
            key=lambda c: (c.page_number, 0 if c.kind == "text" else 1),
        )

        report = GuidelineReport(
            pages=page_reports,
            flagged_page_count=sum(1 for p in page_reports if p.flags),
            total_tables=sum(p.table_count for p in page_reports),
            total_images=sum(p.image_count for p in page_reports),
        )
        return page_count, pages_text, all_chunks, report
    finally:
        doc.close()


def embed_in_batches(
    texts: Sequence[str],
    embedding_client: EmbeddingClient,
    model: str,
    batch_size: int = 64,
) -> list[bytes]:
    """Embed texts in batches of 64 and serialize as float32 bytes."""
    if not texts:
        return []
    blobs: list[bytes] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        vectors = embedding_client.embed(batch, model=model)
        if len(vectors) != len(batch):
            raise RuntimeError(
                f"Embedding provider returned {len(vectors)} vectors for batch of {len(batch)}."
            )
        for vec in vectors:
            arr = np.asarray(vec, dtype=np.float32)
            blobs.append(arr.tobytes())
    return blobs


def is_rate_limit_error(exc: Exception) -> bool:
    """Return True when an embedding error reflects provider rate/quota exhaustion."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "ratelimit" in name or "resource_exhausted" in msg or "429" in msg or "quota" in msg


def embed_chunks_gracefully(
    texts: Sequence[str],
    embedding_client: EmbeddingClient | None,
    model: str,
    batch_size: int = 64,
) -> tuple[list[bytes | None], str | None]:
    """Embed texts in batches, falling back cleanly to NULL blobs on missing client or quota limits."""
    if not texts:
        return [], None
    if embedding_client is None:
        return [None] * len(texts), (
            "Embedding API key not configured; stored with NULL embeddings (BM25 search is active)."
        )

    blobs: list[bytes | None] = [None] * len(texts)
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        try:
            vectors = embedding_client.embed(batch, model=model)
        except Exception as exc:
            if is_rate_limit_error(exc):
                return blobs, (
                    "Embedding provider quota/rate limit reached; stored unembedded chunks with NULL "
                    "vectors (BM25 search works immediately). Run 'Embed Pending' later once quota resets."
                )
            raise
        if len(vectors) != len(batch):
            raise RuntimeError(
                f"Embedding provider returned {len(vectors)} vectors for batch of {len(batch)}."
            )
        for offset, vec in enumerate(vectors):
            blobs[start + offset] = np.asarray(vec, dtype=np.float32).tobytes()

    return blobs, None


def ingest_guideline(
    conn: sqlite3.Connection,
    settings: Settings,
    pdf_bytes: bytes,
    filename: str,
    title: str,
    specialty: str,
    year: int,
    embedding_client: EmbeddingClient | None,
) -> tuple[str, int, int, GuidelineReport]:
    """Extract, chunk, embed, and store a guideline PDF in SQLite and disk."""
    guideline_id = str(uuid.uuid4())
    page_count, pages_text, draft_chunks, report = extract_pdf_document(pdf_bytes)

    embedding_blobs, _warning = embed_chunks_gracefully(
        [c.content for c in draft_chunks],
        embedding_client=embedding_client,
        model=settings.embedding_model,
        batch_size=64,
    )

    settings.pdfs_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = settings.pdfs_dir / f"{guideline_id}.pdf"
    pdf_path.write_bytes(pdf_bytes)

    created_at = datetime.now(timezone.utc).isoformat()
    try:
        conn.execute(
            """
            INSERT INTO guidelines (
                id, title, specialty, year, filename, page_count, chunk_count,
                embedding_model, report_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                guideline_id,
                title.strip(),
                specialty.strip(),
                year,
                filename,
                page_count,
                len(draft_chunks),
                settings.embedding_model,
                report.model_dump_json(),
                created_at,
            ),
        )

        conn.executemany(
            "INSERT INTO guideline_pages (guideline_id, page_number, text_content) VALUES (?, ?, ?)",
            [(guideline_id, pg, txt) for pg, txt in pages_text],
        )

        chunk_rows = []
        fts_rows = []
        for chunk, emb_blob in zip(draft_chunks, embedding_blobs):
            chunk_rows.append(
                (
                    chunk.id,
                    guideline_id,
                    chunk.page_number,
                    chunk.section_header,
                    chunk.kind,
                    chunk.content,
                    emb_blob,
                )
            )
            fts_rows.append((chunk.id, chunk.content, chunk.section_header))

        conn.executemany(
            """
            INSERT INTO chunks (
                id, guideline_id, page_number, section_header, kind, content, embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            chunk_rows,
        )
        conn.executemany(
            "INSERT INTO chunks_fts (chunk_id, content, section_header) VALUES (?, ?, ?)",
            fts_rows,
        )
    except Exception:
        if pdf_path.exists():
            pdf_path.unlink()
        raise

    return guideline_id, page_count, len(draft_chunks), report


def add_manual_note_with_status(
    conn: sqlite3.Connection,
    guideline_id: str,
    page_number: int,
    text: str,
    embedding_model: str,
    embedding_client: EmbeddingClient | None,
) -> tuple[ChunkOut, bool, str | None]:
    """Create, embed (or defer cleanly on quota/missing key), and index a manual_note chunk."""
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Note text cannot be empty.")

    row = conn.execute(
        "SELECT id, page_count FROM guidelines WHERE id = ?",
        (guideline_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"Guideline {guideline_id} not found.")
    if page_number < 1 or page_number > int(row["page_count"]):
        raise ValueError(f"Page number {page_number} out of range (1..{row['page_count']}).")

    # Inherit latest section_header from chunks on or before this page if available
    sec_row = conn.execute(
        """
        SELECT section_header FROM chunks
        WHERE guideline_id = ? AND page_number <= ? AND section_header != ''
        ORDER BY page_number DESC, rowid DESC LIMIT 1
        """,
        (guideline_id, page_number),
    ).fetchone()
    section_header = str(sec_row["section_header"]) if sec_row else "Manual Note"

    emb_blobs, warning = embed_chunks_gracefully(
        [clean_text],
        embedding_client=embedding_client,
        model=embedding_model,
        batch_size=64,
    )
    emb_blob = emb_blobs[0]
    embedded = emb_blob is not None

    chunk_id = str(uuid.uuid4())
    conn.execute(
        """
        INSERT INTO chunks (
            id, guideline_id, page_number, section_header, kind, content, embedding
        ) VALUES (?, ?, ?, ?, 'manual_note', ?, ?)
        """,
        (chunk_id, guideline_id, page_number, section_header, clean_text, emb_blob),
    )
    conn.execute(
        "INSERT INTO chunks_fts (chunk_id, content, section_header) VALUES (?, ?, ?)",
        (chunk_id, clean_text, section_header),
    )
    conn.execute(
        "UPDATE guidelines SET chunk_count = chunk_count + 1 WHERE id = ?",
        (guideline_id,),
    )

    chunk = ChunkOut(
        id=chunk_id,
        guideline_id=guideline_id,
        page_number=page_number,
        section_header=section_header,
        kind="manual_note",
        content=clean_text,
    )
    return chunk, embedded, warning


def add_manual_note(
    conn: sqlite3.Connection,
    guideline_id: str,
    page_number: int,
    text: str,
    embedding_model: str,
    embedding_client: EmbeddingClient | None,
) -> ChunkOut:
    """Create, embed (or defer cleanly on quota), and index a manual_note chunk for a guideline page."""
    chunk, _embedded, _warning = add_manual_note_with_status(
        conn=conn,
        guideline_id=guideline_id,
        page_number=page_number,
        text=text,
        embedding_model=embedding_model,
        embedding_client=embedding_client,
    )
    return chunk
