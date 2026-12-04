"""Hybrid retrieval: safe FTS5 BM25 query sanitization, cached numpy vector search, and RRF."""

from __future__ import annotations

import math
import re
import sqlite3
import threading
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from backend.config import Settings
from backend.ingest import EmbeddingClient, is_rate_limit_error
from backend.models import ReindexNotice, SearchHit, SearchResponse


# Standard English stopwords + FTS5 operator words (lowercase).
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "hers",
        "him",
        "his",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "near",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "ours",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

FTS_OPERATORS: frozenset[str] = frozenset({"and", "or", "not", "near"})


def _extract_search_tokens(raw_query: str) -> list[str]:
    """Extract safe alphanumeric query tokens, dropping operators, stopwords, and 1-2 char lowercase tokens."""
    if not raw_query:
        return []

    raw_tokens = re.findall(r"[A-Za-z0-9]+", raw_query)
    kept: list[str] = []
    seen: set[str] = set()

    for tok in raw_tokens:
        lower = tok.lower()
        is_short_upper_acronym = tok.isupper() and any(c.isalpha() for c in tok) and len(tok) <= 6

        # Always drop FTS boolean keywords regardless of case
        if lower in FTS_OPERATORS:
            continue

        # Drop 1-2 letter lowercase tokens (e.g. "mg", "to", "a", "x")
        if tok.islower() and len(tok) <= 2:
            continue

        # Drop general stopwords unless it's a short uppercase medical acronym like "US"
        if lower in STOPWORDS and not (is_short_upper_acronym and lower == "us"):
            continue

        dedup_key = tok if is_short_upper_acronym else lower
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        kept.append(tok)

    return kept


def sanitize_fts_query(raw_query: str) -> str:
    """
    Convert arbitrary user text into a safe FTS5 MATCH expression.

    - Extracts alphanumeric tokens only (stripping quotes, operators, punctuation, parens, *, :)
    - Drops stopwords and 1-2 letter lowercase tokens
    - Preserves short uppercase acronyms (e.g., CBD, WBC, CT, US)
    - Double-quotes every surviving token and joins with OR
    """
    tokens = _extract_search_tokens(raw_query)
    return " OR ".join(f'"{tok}"' for tok in tokens)


_SEARCH_VARIANT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("appendicular", "appendiceal", "appendix"),
    ("appendicectomy", "appendectomy"),
    ("caecal", "cecal", "caecum", "cecum"),
    ("oesophageal", "esophageal", "oesophagus", "esophagus"),
    ("haemorrhoid", "hemorrhoid", "haemorrhoids", "hemorrhoids", "haemorrhoidal", "hemorrhoidal"),
    ("tumour", "tumor", "tumours", "tumors"),
    ("anaemia", "anemia"),
    ("oedema", "edema"),
    ("diarrhoea", "diarrhea"),
    ("faecal", "fecal"),
    ("ischemia", "ischaemia", "ischemic", "ischaemic"),
    ("haemorrhage", "hemorrhage", "haemorrhagic", "hemorrhagic"),
    ("biliary", "bile"),
    ("hepatic", "liver"),
    ("renal", "kidney"),
    ("gastric", "stomach"),
    ("colonic", "colon"),
    ("rectal", "rectum"),
    ("inguinal", "groin"),
    ("mammary", "breast"),
    ("duodenal", "duodenum"),
    ("pancreatic", "pancreas"),
    ("splenic", "spleen"),
    ("thyroidal", "thyroid"),
    ("diverticular", "diverticulitis", "diverticulosis"),
    ("perforated", "perforation"),
    ("strangulated", "strangulation"),
    ("incarcerated", "incarceration"),
    ("obstructed", "obstruction"),
    ("laparoscopic", "laparoscopy"),
    ("endoscopic", "endoscopy"),
)

_SEARCH_VARIANT_MAP: dict[str, tuple[str, ...]] = {
    term: group for group in _SEARCH_VARIANT_GROUPS for term in group
}


def _expand_search_token_variants(token: str) -> tuple[str, ...]:
    """Return morphological/surgical variants for a query token while preserving exact acronyms."""
    is_short_upper_acronym = token.isupper() and any(c.isalpha() for c in token) and len(token) <= 6
    if is_short_upper_acronym or token.isdigit():
        return (token,)

    lower = token.lower()
    # Preserve CamelCase/mixed-case identifiers verbatim
    has_internal_upper = any(c.isupper() for c in token[1:])
    if has_internal_upper:
        return (token,)

    variants: list[str] = [token]
    seen: set[str] = {lower}

    def _add(cand: str) -> None:
        c_low = cand.lower()
        if c_low and c_low not in seen:
            seen.add(c_low)
            variants.append(cand)

    mapped = _SEARCH_VARIANT_MAP.get(lower)
    if mapped:
        for item in mapped:
            _add(item)

    if len(lower) >= 3:
        if lower.endswith("ies") and len(lower) > 4:
            _add(lower[:-3] + "y")
        elif lower.endswith(("sses", "shes", "ches", "xes", "zes")) and len(lower) > 4:
            _add(lower[:-2])
        elif lower.endswith("s") and not lower.endswith(("ss", "us", "is", "as", "os")) and len(lower) > 3:
            _add(lower[:-1])

        is_adjective_or_mapped = bool(mapped) or lower.endswith(
            ("ic", "al", "ar", "ous", "ive", "ary", "ory", "ed", "ing")
        )
        if not is_adjective_or_mapped:
            if lower.endswith(("ss", "x", "z", "ch", "sh")):
                _add(lower + "es")
            elif len(lower) > 3 and lower.endswith("y") and lower[-2] not in "aeiou":
                _add(lower[:-1] + "ies")
            elif not lower.endswith("s"):
                _add(lower + "s")

    return tuple(variants)


def _format_fts_group(variants: Sequence[str]) -> str:
    quoted = " OR ".join(f'"{v}"' for v in variants)
    return f"({quoted})" if len(variants) > 1 else quoted


def _build_hybrid_fts_plan(raw_query: str) -> tuple[list[tuple[str, ...]], str, list[str]]:
    """Build variant-expanded term groups, display FTS query, and highlight terms for Library search."""
    tokens = _extract_search_tokens(raw_query)
    if not tokens:
        return [], "", []

    groups = [_expand_search_token_variants(tok) for tok in tokens]
    highlight_terms: list[str] = []
    seen_hl: set[str] = set()
    for group in groups:
        for term in group:
            key = term.lower()
            if key not in seen_hl:
                seen_hl.add(key)
                highlight_terms.append(term)

    if len(groups) == 1:
        display_query = _format_fts_group(groups[0])
    else:
        display_query = " AND ".join(_format_fts_group(g) for g in groups)

    return groups, display_query, highlight_terms


_CONSULT_STATS_OR_UNIT_NOISE: frozenset[str] = frozenset(
    {
        "hr",
        "bp",
        "rr",
        "ci",
        "sd",
        "vs",
        "mm",
        "cm",
        "mg",
        "dl",
        "ml",
        "bpm",
        "mmhg",
        "yr",
        "yrs",
        "yo",
    }
)

_CONSULT_TOKEN_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "rt": ("right",),
    "lt": ("left",),
    "pod": ("postoperative",),
    "wbc": ("WBC", "leukocytosis"),
    "dysuria": ("dysuria", "urinary"),
    "sbo": ("SBO", "small", "bowel", "obstruction"),
    "cbd": ("CBD", "common", "bile", "duct", "choledocholithiasis"),
    "acc": ("cholecystitis",),
    "alcd": ("diverticulitis",),
    "pid": ("pelvic", "inflammatory"),
}

_CONSULT_PHRASE_EXPANSIONS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(r"\b(?:rlq|rif|(?:right|rt)\s+(?:lower\s+quadrant|iliac\s+fossa))\b", re.IGNORECASE),
        ("RLQ", "RIF", "iliac", "fossa"),
    ),
    (
        re.compile(r"\b(?:llq|lif|(?:left|lt)\s+(?:lower\s+quadrant|iliac\s+fossa))\b", re.IGNORECASE),
        ("LLQ", "LIF", "iliac", "fossa"),
    ),
    (
        re.compile(r"\b(?:ruq|(?:right|rt)\s+upper\s+quadrant)\b", re.IGNORECASE),
        ("RUQ", "biliary"),
    ),
    (
        re.compile(r"\b(?:luq|(?:left|lt)\s+upper\s+quadrant)\b", re.IGNORECASE),
        ("LUQ",),
    ),
)

_CONSULT_AGE_SEX_RE = re.compile(r"^\d{1,3}[mf]$", re.IGNORECASE)


def _extract_consult_vital_terms(raw_query: str) -> list[str]:
    """Translate vitals values into clinical keywords so bare numbers/stats labels don't mislead BM25."""
    extras: list[str] = []
    for m in re.finditer(r"\bhr\s*[:=]?\s*(\d{2,3})\b", raw_query, re.IGNORECASE):
        val = int(m.group(1))
        if val >= 100:
            extras.append("tachycardia")
        elif val <= 50:
            extras.append("bradycardia")
    for m in re.finditer(r"\b(?:bp|sbp)\s*[:=]?\s*(\d{2,3})(?:/\d{2,3})?\b", raw_query, re.IGNORECASE):
        if int(m.group(1)) < 90:
            extras.extend(("hypotension", "shock"))
    for m in re.finditer(r"\b(?:temp|temperature)\s*[:=]?\s*(\d{2}(?:\.\d+)?)\b", raw_query, re.IGNORECASE):
        if float(m.group(1)) >= 38.0:
            extras.append("fever")
    for m in re.finditer(r"\bwbc\s*[:=]?\s*(\d+(?:\.\d+)?)\b", raw_query, re.IGNORECASE):
        val = float(m.group(1))
        if val >= 11.0 or val < 4.0:
            extras.append("leukocytosis")
    return extras


def build_consult_fts_query(raw_query: str) -> str:
    """
    Build a safer clinical FTS5 OR-query from a de-identified consult vignette.

    Strips bare vitals/age integers and statistical acronyms (`HR`, `RR`, `CI`) that
    frequently match research tables, translates clinical shorthand (`RT` -> `right`,
    `HR >= 100` -> `tachycardia`), and expands anatomical quadrant abbreviations.
    """
    if not raw_query or not raw_query.strip():
        return ""

    # Strip boilerplate "CT findings:" label word while keeping the modality token
    normalized = re.sub(
        r"\b(ct|us|ultrasound|mri)\s+findings\s*:",
        r"\1 ",
        raw_query,
        flags=re.IGNORECASE,
    )

    kept: list[str] = []
    seen: set[str] = set()

    def _add_token(tok: str) -> None:
        lower = tok.lower()
        is_short_upper = tok.isupper() and any(c.isalpha() for c in tok) and len(tok) <= 6
        key = tok if is_short_upper else lower
        if key not in seen:
            seen.add(key)
            kept.append(f'"{tok}"')

    raw_tokens = re.findall(r"[A-Za-z0-9]+", normalized)
    for tok in raw_tokens:
        lower = tok.lower()
        is_short_upper = tok.isupper() and any(c.isalpha() for c in tok) and len(tok) <= 6

        if lower in FTS_OPERATORS or lower in _CONSULT_STATS_OR_UNIT_NOISE:
            continue
        if tok.isdigit() or _CONSULT_AGE_SEX_RE.match(tok):
            continue
        if tok.islower() and len(tok) <= 2:
            continue
        if lower in STOPWORDS and not (is_short_upper and lower == "us"):
            continue

        expansions = _CONSULT_TOKEN_EXPANSIONS.get(lower)
        if expansions:
            for exp in expansions:
                _add_token(exp)
        else:
            _add_token(tok)

    for extra in _extract_consult_vital_terms(normalized):
        _add_token(extra)

    for pattern, phrase_tokens in _CONSULT_PHRASE_EXPANSIONS:
        if pattern.search(normalized):
            for pt in phrase_tokens:
                _add_token(pt)

    return " OR ".join(kept)


@dataclass
class CachedVectorIndex:
    """In-memory normalized float32 embedding matrix and parallel chunk metadata."""

    embedding_model: str
    matrix: np.ndarray  # shape (N, D), float32, L2-normalized rows
    meta: list[dict[str, Any]]


class VectorIndexCache:
    """Thread-safe cache over SQLite chunk embeddings for the active EMBEDDING_MODEL."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cached: Optional[CachedVectorIndex] = None

    def invalidate(self) -> None:
        """Clear cached matrix; call on upload, delete, or manual note."""
        with self._lock:
            self._cached = None

    def get_or_build(self, conn: sqlite3.Connection, embedding_model: str) -> CachedVectorIndex:
        """Return cached index for embedding_model, rebuilding from SQLite if empty or stale."""
        with self._lock:
            if self._cached is not None and self._cached.embedding_model == embedding_model:
                return self._cached

            rows = conn.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    c.guideline_id,
                    g.title AS guideline_title,
                    g.specialty,
                    g.year,
                    c.page_number,
                    c.section_header,
                    c.kind,
                    c.content,
                    c.embedding
                FROM chunks c
                JOIN guidelines g ON g.id = c.guideline_id
                WHERE g.embedding_model = ? AND c.embedding IS NOT NULL
                ORDER BY c.rowid ASC
                """,
                (embedding_model,),
            ).fetchall()

            vectors: list[np.ndarray] = []
            meta: list[dict[str, Any]] = []
            expected_dim: Optional[int] = None

            for r in rows:
                blob = r["embedding"]
                if not blob:
                    continue
                vec = np.frombuffer(blob, dtype=np.float32)
                if vec.size == 0:
                    continue
                if expected_dim is None:
                    expected_dim = int(vec.size)
                elif int(vec.size) != expected_dim:
                    continue

                norm = float(np.linalg.norm(vec))
                normed = (vec / norm) if norm > 0.0 else vec
                vectors.append(normed.astype(np.float32, copy=False))
                meta.append(
                    {
                        "chunk_id": r["chunk_id"],
                        "guideline_id": r["guideline_id"],
                        "guideline_title": r["guideline_title"],
                        "specialty": r["specialty"],
                        "year": int(r["year"]),
                        "page_number": int(r["page_number"]),
                        "section_header": r["section_header"],
                        "kind": r["kind"],
                        "content": r["content"],
                    }
                )

            if vectors:
                matrix = np.vstack(vectors).astype(np.float32, copy=False)
            else:
                matrix = np.empty((0, 0), dtype=np.float32)

            self._cached = CachedVectorIndex(
                embedding_model=embedding_model,
                matrix=matrix,
                meta=meta,
            )
            return self._cached


def rrf_fuse(
    bm25_hits: Sequence[SearchHit],
    vector_hits: Sequence[SearchHit],
    k: int = 60,
    limit: Optional[int] = None,
) -> list[SearchHit]:
    """Combine BM25 and vector ranked lists using Reciprocal Rank Fusion (k=60)."""
    combined: dict[str, SearchHit] = {}
    scores: dict[str, float] = {}

    for rank, hit in enumerate(bm25_hits, start=1):
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + (1.0 / (k + rank))
        combined[hit.chunk_id] = hit.model_copy(update={"bm25_rank": rank})

    for rank, hit in enumerate(vector_hits, start=1):
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + (1.0 / (k + rank))
        existing = combined.get(hit.chunk_id)
        if existing is None:
            combined[hit.chunk_id] = hit.model_copy(update={"vector_rank": rank})
        else:
            combined[hit.chunk_id] = existing.model_copy(
                update={
                    "cosine_score": hit.cosine_score,
                    "vector_rank": rank,
                }
            )

    fused: list[SearchHit] = []
    for chunk_id, hit in combined.items():
        fused.append(hit.model_copy(update={"rrf_score": round(scores[chunk_id], 8)}))

    fused.sort(
        key=lambda h: (
            -(h.rrf_score or 0.0),
            min(h.bm25_rank or 10**9, h.vector_rank or 10**9),
            -(h.cosine_score if h.cosine_score is not None else -1.0),
            h.bm25_rank or 10**9,
            -(h.bm25_score if h.bm25_score is not None else -1.0),
            h.chunk_id,
        )
    )
    if limit is not None:
        return fused[:limit]
    return fused


def get_reindexed_notices(conn: sqlite3.Connection, active_model: str) -> list[ReindexNotice]:
    """Return guidelines whose stored embedding_model differs from the configured model."""
    rows = conn.execute(
        """
        SELECT id, title, embedding_model
        FROM guidelines
        WHERE embedding_model != ?
        ORDER BY created_at DESC
        """,
        (active_model,),
    ).fetchall()
    return [
        ReindexNotice(
            id=r["id"],
            title=r["title"],
            stored_embedding_model=r["embedding_model"],
            active_embedding_model=active_model,
        )
        for r in rows
    ]


def bm25_search(
    conn: sqlite3.Connection,
    sanitized_query: str,
    specialty: Optional[str] = None,
    limit: int = 20,
) -> list[SearchHit]:
    """Run FTS5 BM25 query over chunks_fts with optional specialty filtering."""
    if not sanitized_query:
        return []

    params: list[Any] = [sanitized_query]
    specialty_clause = ""
    if specialty and specialty.strip() and specialty.strip().lower() != "all":
        specialty_clause = "AND LOWER(g.specialty) = LOWER(?)"
        params.append(specialty.strip())
    params.append(limit)

    rows = conn.execute(
        f"""
        SELECT
            c.id AS chunk_id,
            c.guideline_id,
            g.title AS guideline_title,
            g.specialty,
            g.year,
            c.page_number,
            c.section_header,
            c.kind,
            c.content,
            -bm25(chunks_fts) AS bm25_score
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.chunk_id
        JOIN guidelines g ON g.id = c.guideline_id
        WHERE chunks_fts MATCH ?
        {specialty_clause}
        ORDER BY bm25(chunks_fts) ASC
        LIMIT ?
        """,
        params,
    ).fetchall()

    return [
        SearchHit(
            chunk_id=r["chunk_id"],
            guideline_id=r["guideline_id"],
            guideline_title=r["guideline_title"],
            specialty=r["specialty"],
            year=int(r["year"]),
            page_number=int(r["page_number"]),
            section_header=r["section_header"],
            kind=r["kind"],
            content=r["content"],
            bm25_score=round(float(r["bm25_score"]), 6),
            bm25_rank=idx,
        )
        for idx, r in enumerate(rows, start=1)
    ]


def vector_search(
    conn: sqlite3.Connection,
    index_cache: VectorIndexCache,
    query_embedding: Sequence[float],
    active_embedding_model: str,
    specialty: Optional[str] = None,
    limit: int = 20,
    min_cosine: float = 0.0,
) -> list[SearchHit]:
    """Run cosine similarity search against cached float32 embeddings."""
    cached = index_cache.get_or_build(conn, active_embedding_model)
    if cached.matrix.size == 0 or not cached.meta:
        return []

    q_vec = np.asarray(query_embedding, dtype=np.float32)
    q_norm = float(np.linalg.norm(q_vec))
    if q_norm == 0.0 or q_vec.shape[0] != cached.matrix.shape[1]:
        return []
    q_unit = q_vec / q_norm

    scores = cached.matrix @ q_unit  # Cosine similarity for normalized rows

    norm_specialty = specialty.strip().lower() if specialty else ""
    filter_specialty = bool(norm_specialty and norm_specialty != "all")

    indices = np.argsort(-scores, kind="stable")
    hits: list[SearchHit] = []
    for idx in indices:
        score = float(scores[int(idx)])
        if score < min_cosine:
            break
        m = cached.meta[int(idx)]
        if filter_specialty and m["specialty"].strip().lower() != norm_specialty:
            continue
        hits.append(
            SearchHit(
                chunk_id=m["chunk_id"],
                guideline_id=m["guideline_id"],
                guideline_title=m["guideline_title"],
                specialty=m["specialty"],
                year=m["year"],
                page_number=m["page_number"],
                section_header=m["section_header"],
                kind=m["kind"],
                content=m["content"],
                cosine_score=round(score, 6),
                vector_rank=len(hits) + 1,
            )
        )
        if len(hits) >= limit:
            break

    return hits


@dataclass
class ConsultRetrievalResult:
    """Retrieval output for consult: fused top-K chunks plus pre-threshold best cosine."""

    retrieved_chunks: list[SearchHit]
    best_cosine: Optional[float]
    re_index_needed_guidelines: list[ReindexNotice]
    sanitized_fts_query: str
    retrieval_warning: Optional[str] = None


_MANAGEMENT_FTS_QUERY = (
    '"antibiotic" OR "antibiotics" OR "operative" OR "laparoscopic" '
    'OR "surgery" OR "drainage" OR "treatment" OR "therapy"'
)


def _enrich_with_dominant_management_chunks(
    conn: sqlite3.Connection,
    fused_hits: list[SearchHit],
    top_k: int,
) -> list[SearchHit]:
    """Ensure symptom-led queries also surface treatment/operative chunks from the primary guideline."""
    if top_k < 6 or len(fused_hits) < 2:
        return fused_hits

    counts: dict[str, int] = {}
    for hit in fused_hits[:5]:
        counts[hit.guideline_id] = counts.get(hit.guideline_id, 0) + 1
    dominant_gid = max(counts, key=lambda gid: counts[gid])
    if counts[dominant_gid] < 2:
        return fused_hits

    reserve_slots = 2
    primary_keep = max(1, top_k - reserve_slots)
    primary = list(fused_hits[:primary_keep])
    seen_ids = {h.chunk_id for h in primary}

    # Protect the top-cosine vector hit from eviction if RRF ranked it in the tail slots
    best_cos = max((h.cosine_score for h in fused_hits if h.cosine_score is not None), default=None)
    protected_tail: list[SearchHit] = []
    if best_cos is not None and not any(h.cosine_score == best_cos for h in primary):
        for tail_hit in fused_hits[primary_keep:]:
            if tail_hit.cosine_score == best_cos and tail_hit.chunk_id not in seen_ids:
                protected_tail.append(tail_hit)
                seen_ids.add(tail_hit.chunk_id)
                break

    rows = conn.execute(
        """
        SELECT
            c.id AS chunk_id,
            c.guideline_id,
            g.title AS guideline_title,
            g.specialty,
            g.year,
            c.page_number,
            c.section_header,
            c.kind,
            c.content,
            -bm25(chunks_fts) AS bm25_score
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.chunk_id
        JOIN guidelines g ON g.id = c.guideline_id
        WHERE chunks_fts MATCH ?
          AND c.guideline_id = ?
          AND c.page_number > 1
          AND LENGTH(c.content) >= 250
          AND c.content NOT LIKE '%| Key questions |%'
        ORDER BY bm25(chunks_fts) ASC
        LIMIT 6
        """,
        (_MANAGEMENT_FTS_QUERY, dominant_gid),
    ).fetchall()

    tail_by_id = {h.chunk_id: h for h in fused_hits[primary_keep:]}
    additions: list[SearchHit] = []
    for r in rows:
        cid = r["chunk_id"]
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        if cid in tail_by_id:
            additions.append(tail_by_id[cid])
        else:
            additions.append(
                SearchHit(
                    chunk_id=cid,
                    guideline_id=r["guideline_id"],
                    guideline_title=r["guideline_title"],
                    specialty=r["specialty"],
                    year=int(r["year"]),
                    page_number=int(r["page_number"]),
                    section_header=r["section_header"],
                    kind=r["kind"],
                    content=r["content"],
                    bm25_score=round(float(r["bm25_score"]), 6),
                )
            )
        if len(additions) >= reserve_slots:
            break

    max_primary = max(1, top_k - len(protected_tail) - len(additions))
    result = primary[:max_primary] + protected_tail + additions
    used_ids = {h.chunk_id for h in result}
    for h in primary[max_primary:] + fused_hits[primary_keep:]:
        if len(result) >= top_k:
            break
        if h.chunk_id not in used_ids:
            used_ids.add(h.chunk_id)
            result.append(h)
    return result[:top_k]


def _embed_query_or_warn(
    query: str,
    settings: Settings,
    embedding_client: EmbeddingClient,
) -> tuple[list[list[float]], Optional[str]]:
    """Embed a query string or fall back cleanly on provider rate/quota limits."""
    try:
        return embedding_client.embed([query], model=settings.embedding_model), None
    except Exception as exc:
        if not is_rate_limit_error(exc):
            raise
        return [], (
            f"Vector embedding quota exceeded ({settings.embedding_model}); "
            "using BM25 keyword retrieval only (MIN_COSINE floor bypassed)."
        )


def consult_retrieve(
    conn: sqlite3.Connection,
    index_cache: VectorIndexCache,
    query: str,
    settings: Settings,
    embedding_client: Optional[EmbeddingClient],
    specialty: Optional[str] = None,
) -> ConsultRetrievalResult:
    """Retrieve BM25 top 15 + vector top 15, fuse with RRF, keep TOP_K, and track best cosine."""
    clean_query = query.strip()
    top_k = max(1, settings.top_k)
    candidate_limit = 15
    sanitized = build_consult_fts_query(clean_query)
    re_index_notices = get_reindexed_notices(conn, settings.embedding_model)

    if not clean_query:
        return ConsultRetrievalResult(
            retrieved_chunks=[],
            best_cosine=None,
            re_index_needed_guidelines=re_index_notices,
            sanitized_fts_query=sanitized,
        )

    bm25_hits = bm25_search(conn, sanitized, specialty=specialty, limit=candidate_limit)

    raw_vector_hits: list[SearchHit] = []
    cached = index_cache.get_or_build(conn, settings.embedding_model)
    best_cosine: Optional[float] = 0.0 if cached.matrix.size > 0 else None
    retrieval_warning: Optional[str] = None

    if cached.matrix.size > 0 and embedding_client is not None:
        q_vectors, retrieval_warning = _embed_query_or_warn(clean_query, settings, embedding_client)
        if retrieval_warning is not None:
            best_cosine = None
        if q_vectors:
            raw_vector_hits = vector_search(
                conn=conn,
                index_cache=index_cache,
                query_embedding=q_vectors[0],
                active_embedding_model=settings.embedding_model,
                specialty=specialty,
                limit=candidate_limit,
                min_cosine=0.0,
            )
            if raw_vector_hits and raw_vector_hits[0].cosine_score is not None:
                best_cosine = raw_vector_hits[0].cosine_score

    filtered_vector_hits = [
        h for h in raw_vector_hits if (h.cosine_score or 0.0) >= settings.min_cosine
    ]
    fused_hits = rrf_fuse(bm25_hits, filtered_vector_hits, k=60, limit=top_k)

    # Always return retrieved chunks even when cosine floor filters out vector candidates
    if not fused_hits and raw_vector_hits:
        fused_hits = rrf_fuse(bm25_hits, raw_vector_hits, k=60, limit=top_k)
    elif fused_hits and raw_vector_hits:
        raw_cos_by_id = {
            h.chunk_id: h.cosine_score for h in raw_vector_hits if h.cosine_score is not None
        }
        fused_hits = [
            h.model_copy(update={"cosine_score": raw_cos_by_id[h.chunk_id]})
            if h.cosine_score is None and h.chunk_id in raw_cos_by_id
            else h
            for h in fused_hits
        ]

    in_scope_for_enrichment = (
        retrieval_warning is not None
        or settings.min_cosine <= 0.0
        or (best_cosine is not None and best_cosine >= settings.min_cosine)
    )
    if fused_hits and in_scope_for_enrichment:
        fused_hits = _enrich_with_dominant_management_chunks(conn, fused_hits, top_k=top_k)

    return ConsultRetrievalResult(
        retrieved_chunks=fused_hits,
        best_cosine=best_cosine,
        re_index_needed_guidelines=re_index_notices,
        sanitized_fts_query=sanitized,
        retrieval_warning=retrieval_warning,
    )


def _compile_group_regex(variants: Sequence[str]) -> re.Pattern[str]:
    escaped = "|".join(re.escape(v) for v in sorted(variants, key=len, reverse=True))
    return re.compile(rf"\b(?:{escaped})\b", re.IGNORECASE)


def _score_tier1_hit(
    hit: SearchHit,
    group_regexes: Sequence[re.Pattern[str]],
    proximity_regexes: Sequence[re.Pattern[str]],
) -> tuple[int, int, float, str]:
    """Rank all-term hits by proximity phrase match, title match, then BM25 score."""
    body = f"{hit.section_header}\n{hit.content}"
    phrase_hits = sum(1 for pat in proximity_regexes if pat.search(body))
    title_hits = sum(1 for pat in group_regexes if pat.search(hit.guideline_title))
    return (-phrase_hits, -title_hits, -(hit.bm25_score or 0.0), hit.chunk_id)


def _tiered_bm25_search(
    conn: sqlite3.Connection,
    groups: Sequence[tuple[str, ...]],
    specialty: Optional[str] = None,
    limit: int = 20,
) -> tuple[list[SearchHit], list[SearchHit], str]:
    """
    Execute coverage-aware BM25 search:
    - Tier 1 requires all query term groups (AND) and boosts adjacent/title matches.
    - Tier 2 fills remaining slots with partial/OR matches ordered by matched group count
      and group rarity (IDF) so generic single words cannot drown out specific medical terms.

    Returns (all_bm25_hits, rrf_bm25_hits, effective_fts_query).
    """
    if not groups:
        return [], [], ""

    if len(groups) == 1:
        single_expr = _format_fts_group(groups[0])
        hits = bm25_search(conn, single_expr, specialty=specialty, limit=limit)
        return hits, hits, single_expr

    and_expr = " AND ".join(_format_fts_group(g) for g in groups)
    group_regexes = [_compile_group_regex(g) for g in groups]
    proximity_regexes: list[re.Pattern[str]] = []
    for i in range(len(groups) - 1):
        left = "|".join(re.escape(v) for v in sorted(groups[i], key=len, reverse=True))
        right = "|".join(re.escape(v) for v in sorted(groups[i + 1], key=len, reverse=True))
        proximity_regexes.append(
            re.compile(rf"\b(?:{left})\W+(?:\w+\W+){{0,2}}(?:{right})\b", re.IGNORECASE)
        )

    tier1_raw = bm25_search(conn, and_expr, specialty=specialty, limit=limit)
    tier1_sorted = sorted(
        tier1_raw,
        key=lambda h: _score_tier1_hit(h, group_regexes, proximity_regexes),
    )
    tier1_hits = [
        h.model_copy(update={"bm25_rank": idx}) for idx, h in enumerate(tier1_sorted, start=1)
    ]

    if len(tier1_hits) >= limit:
        return tier1_hits, tier1_hits, and_expr

    # Tier 2: collect per-group and OR candidates, then rank by coverage and IDF specificity
    seen_ids = {h.chunk_id for h in tier1_hits}
    total_docs_row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
    total_docs = max(1, int(total_docs_row["cnt"]) if total_docs_row else 1)

    group_info: list[tuple[int, str, float, int]] = []
    for idx, grp in enumerate(groups):
        g_expr = _format_fts_group(grp)
        df_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM chunks_fts WHERE chunks_fts MATCH ?",
            (g_expr,),
        ).fetchone()
        df = max(0, int(df_row["cnt"]) if df_row else 0)
        idf = math.log((total_docs + 1.0) / (df + 0.5))
        group_info.append((idx, g_expr, idf, df))

    # Query rarest groups first so common terms (e.g. "mass") never starve rare terms ("appendicular")
    pool_by_id: dict[str, SearchHit] = {}
    for _idx, g_expr, _idf, _df in sorted(group_info, key=lambda item: item[3]):
        for h in bm25_search(conn, g_expr, specialty=specialty, limit=limit):
            if h.chunk_id not in seen_ids and h.chunk_id not in pool_by_id:
                pool_by_id[h.chunk_id] = h

    or_expr = " OR ".join(_format_fts_group(g) for g in groups)
    for h in bm25_search(conn, or_expr, specialty=specialty, limit=limit):
        if h.chunk_id not in seen_ids and h.chunk_id not in pool_by_id:
            pool_by_id[h.chunk_id] = h

    scored_tier2: list[tuple[int, float, int, float, str, SearchHit]] = []
    idf_by_idx = {idx: idf for idx, _expr, idf, _df in group_info}
    min_df = min((df for _idx, _expr, _idf, df in group_info if df > 0), default=1)
    max_single_idf = max(idf_by_idx.values(), default=0.0)

    for cid, h in pool_by_id.items():
        haystack = f"{h.guideline_title}\n{h.section_header}\n{h.content}"
        matched_idxs = [i for i, pat in enumerate(group_regexes) if pat.search(haystack)]
        title_hits = sum(1 for pat in group_regexes if pat.search(h.guideline_title))
        idf_sum = sum(idf_by_idx[i] for i in matched_idxs)
        scored_tier2.append(
            (
                -len(matched_idxs),
                -round(idf_sum, 6),
                -title_hits,
                -(h.bm25_score or 0.0),
                cid,
                h,
            )
        )

    scored_tier2.sort(key=lambda item: item[:5])
    remaining = max(0, limit - len(tier1_hits))
    tier2_hits: list[SearchHit] = []
    rrf_tier2_hits: list[SearchHit] = []

    for offset, (_neg_cov, neg_idf, _neg_title, _neg_bm25, _cid, hit) in enumerate(
        scored_tier2[:remaining], start=1
    ):
        ranked_hit = hit.model_copy(update={"bm25_rank": len(tier1_hits) + offset})
        tier2_hits.append(ranked_hit)
        matched_cov = -_neg_cov
        matched_idf = -neg_idf
        # Exclude single-term fallback hits on generic high-frequency words from RRF
        # whenever all-term hits exist or a much rarer term exists in the query.
        is_generic_single_term = (
            matched_cov <= 1
            and (
                len(tier1_hits) >= 3
                or (max_single_idf - matched_idf >= 1.0 and min_df > 0)
            )
        )
        if not is_generic_single_term:
            rrf_tier2_hits.append(ranked_hit)

    all_hits = tier1_hits + tier2_hits
    rrf_hits = tier1_hits + rrf_tier2_hits
    effective_query = and_expr if tier1_hits else or_expr
    return all_hits, rrf_hits, effective_query


def _apply_phrase_boost(
    fused_hits: list[SearchHit],
    groups: Sequence[tuple[str, ...]],
    limit: int,
    phrase_bonus: float = 0.004,
) -> list[SearchHit]:
    """Boost fused hits that contain the query's consecutive term groups in proximity."""
    if len(groups) < 2 or len(fused_hits) < 2:
        return fused_hits[:limit]

    proximity_regexes: list[re.Pattern[str]] = []
    for i in range(len(groups) - 1):
        left = "|".join(re.escape(v) for v in sorted(groups[i], key=len, reverse=True))
        right = "|".join(re.escape(v) for v in sorted(groups[i + 1], key=len, reverse=True))
        proximity_regexes.append(
            re.compile(rf"\b(?:{left})\W+(?:\w+\W+){{0,2}}(?:{right})\b", re.IGNORECASE)
        )

    boosted: list[SearchHit] = []
    for hit in fused_hits:
        haystack = f"{hit.guideline_title}\n{hit.section_header}\n{hit.content}"
        phrase_matches = sum(1 for pat in proximity_regexes if pat.search(haystack))
        if phrase_matches > 0:
            new_rrf = round((hit.rrf_score or 0.0) + phrase_bonus * phrase_matches, 8)
            boosted.append(hit.model_copy(update={"rrf_score": new_rrf}))
        else:
            boosted.append(hit)

    boosted.sort(
        key=lambda h: (
            -(h.rrf_score or 0.0),
            min(h.bm25_rank or 10**9, h.vector_rank or 10**9),
            -(h.cosine_score if h.cosine_score is not None else -1.0),
            h.bm25_rank or 10**9,
            h.chunk_id,
        )
    )
    return boosted[:limit]


def hybrid_search(
    conn: sqlite3.Connection,
    index_cache: VectorIndexCache,
    query: str,
    settings: Settings,
    embedding_client: Optional[EmbeddingClient],
    specialty: Optional[str] = None,
    top_k: Optional[int] = None,
) -> SearchResponse:
    """Execute BM25 + vector search and return individual and RRF-fused rankings."""
    clean_query = query.strip()
    limit = top_k or settings.top_k
    candidate_limit = max(limit * 4, 20)

    groups, display_fts_query, highlight_terms = _build_hybrid_fts_plan(clean_query)
    re_index_notices = get_reindexed_notices(conn, settings.embedding_model)

    if not clean_query:
        return SearchResponse(
            query=query,
            specialty=specialty,
            sanitized_fts_query=display_fts_query,
            highlight_terms=highlight_terms,
            active_embedding_model=settings.embedding_model,
            re_index_needed_guidelines=re_index_notices,
        )

    bm25_hits, rrf_bm25_hits, effective_fts_query = _tiered_bm25_search(
        conn=conn,
        groups=groups,
        specialty=specialty,
        limit=candidate_limit,
    )

    vector_hits: list[SearchHit] = []
    cached = index_cache.get_or_build(conn, settings.embedding_model)
    if cached.matrix.size > 0 and embedding_client is not None:
        q_vectors, _ = _embed_query_or_warn(clean_query, settings, embedding_client)
        if q_vectors:
            vector_hits = vector_search(
                conn=conn,
                index_cache=index_cache,
                query_embedding=q_vectors[0],
                active_embedding_model=settings.embedding_model,
                specialty=specialty,
                limit=candidate_limit,
                min_cosine=settings.min_cosine,
            )

    fused_hits = rrf_fuse(rrf_bm25_hits, vector_hits, k=60, limit=None)
    fused_hits = _apply_phrase_boost(fused_hits, groups=groups, limit=limit)
    return SearchResponse(
        query=query,
        specialty=specialty,
        sanitized_fts_query=effective_fts_query or display_fts_query,
        highlight_terms=highlight_terms,
        active_embedding_model=settings.embedding_model,
        bm25_hits=bm25_hits[:limit],
        vector_hits=vector_hits[:limit],
        fused_hits=fused_hits,
        re_index_needed_guidelines=re_index_notices,
    )
