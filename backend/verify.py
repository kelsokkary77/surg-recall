"""Deterministic post-LLM citation and grounding verification."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from typing import Sequence

from backend.models import (
    ChunkKind,
    CitationInput,
    ConsultLLMOutput,
    ConsultResponse,
    VerificationSummary,
    VerifiedCitation,
    VerifiedDifferentialItem,
    VerifiedManagementAlgorithm,
    VerifiedPearlItem,
    VerifiedWorkupItem,
)

_QUOTE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u02bb": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
    }
)


def normalize_for_verification(text: str) -> str:
    """Normalize text for strict substring matching across PDF wrap/typography artifacts."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = re.sub(r"[\u00ad\u200b\u200c\u200d\ufeff]", "", cleaned)
    cleaned = cleaned.translate(_QUOTE_TRANSLATION)
    # Rejoin line-break hyphenation before flattening newlines into spaces
    cleaned = re.sub(r"([A-Za-z0-9])-\s*\r?\n\s*([A-Za-z0-9])", r"\1\2", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _fold_letter_hyphens(normalized_text: str) -> str:
    """Fold hyphens strictly between alphabetic characters (keeps numeric ranges intact)."""
    return re.sub(r"(?<=[a-z])\s*-\s*(?=[a-z])", "", normalized_text)


def is_excerpt_in_chunk(
    excerpt: str,
    chunk_content: str,
    *,
    min_words: int = 5,
    min_chars: int = 20,
) -> bool:
    """Return True iff normalized excerpt meets minimum length and appears in chunk content."""
    norm_excerpt = normalize_for_verification(excerpt)
    norm_chunk = normalize_for_verification(chunk_content)
    if not norm_excerpt or not norm_chunk:
        return False
    meaningful_words = [w for w in norm_excerpt.split() if any(ch.isalnum() for ch in w)]
    if len(meaningful_words) < min_words or len(norm_excerpt) < min_chars:
        return False
    if norm_excerpt in norm_chunk:
        return True
    folded_excerpt = _fold_letter_hyphens(norm_excerpt)
    if not folded_excerpt:
        return False
    return folded_excerpt in _fold_letter_hyphens(norm_chunk)


def _filter_evidence_ids(
    chunk_ids: Sequence[str],
    retrieved_ids: set[str],
) -> tuple[list[str], bool]:
    """Keep deduplicated chunk_ids present in retrieved_ids; flag ungrounded when empty."""
    kept: list[str] = []
    seen: set[str] = set()
    for cid in chunk_ids:
        if cid in retrieved_ids and cid not in seen:
            seen.add(cid)
            kept.append(cid)
    return kept, len(kept) == 0


def _format_verified_section(section_header: str, kind: str) -> tuple[str, bool]:
    is_manual = kind == "manual_note"
    clean_sec = section_header.strip()
    if not is_manual:
        return clean_sec, False
    if "(your note)" in clean_sec.lower():
        return clean_sec, True
    if not clean_sec or clean_sec.lower() == "manual note":
        return "(your note)", True
    return f"{clean_sec} (your note)", True


@dataclass
class VerifiedConsultResult:
    """Result of deterministic verification before wrapping into ConsultResponse."""

    ranked_differential: list[VerifiedDifferentialItem]
    discriminating_workup: list[VerifiedWorkupItem]
    management_algorithm: VerifiedManagementAlgorithm
    surgical_pearls_and_pitfalls: list[VerifiedPearlItem]
    citations: list[VerifiedCitation]
    insufficient_evidence: bool
    evidence_gap_note: str | None
    verification: VerificationSummary


def verify_citations_against_chunks(
    conn: sqlite3.Connection,
    raw_citations: Sequence[CitationInput],
    allowed_chunk_ids: Sequence[str],
) -> tuple[list[VerifiedCitation], dict[str, sqlite3.Row]]:
    """Verify citations as normalized substrings against retrieved SQLite chunks."""
    allowed_ids = {cid for cid in allowed_chunk_ids if cid}
    db_chunks: dict[str, sqlite3.Row] = {}
    if allowed_ids:
        placeholders = ",".join("?" for _ in allowed_ids)
        rows = conn.execute(
            f"""
            SELECT
                c.id,
                c.guideline_id,
                g.title AS guideline_title,
                c.page_number,
                c.section_header,
                c.kind,
                c.content
            FROM chunks c
            JOIN guidelines g ON g.id = c.guideline_id
            WHERE c.id IN ({placeholders})
            """,
            tuple(allowed_ids),
        ).fetchall()
        db_chunks = {str(r["id"]): r for r in rows}

    verified_citations: list[VerifiedCitation] = []
    seen_citation_keys: set[tuple[str, str]] = set()

    for cit in raw_citations:
        if cit.chunk_id not in allowed_ids:
            continue
        row = db_chunks.get(cit.chunk_id)
        if row is None:
            continue
        if not is_excerpt_in_chunk(cit.exact_excerpt, str(row["content"])):
            continue
        dedupe_key = (cit.chunk_id, normalize_for_verification(cit.exact_excerpt))
        if dedupe_key in seen_citation_keys:
            continue
        seen_citation_keys.add(dedupe_key)

        kind_val: ChunkKind = row["kind"]
        section_label, is_manual = _format_verified_section(str(row["section_header"] or ""), kind_val)
        verified_citations.append(
            VerifiedCitation(
                chunk_id=cit.chunk_id,
                exact_excerpt=cit.exact_excerpt.strip(),
                guideline_id=str(row["guideline_id"]),
                guideline_title=str(row["guideline_title"]),
                page_number=int(row["page_number"]),
                section=section_label,
                kind=kind_val,
                is_manual_note=is_manual,
            )
        )

    return verified_citations, db_chunks


def verify_consult_output(
    conn: sqlite3.Connection,
    raw_output: ConsultLLMOutput,
    retrieved_chunk_ids: Sequence[str],
) -> VerifiedConsultResult:
    """Verify citations and evidence IDs against DB provenance for retrieved chunks."""
    citations_returned = len(raw_output.citations)
    verified_citations, _db_chunks = verify_citations_against_chunks(
        conn=conn,
        raw_citations=raw_output.citations,
        allowed_chunk_ids=retrieved_chunk_ids,
    )

    valid_chunk_ids = {c.chunk_id for c in verified_citations}
    items_ungrounded = 0

    verified_diff: list[VerifiedDifferentialItem] = []
    for item in raw_output.ranked_differential:
        kept_ids, ungrounded = _filter_evidence_ids(item.evidence_chunk_ids, valid_chunk_ids)
        if ungrounded:
            items_ungrounded += 1
        verified_diff.append(
            VerifiedDifferentialItem(
                condition=item.condition.strip(),
                probability_tier=item.probability_tier,
                discriminating_features=item.discriminating_features.strip(),
                evidence_chunk_ids=kept_ids,
                ungrounded=ungrounded,
            )
        )

    verified_workup: list[VerifiedWorkupItem] = []
    for item in raw_output.discriminating_workup:
        kept_ids, ungrounded = _filter_evidence_ids(item.evidence_chunk_ids, valid_chunk_ids)
        if ungrounded:
            items_ungrounded += 1
        verified_workup.append(
            VerifiedWorkupItem(
                test=item.test.strip(),
                target_finding=item.target_finding.strip(),
                priority=item.priority,
                evidence_chunk_ids=kept_ids,
                ungrounded=ungrounded,
            )
        )

    mgmt_ids, mgmt_ungrounded = _filter_evidence_ids(
        raw_output.management_algorithm.evidence_chunk_ids,
        valid_chunk_ids,
    )
    if mgmt_ungrounded:
        items_ungrounded += 1
    verified_mgmt = VerifiedManagementAlgorithm(
        unstable_patient=raw_output.management_algorithm.unstable_patient.strip(),
        stable_patient=raw_output.management_algorithm.stable_patient.strip(),
        operative_trigger=raw_output.management_algorithm.operative_trigger.strip(),
        evidence_chunk_ids=mgmt_ids,
        ungrounded=mgmt_ungrounded,
    )

    verified_pearls: list[VerifiedPearlItem] = []
    for item in raw_output.surgical_pearls_and_pitfalls:
        kept_ids, ungrounded = _filter_evidence_ids(item.evidence_chunk_ids, valid_chunk_ids)
        if ungrounded:
            items_ungrounded += 1
        verified_pearls.append(
            VerifiedPearlItem(
                text=item.text.strip(),
                evidence_chunk_ids=kept_ids,
                ungrounded=ungrounded,
            )
        )

    insufficient = bool(raw_output.insufficient_evidence)
    gap_note = raw_output.evidence_gap_note.strip() if raw_output.evidence_gap_note else None
    if len(verified_citations) == 0:
        insufficient = True
        if not gap_note:
            gap_note = (
                "No citations survived verbatim verification against your retrieved guideline chunks."
            )

    summary = VerificationSummary(
        citations_returned=citations_returned,
        citations_verified=len(verified_citations),
        items_ungrounded=items_ungrounded,
    )
    return VerifiedConsultResult(
        ranked_differential=verified_diff,
        discriminating_workup=verified_workup,
        management_algorithm=verified_mgmt,
        surgical_pearls_and_pitfalls=verified_pearls,
        citations=verified_citations,
        insufficient_evidence=insufficient,
        evidence_gap_note=gap_note,
        verification=summary,
    )


def save_consult_history(
    conn: sqlite3.Connection,
    *,
    response: ConsultResponse,
    retrieved_chunk_ids: Sequence[str],
) -> None:
    """Persist full verified ConsultResponse to SQLite consult_history table."""
    conn.execute(
        """
        INSERT INTO consult_history (
            id, vignette, response_json, retrieved_chunk_ids_json, verification_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            response.consult_id,
            response.vignette,
            response.model_dump_json(),
            json.dumps(list(retrieved_chunk_ids)),
            response.verification.model_dump_json(),
            response.created_at,
        ),
    )
