"""Phase 4 Surgical Cases directory and strictly verified Pre-Op / Post-Op checklists."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import sqlite3
from typing import Any, Optional, Sequence
import uuid

from backend.config import Settings
from backend.consult import ConsultLLMClient, call_structured_json, format_chunks_context
from backend.ingest import EmbeddingClient
from backend.models import (
    CaseChecklistItemOut,
    CaseChecklistLLMOutput,
    CaseChecklistResponse,
    CaseChecklistSectionOut,
    CasePhase,
    SearchHit,
    SurgicalCaseCreateRequest,
    SurgicalCaseListResponse,
    SurgicalCaseOut,
    VerificationSummary,
)
from backend.rag import VectorIndexCache, bm25_search, build_consult_fts_query, consult_retrieve
from backend.verify import verify_citations_against_chunks


DEFAULT_SURGICAL_CASES: tuple[tuple[str, str, str, str, int], ...] = (
    (
        "case-cholecystectomy",
        "Laparoscopic Cholecystectomy",
        "Hepatobiliary",
        "cholecystitis cholecystectomy Tokyo TG18 calculous biliary bile duct CBD antibiotic",
        10,
    ),
    (
        "case-appendectomy",
        "Appendectomy (Acute Appendicitis)",
        "Emergency GS",
        "appendicitis appendectomy perforation complicated uncomplicated interval antibiotic WSES Jerusalem",
        20,
    ),
    (
        "case-hernia-repair",
        "Groin & Abdominal Wall Hernia Repair",
        "Hernia",
        "hernia inguinal femoral incisional mesh strangulation incarceration HerniaSurge WSES",
        30,
    ),
    (
        "case-sleeve-gastrectomy",
        "Laparoscopic Sleeve Gastrectomy (LSG)",
        "Bariatric",
        "sleeve gastrectomy LSG staple line leak tachycardia angle of His bariatric",
        40,
    ),
    (
        "case-rygb",
        "Roux-en-Y Gastric Bypass (RYGB)",
        "Bariatric",
        "RYGB gastric bypass internal hernia Petersen mesenteric defect tachycardia bariatric",
        50,
    ),
    (
        "case-asbo",
        "Adhesive SBO / Exploratory Laparotomy",
        "Emergency GS",
        "adhesive small bowel obstruction ASBO gastrografin water soluble nonoperative surgery Bologna",
        60,
    ),
    (
        "case-colorectal-resection",
        "Colorectal Resection / Hartmann's",
        "Colorectal",
        "diverticulitis Hinchey colorectal cancer obstruction Hartmann anastomotic leak resection",
        70,
    ),
    (
        "case-ppu-repair",
        "Perforated Peptic Ulcer Repair",
        "Upper GI",
        "perforated peptic ulcer Graham patch pneumoperitoneum Boey PPI Helicobacter",
        80,
    ),
    (
        "case-pancreatitis",
        "Pancreatic Necrosectomy / Source Control",
        "Hepatobiliary",
        "acute pancreatitis infected necrosis step-up necrosectomy drainage biliary antibiotic",
        90,
    ),
    (
        "case-anorectal-sepsis",
        "Anorectal Abscess & Fournier's I&D",
        "Colorectal",
        "anorectal perianal abscess Fournier necrotizing debridement fistula haemorrhoids",
        100,
    ),
    (
        "case-thyroidectomy",
        "Thyroidectomy / Goitre Surgery",
        "Other",
        "thyroid goitre thyroidectomy recurrent laryngeal nerve hypocalcaemia haematoma airway",
        110,
    ),
    (
        "case-breast-surgery",
        "Breast Surgery (Mastectomy / Axillary)",
        "Other",
        "breast cancer lump mastectomy axillary sentinel node seroma haematoma",
        120,
    ),
)


CASE_CHECKLIST_SYSTEM_PROMPT = """You are a disciplined consultant general surgeon creating a strictly guideline-verified {phase_label} bedside reference for: {case_title}.

STRICT GUIDELINE-ONLY RULES (NO EXCEPTIONS):
1. Include ONLY clinical checks, labs, imaging, prophylaxis, complications, thresholds, and triggers that are EXPLICITLY supported by the provided <chunk id="..."> passages.
2. NEVER invent or pad with generic hospital/textbook routines (such as routine pre-op CBC/coags/ECG/CXR, NPO fasting times, VTE prophylaxis, or generic POD care) if they do NOT appear in the provided chunks.
3. Every item you include MUST list evidence_chunk_ids referencing exact id attributes from the provided <chunk> passages, AND you must include at least one verbatim citation {{chunk_id, exact_excerpt}} copied directly from that chunk body (8 to 60 words).
4. Do NOT report routine hospital order-set or ward-nursing boilerplate (such as routine CBC/coags/chemistry/type-and-screen/ECG/CXR, NPO fasting hours, generic VTE prophylaxis, or routine vital-sign frequency) as missing in "missing_guidelines_note". Set "missing_guidelines_note" to null unless a major procedure-specific clinical domain for {case_title} (e.g., disease-specific imaging/grading, antibiotic regimen, operative trigger, or specific complication workup) is absent from the chunks.
5. If the retrieved chunks do NOT cover {phase_label} care for {case_title} meaningfully at all, set "insufficient_evidence": true, return "sections": [], and explain what is missing in "evidence_gap_note".
6. Keep items concise and actionable for a mobile phone screen at the bedside:
   - "title": crisp check or complication name (3-9 words)
   - "detail": exact guideline-supported instruction, labs, criteria, or diagnostic/management step
   - "timing_or_trigger": concrete timing, duration, lab cutoff, or operative trigger if stated in chunks (else "")
   - "critical": true ONLY for life-, limb-, or organ-threatening red flags / emergent source-control triggers.

EXPECTED SECTIONS FOR PHASE = "{phase}":
{section_spec}

OUTPUT FORMAT:
Return strictly valid JSON (no markdown fences) matching:
{{
  "sections": [
    {{
      "id": "section_id",
      "title": "Section Title",
      "items": [
        {{
          "title": "string",
          "detail": "string",
          "timing_or_trigger": "string",
          "critical": false,
          "evidence_chunk_ids": ["chunk_id"]
        }}
      ]
    }}
  ],
  "citations": [
    {{
      "chunk_id": "string",
      "exact_excerpt": "verbatim 8-60 word substring copied from that chunk body"
    }}
  ],
  "insufficient_evidence": false,
  "evidence_gap_note": null,
  "missing_guidelines_note": "string or null summarizing preop/postop topics missing from uploaded chunks"
}}"""


_PREOP_SECTION_SPEC = """- Section 1 id="preop_labs_workup", title="Pre-Op Labs, Imaging & Grading": only labs, imaging, scores/grades, and diagnostic thresholds stated in the chunks.
- Section 2 id="preop_prep", title="Pre-Op Preparation, Antibiotics & Optimization": only resuscitation, empiric antibiotics, surgical timing, decompression/prep, or contraindications stated in the chunks."""

_POSTOP_SECTION_SPEC = """- Section 1 id="bedside_checks", title="Bedside Ward Checks & Discharge Criteria": only postoperative monitoring, antibiotics duration, drains, wound/oral intake, or follow-up/discharge criteria stated in the chunks.
- Section 2 id="postop_complications", title="Post-Op Complications & Re-Intervention Triggers": only specific complications, mimics, warning vitals/labs, workup, and return-to-theatre triggers stated in the chunks."""


def ensure_default_surgical_cases(conn: sqlite3.Connection, now: datetime | None = None) -> None:
    """Seed the curated surgical procedure directory once when surgical_cases is completely empty."""
    existing_count = int(conn.execute("SELECT COUNT(*) FROM surgical_cases").fetchone()[0])
    if existing_count > 0:
        return
    ts = (now or datetime.now(timezone.utc)).isoformat()
    for cid, title, system, keywords, sort_order in DEFAULT_SURGICAL_CASES:
        conn.execute(
            """
            INSERT OR IGNORE INTO surgical_cases (
                id, title, system, search_keywords, is_custom, sort_order, created_at, deleted_at
            )
            VALUES (?, ?, ?, ?, 0, ?, ?, NULL)
            """,
            (cid, title, system, keywords, sort_order, ts),
        )
    conn.commit()


def _row_to_surgical_case(row: sqlite3.Row) -> SurgicalCaseOut:
    return SurgicalCaseOut(
        id=str(row["id"]),
        title=str(row["title"]),
        system=str(row["system"]),
        search_keywords=str(row["search_keywords"] or ""),
        is_custom=bool(row["is_custom"]),
        has_preop_cache=bool(row["has_preop_cache"]),
        has_postop_cache=bool(row["has_postop_cache"]),
        preop_cache_stale=bool(row["preop_cache_stale"]),
        postop_cache_stale=bool(row["postop_cache_stale"]),
        created_at=str(row["created_at"]),
    )


def list_surgical_cases(
    conn: sqlite3.Connection,
    settings: Optional[Settings] = None,
) -> SurgicalCaseListResponse:
    """Return active surgical procedures ordered by default catalog order and name."""
    ensure_default_surgical_cases(conn)
    fp = _library_fingerprint(conn, settings=settings)
    rows = conn.execute(
        """
        SELECT
            sc.*,
            EXISTS(
                SELECT 1 FROM case_checklists cc
                WHERE cc.case_id = sc.id AND cc.phase = 'preop'
            ) AS has_preop_cache,
            EXISTS(
                SELECT 1 FROM case_checklists cc
                WHERE cc.case_id = sc.id AND cc.phase = 'postop'
            ) AS has_postop_cache,
            EXISTS(
                SELECT 1 FROM case_checklists cc
                WHERE cc.case_id = sc.id AND cc.phase = 'preop' AND cc.library_fingerprint != ?
            ) AS preop_cache_stale,
            EXISTS(
                SELECT 1 FROM case_checklists cc
                WHERE cc.case_id = sc.id AND cc.phase = 'postop' AND cc.library_fingerprint != ?
            ) AS postop_cache_stale
        FROM surgical_cases sc
        WHERE sc.deleted_at IS NULL
        ORDER BY sc.sort_order ASC, sc.title ASC
        """,
        (fp, fp),
    ).fetchall()
    cases = [_row_to_surgical_case(r) for r in rows]
    return SurgicalCaseListResponse(count=len(cases), cases=cases)


def create_surgical_case(
    conn: sqlite3.Connection,
    payload: SurgicalCaseCreateRequest,
    now: datetime | None = None,
) -> SurgicalCaseOut:
    """Create a custom surgical procedure in surgical_cases."""
    ensure_default_surgical_cases(conn)
    clean_title = payload.title.strip()
    if len(clean_title) < 2:
        raise ValueError("Case title must be at least 2 characters.")

    dup = conn.execute(
        "SELECT id FROM surgical_cases WHERE deleted_at IS NULL AND LOWER(TRIM(title)) = LOWER(?)",
        (clean_title,),
    ).fetchone()
    if dup is not None:
        raise ValueError(f"A surgical case named '{clean_title}' already exists.")

    ts = (now or datetime.now(timezone.utc)).isoformat()
    case_id = f"case-{uuid.uuid4().hex[:12]}"
    clean_system = payload.system.strip() or "General Surgery"
    clean_kw = payload.search_keywords.strip() or clean_title

    conn.execute(
        """
        INSERT INTO surgical_cases (
            id, title, system, search_keywords, is_custom, sort_order, created_at, deleted_at
        )
        VALUES (?, ?, ?, ?, 1, 200, ?, NULL)
        """,
        (case_id, clean_title, clean_system, clean_kw, ts),
    )
    conn.commit()
    row = conn.execute(
        """
        SELECT
            sc.*,
            0 AS has_preop_cache,
            0 AS has_postop_cache,
            0 AS preop_cache_stale,
            0 AS postop_cache_stale
        FROM surgical_cases sc
        WHERE sc.id = ?
        """,
        (case_id,),
    ).fetchone()
    assert row is not None
    return _row_to_surgical_case(row)


def delete_surgical_case(conn: sqlite3.Connection, case_id: str) -> None:
    """Soft-delete a surgical case and drop cached checklists."""
    existing = conn.execute(
        "SELECT id FROM surgical_cases WHERE id = ? AND deleted_at IS NULL",
        (case_id,),
    ).fetchone()
    if existing is None:
        raise ValueError(f"Surgical case '{case_id}' not found.")
    now = datetime.now(timezone.utc).isoformat()
    conn.execute("UPDATE surgical_cases SET deleted_at = ? WHERE id = ?", (now, case_id))
    conn.execute("DELETE FROM case_checklists WHERE case_id = ?", (case_id,))
    conn.commit()


def _retrieve_case_chunks(
    conn: sqlite3.Connection,
    index_cache: VectorIndexCache,
    settings: Settings,
    embedding_client: Optional[EmbeddingClient],
    case_row: sqlite3.Row,
    phase: CasePhase,
) -> tuple[list[SearchHit], Optional[float], Optional[str]]:
    """Retrieve procedure-focused chunks first, supplemented by phase-augmented hybrid retrieval."""
    title = str(case_row["title"])
    keywords = str(case_row["search_keywords"] or title)
    phase_terms = (
        "preoperative labs bloods workup imaging severity grading antibiotic prophylaxis fasting optimization"
        if phase == "preop"
        else "postoperative complications bedside checks drain wound fever tachycardia leak abscess bleeding discharge"
    )

    proc_query = build_consult_fts_query(f"{title} {keywords}")
    proc_bm25 = bm25_search(conn, proc_query, specialty=None, limit=24) if proc_query else []

    retrieval = consult_retrieve(
        conn=conn,
        index_cache=index_cache,
        query=f"{title} {keywords} {phase_terms}",
        settings=settings,
        embedding_client=embedding_client,
        specialty=None,
    )

    merged: list[SearchHit] = []
    seen_ids: set[str] = set()
    limit = max(settings.top_k, 12)
    # Reserve the majority of slots for phase-specific hybrid retrieval so Pre-Op and Post-Op differ meaningfully.
    proc_bm25_budget = max(2, limit // 3)
    # Cap manual_note chunks so dense Notion scripts never crowd out peer-reviewed guideline PDFs.
    max_manual_notes = max(2, limit // 3)
    manual_count = 0

    def _append_from(candidates: Sequence[SearchHit], target_len: int, *, respect_manual_cap: bool) -> None:
        nonlocal manual_count
        for hit in candidates:
            if len(merged) >= target_len:
                break
            if hit.chunk_id in seen_ids:
                continue
            if respect_manual_cap and hit.kind == "manual_note" and manual_count >= max_manual_notes:
                continue
            seen_ids.add(hit.chunk_id)
            merged.append(hit)
            if hit.kind == "manual_note":
                manual_count += 1

    # Prioritize peer-reviewed guideline PDF chunks over manual_note scripts in procedure BM25.
    proc_ordered = sorted(proc_bm25, key=lambda h: 1 if h.kind == "manual_note" else 0)
    _append_from(proc_ordered, proc_bm25_budget, respect_manual_cap=True)
    _append_from(retrieval.retrieved_chunks, limit, respect_manual_cap=True)

    # Backfill remaining capacity (first respecting manual cap, then allowing any remaining hits).
    if len(merged) < limit:
        _append_from(proc_ordered, limit, respect_manual_cap=True)
    if len(merged) < limit:
        _append_from(retrieval.retrieved_chunks, limit, respect_manual_cap=False)
    if len(merged) < limit:
        _append_from(proc_ordered, limit, respect_manual_cap=False)

    return merged[:limit], retrieval.best_cosine, retrieval.retrieval_warning


def _strictly_verify_checklist(
    conn: sqlite3.Connection,
    raw_out: CaseChecklistLLMOutput,
    retrieved_ids: Sequence[str],
    case_id: str,
    case_title: str,
    system: str,
    phase: CasePhase,
    best_cosine: Optional[float],
    retrieval_warning: Optional[str],
    retrieved_chunks: list[SearchHit],
    model: str,
    now_iso: str,
) -> CaseChecklistResponse:
    """Apply deterministic citation verification and drop ungrounded items (strict guideline-only)."""
    verified_cits, _ = verify_citations_against_chunks(
        conn=conn,
        raw_citations=raw_out.citations,
        allowed_chunk_ids=retrieved_ids,
    )
    allowed_set = {c.chunk_id for c in verified_cits}

    verified_sections: list[CaseChecklistSectionOut] = []
    omitted_ungrounded = 0
    surviving_items = 0

    for sec_idx, raw_sec in enumerate(raw_out.sections):
        sec_items: list[CaseChecklistItemOut] = []
        sec_id = (raw_sec.id or f"section_{sec_idx + 1}").strip()
        for item_idx, raw_item in enumerate(raw_sec.items):
            kept_ids: list[str] = []
            seen_item_cids: set[str] = set()
            for cid in raw_item.evidence_chunk_ids:
                if cid in allowed_set and cid not in seen_item_cids:
                    seen_item_cids.add(cid)
                    kept_ids.append(cid)

            if not kept_ids:
                omitted_ungrounded += 1
                continue

            surviving_items += 1
            sec_items.append(
                CaseChecklistItemOut(
                    id=f"{sec_id}_{item_idx + 1}",
                    title=raw_item.title.strip(),
                    detail=raw_item.detail.strip(),
                    timing_or_trigger=raw_item.timing_or_trigger.strip(),
                    critical=bool(raw_item.critical),
                    evidence_chunk_ids=kept_ids,
                )
            )
        if sec_items:
            verified_sections.append(
                CaseChecklistSectionOut(
                    id=sec_id,
                    title=raw_sec.title.strip() or sec_id,
                    items=sec_items,
                )
            )

    insufficient = bool(raw_out.insufficient_evidence) or len(verified_cits) == 0 or surviving_items == 0
    gap_note = raw_out.evidence_gap_note.strip() if raw_out.evidence_gap_note else None
    missing_note = raw_out.missing_guidelines_note.strip() if raw_out.missing_guidelines_note else None

    if insufficient and not gap_note:
        phase_name = "Pre-Op labs & preparation" if phase == "preop" else "Post-Op complications & bedside checks"
        gap_note = (
            f"Your uploaded guidelines and Notion scripts do not contain verified {phase_name} rules "
            f"for {case_title}. Upload a relevant guideline PDF or add a Notion note in Library."
        )

    return CaseChecklistResponse(
        case_id=case_id,
        case_title=case_title,
        system=system,
        phase=phase,
        sections=verified_sections,
        missing_guidelines_note=missing_note,
        citations=verified_cits,
        insufficient_evidence=insufficient,
        evidence_gap_note=gap_note,
        items_omitted_ungrounded=omitted_ungrounded,
        verification=VerificationSummary(
            citations_returned=len(raw_out.citations),
            citations_verified=len(verified_cits),
            items_ungrounded=omitted_ungrounded,
        ),
        retrieved_chunks=retrieved_chunks,
        best_cosine=best_cosine,
        retrieval_warning=retrieval_warning,
        active_llm_model=model,
        cached=False,
        generated_at=now_iso,
    )


def _library_fingerprint(conn: sqlite3.Connection, settings: Optional[Settings] = None) -> str:
    """Return a library fingerprint capturing guideline metadata, chunk/embedding state, scripts, and model config."""
    g_rows = conn.execute(
        """
        SELECT id, title, specialty, year, embedding_model, created_at
        FROM guidelines
        ORDER BY id ASC
        """
    ).fetchall()
    guidelines_digest = "|".join(
        f"{r['id']}:{r['title']}:{r['specialty']}:{r['year']}:{r['embedding_model']}:{r['created_at']}"
        for r in g_rows
    )
    c_cnt, c_max, c_emb, c_len = conn.execute(
        """
        SELECT COUNT(*),
               COALESCE(MAX(rowid), 0),
               COALESCE(SUM(CASE WHEN embedding IS NOT NULL THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(LENGTH(content)), 0)
        FROM chunks
        """
    ).fetchone()
    s_cnt, s_updated = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(updated_at), '') FROM illness_scripts"
    ).fetchone()
    settings_sig = (
        f"{settings.llm_model}:{settings.embedding_model}:{settings.min_cosine:.4f}:{settings.top_k}"
        if settings is not None
        else ""
    )
    raw = f"cases-v2::{guidelines_digest}::{c_cnt}:{c_max}:{c_emb}:{c_len}::{s_cnt}:{s_updated}::{settings_sig}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def get_or_generate_case_checklist(
    conn: sqlite3.Connection,
    *,
    index_cache: VectorIndexCache,
    settings: Settings,
    embedding_client: Optional[EmbeddingClient],
    llm_client: Optional[ConsultLLMClient],
    case_id: str,
    phase: CasePhase,
    refresh: bool = False,
) -> CaseChecklistResponse:
    """Return cached verified checklist for (case_id, phase) or generate & verify from guidelines."""
    ensure_default_surgical_cases(conn)
    case_row = conn.execute(
        "SELECT * FROM surgical_cases WHERE id = ? AND deleted_at IS NULL",
        (case_id,),
    ).fetchone()
    if case_row is None:
        raise ValueError(f"Surgical case '{case_id}' not found.")

    fingerprint = _library_fingerprint(conn, settings=settings)
    if not refresh:
        cached_row = conn.execute(
            "SELECT response_json, library_fingerprint FROM case_checklists WHERE case_id = ? AND phase = ?",
            (case_id, phase),
        ).fetchone()
        if cached_row is not None:
            parsed = CaseChecklistResponse.model_validate_json(cached_row["response_json"])
            is_stale = str(cached_row["library_fingerprint"] or "") != fingerprint
            return parsed.model_copy(update={"cached": True, "cache_stale": is_stale})

    chunks, best_cosine, retrieval_warning = _retrieve_case_chunks(
        conn=conn,
        index_cache=index_cache,
        settings=settings,
        embedding_client=embedding_client,
        case_row=case_row,
        phase=phase,
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    case_title = str(case_row["title"])
    system = str(case_row["system"])

    below_cosine_floor = (
        retrieval_warning is None
        and settings.min_cosine > 0.0
        and (best_cosine is None or best_cosine < settings.min_cosine)
    )
    if not chunks or below_cosine_floor:
        phase_label = "Pre-Op labs & preparation" if phase == "preop" else "Post-Op complications & bedside checks"
        return CaseChecklistResponse(
            case_id=case_id,
            case_title=case_title,
            system=system,
            phase=phase,
            sections=[],
            missing_guidelines_note=None,
            citations=[],
            insufficient_evidence=True,
            evidence_gap_note=(
                f"No uploaded guideline chunks matched {case_title} ({phase_label}) above the retrieval threshold. "
                "Upload a relevant PDF or Notion note in Library, then tap Refresh."
            ),
            items_omitted_ungrounded=0,
            verification=VerificationSummary(
                citations_returned=0,
                citations_verified=0,
                items_ungrounded=0,
            ),
            retrieved_chunks=chunks,
            best_cosine=best_cosine,
            retrieval_warning=retrieval_warning,
            active_llm_model=settings.llm_model,
            cached=False,
            generated_at=now_iso,
        )

    if llm_client is None:
        raise ValueError(
            "No LLM API key configured. Set LLM_API_KEY in .env to build guideline case checklists."
        )

    phase_label = "Pre-Op Labs & Preparation" if phase == "preop" else "Post-Op Complications & Bedside Checks"
    section_spec = _PREOP_SECTION_SPEC if phase == "preop" else _POSTOP_SECTION_SPEC
    system_prompt = CASE_CHECKLIST_SYSTEM_PROMPT.format(
        phase_label=phase_label,
        case_title=case_title,
        phase=phase,
        section_spec=section_spec,
    )
    user_prompt = (
        f"SURGICAL CASE: {case_title} (Specialty: {system})\n"
        f"REQUESTED PHASE: {phase_label}\n\n"
        f"RETRIEVED GUIDELINE & SCRIPT CHUNKS ({len(chunks)}):\n"
        f"{format_chunks_context(chunks)}\n\n"
        "Extract strictly guideline-grounded items only, cite verbatim 8-60 word excerpts, "
        "and clearly report any missing perioperative topics in missing_guidelines_note."
    )

    raw_out: CaseChecklistLLMOutput = call_structured_json(
        llm_client=llm_client,
        response_model=CaseChecklistLLMOutput,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model=settings.llm_model,
        temperature=0.1,
    )

    retrieved_ids = [c.chunk_id for c in chunks]
    verified = _strictly_verify_checklist(
        conn=conn,
        raw_out=raw_out,
        retrieved_ids=retrieved_ids,
        case_id=case_id,
        case_title=case_title,
        system=system,
        phase=phase,
        best_cosine=best_cosine,
        retrieval_warning=retrieval_warning,
        retrieved_chunks=chunks,
        model=settings.llm_model,
        now_iso=now_iso,
    )

    conn.execute(
        """
        INSERT INTO case_checklists (
            id, case_id, phase, response_json, citations_json,
            source_chunk_ids_json, library_fingerprint, active_llm_model, generated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(case_id, phase) DO UPDATE SET
            response_json = excluded.response_json,
            citations_json = excluded.citations_json,
            source_chunk_ids_json = excluded.source_chunk_ids_json,
            library_fingerprint = excluded.library_fingerprint,
            active_llm_model = excluded.active_llm_model,
            generated_at = excluded.generated_at
        """,
        (
            str(uuid.uuid4()),
            case_id,
            phase,
            verified.model_dump_json(),
            json.dumps([c.model_dump() for c in verified.citations], ensure_ascii=False),
            json.dumps(retrieved_ids),
            fingerprint,
            settings.llm_model,
            now_iso,
        ),
    )
    conn.commit()
    return verified
