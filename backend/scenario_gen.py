"""Phase 3 scenario generation, deterministic verification, case mutation, and FSRS queue."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import random
import re
import sqlite3
from typing import Any, Literal, Optional, Sequence
import uuid

from backend.config import Settings
from backend.consult import ConsultLLMClient, call_structured_json as _call_structured_json, format_chunks_context
from backend.db import strip_prompt_lead_in
from backend.fsrs import FSRSCardState, new_card_state_json, preview_intervals, schedule_review
from backend.models import (
    AnswerCheckResponse,
    CardMCQLLMOutput,
    CardMCQOption,
    CardMCQResponse,
    CardMode,
    CardReviewRequest,
    CardReviewResponse,
    CardStatus,
    CardUpdateRequest,
    CitationInput,
    ConsultResponse,
    EscalationStep2,
    GenerateScenarioRequest,
    GenerateScenarioResponse,
    RecallCardOut,
    ScenarioBatchLLMOutput,
    ScenarioDraftLLMCard,
    ScenarioMutateLLMOutput,
    ScenarioVariant,
    SearchHit,
    SeedScriptsResponse,
    TrainQueueResponse,
    TrainSummaryResponse,
    VerifiedCitation,
)
from backend.notion_scripts import NOTION_COMPILED_FILENAME
from backend.rag import bm25_search, build_consult_fts_query
from backend.verify import verify_citations_against_chunks

SCENARIO_GEN_SYSTEM_PROMPT = """You are an experienced general and laparoscopic surgical educator designing high-yield bedside recall scenarios from a surgeon's personal guidelines and illness scripts.

STRICT GROUNDING RULES:
1. Build every clinical threshold, staging grade, time window, diagnostic test accuracy, and operative trigger ONLY from the provided <chunk> passages.
2. All patient details MUST be de-identified (no names, dates of birth, hospital MRNs, or civil IDs). Keep scenarios crisp, realistic, and formatted for 30-second mobile reading.
3. Each card MUST include 1 to 3 citations: {"chunk_id": "...", "exact_excerpt": "..."} where exact_excerpt is copied VERBATIM (8 to 60 words) from the body text of that chunk (never from the header line).
4. Never fabricate chunk IDs or page numbers.

MODE INSTRUCTIONS:
- "standard": Realistic ER/ward presentation testing the primary diagnosis, discriminating workup, and operative vs. non-operative threshold.
- "trap_breaker": Deliberately embed a clinical decoy/trap described in the chunks (e.g., reassuring abdominal exam, normal early lactate, negative early CT, or wrong ED diagnosis like gastritis/pneumonia) so the learner must resist premature closure.
- "dual_source": Synthesize at least one society guideline classification/cutoff AND one personal illness-script bedside/operative pearl when both types of chunks are present.
- "escalation": Step 1 (base_scenario + prompt_question) tests the immediate initial workup/resus move; MUST also populate escalation_step2 {"finding": "...", "question": "...", "expected_decision": "..."} revealing an equivocal/negative first test or worsening physiology requiring definitive surgical action grounded in the chunks.

Return JSON matching: {"cards": [{"base_scenario": "...", "prompt_question": "...", "target_diagnosis": "...", "management_threshold": "...", "rationale_and_citation": "...", "escalation_step2": null or {"finding": "...", "question": "...", "expected_decision": "..."}, "citations": [{"chunk_id": "...", "exact_excerpt": "..."}]}]}"""

MUTATE_SYSTEM_PROMPT = """You are mutating an existing surgical recall scenario to test clinical transfer instead of surface memorization.

RULES:
1. Preserve the CORE clinical rule / surgical decision boundary represented in the card and <chunk> passages, OR shift into a closely related variant nuance explicitly supported by the provided <chunk> passages (e.g., stable vs. unstable, different POD timing, special population whose exam lies, negative initial imaging, appendicolith present vs. absent).
2. Mutate 2 to 3 surface clinical parameters (age/sex, vital signs, time since onset/surgery, lab/imaging twist) and adjust prompt_question if appropriate.
3. Stay 100% de-identified and grounded ONLY in the provided <chunk> texts.
4. Include 1 to 2 VERBATIM citations {"chunk_id": "...", "exact_excerpt": "..."} (8 to 60 words copied character-for-character from the chunk bodies).

Return JSON matching: {"scenario": "...", "prompt_question": "...", "key_mutation": "brief 5-12 word summary of what changed", "escalation_step2": null or {"finding": "...", "question": "...", "expected_decision": "..."}, "citations": [{"chunk_id": "...", "exact_excerpt": "..."}]}"""

ANSWER_CHECK_SYSTEM_PROMPT = """You are a concise consultant surgical examiner checking a trainee's 1-2 sentence recall attempt against the verified reference card.

Be direct, brief, and strictly faithful to the reference target, threshold, and rationale:
- verdict: "Strong" (got diagnosis + core threshold/action), "Partial" (missed a numeric threshold, time window, or key qualifier), or "Missed Trap/Threshold" (fell for the trap or chose unsafe management).
- what_you_nailed: 1 short sentence.
- what_you_missed: 1 short sentence (or "Nothing critical missed." if Strong).
- critical_rule: 1 sharp takeaway sentence stating the exact threshold/action.

Return ONLY JSON: {"verdict": "...", "what_you_nailed": "...", "what_you_missed": "...", "critical_rule": "..."}"""

MCQ_GEN_SYSTEM_PROMPT = """You are a senior surgical board examiner turning a verified clinical recall card into ONE crisp single-best-answer (4-option) MCQ.

STRICT RULES:
1. Exactly 4 options total: exactly 1 option has is_correct: true and 3 options have is_correct: false.
2. The single best answer MUST faithfully reflect ONLY the verified target diagnosis and management threshold/action answering the specific prompt question (never contradict or invent thresholds).
3. All 4 options MUST be comparable in length, tone, and specificity (10 to 28 words each) so the right answer never stands out by formatting or verbosity.
4. Make the 3 distractors realistic clinical traps/alternatives (e.g., reassuring discharge after normal scan/lactate, wrong imaging test, delayed operative escalation, or premature intervention before resuscitation).
5. Give each option a 1-sentence explanation stating why it is the safest/correct step or why it is unsafe/incorrect.

Return ONLY JSON matching: {"options": [{"text": "...", "is_correct": true|false, "explanation": "..."}, ...]}"""

_PRIORITY_RANK = {
    "Personal miss": 0,
    "Mimic": 1,
    "High-frequency": 2,
    "Long tail": 3,
}


def _row_to_search_hit(row: sqlite3.Row) -> SearchHit:
    return SearchHit(
        chunk_id=str(row["id"]),
        guideline_id=str(row["guideline_id"]),
        guideline_title=str(row["guideline_title"]),
        specialty=str(row["specialty"]),
        year=int(row["year"]),
        page_number=int(row["page_number"]),
        section_header=str(row["section_header"] or ""),
        kind=row["kind"],
        content=str(row["content"]),
    )


def row_to_recall_card(row: sqlite3.Row, now: datetime | None = None) -> RecallCardOut:
    """Deserialize SQLite recall_cards row into RecallCardOut with live FSRS previews."""
    ts = now or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)

    raw_citations = json.loads(row["citations_json"]) if row["citations_json"] else []
    citations = [VerifiedCitation(**c) for c in raw_citations]

    step2_raw = row["escalation_step2_json"]
    step2 = EscalationStep2(**json.loads(step2_raw)) if step2_raw else None

    variant_raw = row["active_variant_json"]
    variant = ScenarioVariant(**json.loads(variant_raw)) if variant_raw else None

    state_raw = row["fsrs_state_json"]
    state_obj = FSRSCardState.from_json(state_raw)
    fsrs_dict = json.loads(state_obj.to_json())
    previews = preview_intervals(state_raw, now=ts)

    card_mode: CardMode = row["card_mode"] or "standard"
    needs_auto_mutation = (
        state_obj.reps >= 1
        and card_mode != "rapid_fire"
        and (variant is None or variant.generated_at_reps < state_obj.reps)
    )

    return RecallCardOut(
        id=str(row["id"]),
        source_consult_id=row["source_consult_id"],
        script_id=row["script_id"],
        guideline_id=row["guideline_id"],
        specialty=str(row["specialty"]),
        card_mode=card_mode,
        priority_tag=str(row["priority_tag"] or "High-frequency"),
        base_scenario=str(row["base_scenario"]),
        prompt_question=str(row["prompt_question"]),
        target_diagnosis=str(row["target_diagnosis"]),
        management_threshold=str(row["management_threshold"]),
        rationale_and_citation=str(row["rationale_and_citation"]),
        citations=citations,
        escalation_step2=step2,
        active_variant=variant,
        status=row["status"],
        grounded=bool(row["grounded"]),
        mutation_count=int(row["mutation_count"] or 0),
        fsrs_state=fsrs_dict,
        interval_previews=previews,
        needs_auto_mutation=needs_auto_mutation,
        due_date=str(row["due_date"]),
        updated_at=str(row["updated_at"]),
    )


def _extract_verbatim_seed_excerpt(chunk_content: str, min_words: int = 8, max_words: int = 45) -> str:
    """Pick a clean verbatim 8..45 word substring directly from chunk body for guaranteed verification."""
    cleaned = re.sub(r"\s+", " ", chunk_content).strip()
    words = cleaned.split()
    if not words:
        return ""
    if len(words) <= max_words:
        return cleaned
    return " ".join(words[:max_words])


def _fetch_script_chunks(conn: sqlite3.Connection, condition: str, limit: int = 8) -> list[SearchHit]:
    rows = conn.execute(
        """
        SELECT c.id, c.guideline_id, g.title AS guideline_title, g.specialty, g.year,
               c.page_number, c.section_header, c.kind, c.content
        FROM chunks c
        JOIN guidelines g ON g.id = c.guideline_id
        WHERE g.filename = ? AND c.section_header LIKE ?
        ORDER BY c.page_number ASC, c.rowid ASC
        LIMIT ?
        """,
        (NOTION_COMPILED_FILENAME, f"{condition} — %", limit),
    ).fetchall()
    return [_row_to_search_hit(r) for r in rows]


def _fetch_guideline_chunks(conn: sqlite3.Connection, guideline_id: str, limit: int = 8) -> list[SearchHit]:
    rows = conn.execute(
        """
        SELECT c.id, c.guideline_id, g.title AS guideline_title, g.specialty, g.year,
               c.page_number, c.section_header, c.kind, c.content
        FROM chunks c
        JOIN guidelines g ON g.id = c.guideline_id
        WHERE c.guideline_id = ? AND LENGTH(c.content) >= 80
        ORDER BY
          CASE
            WHEN LOWER(c.section_header) LIKE '%recommend%' OR LOWER(c.section_header) LIKE '%manage%' THEN 0
            WHEN LOWER(c.section_header) LIKE '%diagnos%' OR LOWER(c.section_header) LIKE '%class%' OR LOWER(c.section_header) LIKE '%grade%' THEN 1
            ELSE 2
          END,
          c.page_number ASC,
          c.rowid ASC
        LIMIT ?
        """,
        (guideline_id, limit),
    ).fetchall()
    return [_row_to_search_hit(r) for r in rows]


def _gather_context_chunks(
    conn: sqlite3.Connection,
    req: GenerateScenarioRequest,
) -> tuple[list[SearchHit], Optional[sqlite3.Row], Optional[str], str, str]:
    """Select grounded script + guideline chunks for scenario generation."""
    script_row: sqlite3.Row | None = None
    extra_candidates: list[sqlite3.Row] = []
    guideline_id: str | None = req.guideline_id
    requested_system = req.system.strip() if req.system else None
    has_system_filter = bool(requested_system and requested_system.lower() != "all")
    specialty = (requested_system if has_system_filter else None) or "General Surgery"
    priority_tag = "High-frequency"
    hits: list[SearchHit] = []
    seen_ids: set[str] = set()

    def _add_hits(new_hits: Sequence[SearchHit]) -> None:
        for h in new_hits:
            if h.chunk_id not in seen_ids:
                seen_ids.add(h.chunk_id)
                hits.append(h)

    if req.script_id:
        script_row = conn.execute(
            "SELECT * FROM illness_scripts WHERE id = ?",
            (req.script_id,),
        ).fetchone()
        if script_row is None:
            raise ValueError(f"Illness script '{req.script_id}' not found.")
    elif not guideline_id:
        # Pick highest-priority / least-tested script matching optional system filter
        if has_system_filter and requested_system:
            candidates = conn.execute(
                "SELECT * FROM illness_scripts WHERE LOWER(system) = LOWER(?) ORDER BY times_tested ASC, condition ASC",
                (requested_system,),
            ).fetchall()
        else:
            candidates = conn.execute(
                "SELECT * FROM illness_scripts ORDER BY times_tested ASC, condition ASC"
            ).fetchall()
        if candidates:
            candidates.sort(key=lambda r: (_PRIORITY_RANK.get(str(r["priority"]), 9), int(r["times_tested"])))
            script_row = candidates[0]
            if req.mode == "rapid_fire" and len(candidates) > 1:
                extra_candidates = candidates[1 : max(4, req.count)]

    if script_row is not None:
        specialty = str(script_row["system"])
        priority_tag = str(script_row["priority"])
        guideline_id = script_row["guideline_id"]
        _add_hits(_fetch_script_chunks(conn, str(script_row["condition"]), limit=6))

        # Add society PDF chunks on the same topic when present (especially for dual_source / standard)
        query = build_consult_fts_query(str(script_row["condition"]))
        if query:
            bm25 = bm25_search(conn, query, specialty=None, limit=8)
            society_hits = [
                h for h in bm25 if h.kind != "manual_note" and h.guideline_id != script_row["guideline_id"]
            ]
            _add_hits(society_hits[:4])

        for extra_script in extra_candidates:
            _add_hits(_fetch_script_chunks(conn, str(extra_script["condition"]), limit=2))

    if guideline_id and (script_row is None or req.guideline_id is not None):
        g_row = conn.execute("SELECT * FROM guidelines WHERE id = ?", (guideline_id,)).fetchone()
        if g_row is None:
            raise ValueError(f"Guideline '{guideline_id}' not found.")
        specialty = (requested_system if has_system_filter else None) or str(g_row["specialty"])
        _add_hits(_fetch_guideline_chunks(conn, guideline_id, limit=8))

    if not hits and has_system_filter and requested_system and not req.script_id and not req.guideline_id:
        # Fallback to guidelines matching the requested specialty/system when no scripts yielded chunks
        specialty_guidelines = conn.execute(
            "SELECT * FROM guidelines WHERE LOWER(specialty) = LOWER(?) ORDER BY created_at DESC",
            (requested_system,),
        ).fetchall()
        for g_row in specialty_guidelines:
            g_hits = _fetch_guideline_chunks(conn, str(g_row["id"]), limit=8)
            if g_hits:
                if guideline_id is None:
                    guideline_id = str(g_row["id"])
                specialty = str(g_row["specialty"])
                _add_hits(g_hits)
                if len(hits) >= 8:
                    break

    is_constrained_request = bool(req.script_id or req.guideline_id or has_system_filter)
    if not hits:
        if is_constrained_request:
            target_desc = (
                f"illness script '{script_row['condition']}'"
                if script_row is not None
                else (f"guideline '{req.guideline_id}'" if req.guideline_id else f"system '{requested_system}'")
            )
            raise ValueError(
                f"No grounded guideline or script chunks found for {target_desc}. "
                "Upload a matching PDF guideline or import/re-sync Notion illness scripts first."
            )

        # Unconstrained auto/all fallback when no scripts matched at all
        fallback = conn.execute(
            """
            SELECT c.id, c.guideline_id, g.title AS guideline_title, g.specialty, g.year,
                   c.page_number, c.section_header, c.kind, c.content
            FROM chunks c
            JOIN guidelines g ON g.id = c.guideline_id
            WHERE LENGTH(c.content) >= 80
            ORDER BY c.rowid ASC
            LIMIT 8
            """
        ).fetchall()
        _add_hits([_row_to_search_hit(r) for r in fallback])

    return hits[:10], script_row, guideline_id, specialty, priority_tag


def _verified_citations_from_hits(
    conn: sqlite3.Connection,
    hits: Sequence[SearchHit],
    limit: int = 2,
) -> list[VerifiedCitation]:
    """Deterministically extract verbatim excerpts from hits and verify through verify.py."""
    raw_cits: list[CitationInput] = []
    allowed_ids: list[str] = []
    for chunk in hits[:limit]:
        excerpt = _extract_verbatim_seed_excerpt(chunk.content)
        if len(excerpt.split()) >= 5:
            raw_cits.append(CitationInput(chunk_id=chunk.chunk_id, exact_excerpt=excerpt))
            allowed_ids.append(chunk.chunk_id)
    if not raw_cits:
        return []
    verified, _ = verify_citations_against_chunks(
        conn=conn,
        raw_citations=raw_cits,
        allowed_chunk_ids=allowed_ids,
    )
    return verified


def seed_cards_from_illness_scripts(
    conn: sqlite3.Connection,
    now: datetime | None = None,
) -> SeedScriptsResponse:
    """Seed FSRS recall cards directly from authored Cold-recall / Second prompts in Notion scripts."""
    ts = (now or datetime.now(timezone.utc)).isoformat()
    scripts = conn.execute(
        "SELECT * FROM illness_scripts ORDER BY system ASC, condition ASC"
    ).fetchall()
    if not scripts:
        raise ValueError("No Notion Illness Scripts found in the database.")

    created_cards: list[RecallCardOut] = []
    skipped_existing = 0

    for script in scripts:
        prompts = json.loads(script["prompts_json"]) if script["prompts_json"] else []
        if not prompts:
            continue
        script_chunks = _fetch_script_chunks(conn, str(script["condition"]), limit=6)
        preferred = sorted(
            script_chunks,
            key=lambda h: (
                0 if "60-second" in h.section_header.lower() else (1 if "manage" in h.section_header.lower() or "trap" in h.section_header.lower() else 2),
                h.page_number,
            ),
        )
        seed_citations = _verified_citations_from_hits(conn, preferred, limit=2)

        for prompt_item in prompts:
            prompt_title = str(prompt_item.get("title") or "Cold-recall prompt").strip()
            prompt_text = strip_prompt_lead_in(str(prompt_item.get("prompt") or ""))
            prompt_ans = (prompt_item.get("answer") or "").strip()
            if not prompt_text:
                continue

            existing = conn.execute(
                """
                SELECT id FROM recall_cards
                WHERE script_id = ? AND card_mode = 'cold_recall' AND prompt_question = ? AND deleted_at IS NULL
                """,
                (script["id"], prompt_text),
            ).fetchone()
            if existing is not None:
                skipped_existing += 1
                continue

            card_id = str(uuid.uuid4())
            base_scenario = (
                f"[{script['system']} • {prompt_title}] {script['condition']}"
            )
            management_threshold = prompt_ans or str(script["summary_60s"] or "")[:700]
            rationale = (
                f"Source: {script['guideline_source']}\n\n60-Second Key:\n{script['summary_60s']}"
            )
            grounded_int = 1 if seed_citations else 0
            citations_json = json.dumps([c.model_dump() for c in seed_citations], ensure_ascii=False)
            state_json = new_card_state_json()

            conn.execute(
                """
                INSERT INTO recall_cards (
                    id, source_consult_id, script_id, guideline_id, specialty, card_mode,
                    priority_tag, base_scenario, prompt_question, target_diagnosis,
                    management_threshold, rationale_and_citation, citations_json,
                    escalation_step2_json, active_variant_json, status, grounded,
                    mutation_count, fsrs_state_json, due_date, updated_at, deleted_at
                )
                VALUES (?, NULL, ?, ?, ?, 'cold_recall', ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 'approved', ?, 0, ?, ?, ?, NULL)
                """,
                (
                    card_id,
                    script["id"],
                    script["guideline_id"],
                    script["system"],
                    script["priority"],
                    base_scenario,
                    prompt_text,
                    script["condition"],
                    management_threshold,
                    rationale,
                    citations_json,
                    grounded_int,
                    state_json,
                    ts,
                    ts,
                ),
            )
            row = conn.execute("SELECT * FROM recall_cards WHERE id = ?", (card_id,)).fetchone()
            if row is not None:
                created_cards.append(row_to_recall_card(row))

    conn.commit()
    return SeedScriptsResponse(
        created_count=len(created_cards),
        skipped_existing=skipped_existing,
        cards=created_cards,
    )


def _build_rapid_fire_cards(
    conn: sqlite3.Connection,
    script_row: sqlite3.Row | None,
    hits: Sequence[SearchHit],
    count: int,
    specialty: str,
    priority_tag: str,
    guideline_id: str | None,
    ts: str,
) -> list[RecallCardOut]:
    """Generate offline rapid-fire drill cards deterministically without calling an LLM."""
    created: list[RecallCardOut] = []
    # Pick high-yield chunks (60s summary, traps, discriminators, management)
    ranked_hits = sorted(
        hits,
        key=lambda h: (
            0 if ("trap" in h.section_header.lower() or "60-second" in h.section_header.lower()) else 1,
            h.page_number,
        ),
    )
    condition_name = str(script_row["condition"]) if script_row is not None else specialty
    script_id = str(script_row["id"]) if script_row is not None else None

    for chunk in ranked_hits[:count]:
        cits = _verified_citations_from_hits(conn, [chunk], limit=1)
        if not cits:
            continue
        sec_clean = chunk.section_header.split("—", 1)[-1].strip() if "—" in chunk.section_header else chunk.section_header
        card_topic = condition_name
        card_script_id = script_id
        card_specialty = specialty
        card_priority = priority_tag
        if chunk.kind == "manual_note" and "—" in chunk.section_header:
            chunk_cond = chunk.section_header.split("—", 1)[0].strip()
            s_match = conn.execute(
                "SELECT id, system, priority FROM illness_scripts WHERE condition = ?",
                (chunk_cond,),
            ).fetchone()
            if s_match is not None:
                card_topic = chunk_cond
                card_script_id = str(s_match["id"])
                card_specialty = str(s_match["system"])
                card_priority = str(s_match["priority"])
        cit = cits[0]
        card_id = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO recall_cards (
                id, source_consult_id, script_id, guideline_id, specialty, card_mode,
                priority_tag, base_scenario, prompt_question, target_diagnosis,
                management_threshold, rationale_and_citation, citations_json,
                escalation_step2_json, active_variant_json, status, grounded,
                mutation_count, fsrs_state_json, due_date, updated_at, deleted_at
            )
            VALUES (?, NULL, ?, ?, ?, 'rapid_fire', ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 'approved', 1, 0, ?, ?, ?, NULL)
            """,
            (
                card_id,
                card_script_id,
                guideline_id or chunk.guideline_id,
                card_specialty,
                card_priority,
                f"[60-Second Rapid Fire] Topic: {card_topic}",
                f"State the key decision rules and traps for: {sec_clean or 'Management & Traps'}?",
                card_topic,
                chunk.content[:650],
                f"From {chunk.guideline_title} p.{chunk.page_number} ({sec_clean}).",
                json.dumps([cit.model_dump()], ensure_ascii=False),
                new_card_state_json(),
                ts,
                ts,
            ),
        )
        row = conn.execute("SELECT * FROM recall_cards WHERE id = ?", (card_id,)).fetchone()
        if row is not None:
            created.append(row_to_recall_card(row))
    return created


def generate_scenario_cards(
    conn: sqlite3.Connection,
    settings: Settings,
    llm_client: Optional[ConsultLLMClient],
    req: GenerateScenarioRequest,
    now: datetime | None = None,
) -> GenerateScenarioResponse:
    """Forge grounded bedside clinical scenarios from uploaded PDFs and Notion Illness Scripts."""
    ts_dt = now or datetime.now(timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=timezone.utc)
    ts = ts_dt.isoformat()

    hits, script_row, guideline_id, specialty, priority_tag = _gather_context_chunks(conn, req)
    if not hits:
        raise ValueError("No indexed chunks found to generate scenarios from.")

    if req.mode == "rapid_fire":
        cards = _build_rapid_fire_cards(
            conn=conn,
            script_row=script_row,
            hits=hits,
            count=req.count,
            specialty=specialty,
            priority_tag=priority_tag,
            guideline_id=guideline_id,
            ts=ts,
        )
        conn.commit()
        return GenerateScenarioResponse(
            created_count=len(cards),
            auto_approved_count=len(cards),
            draft_count=0,
            cards=cards,
        )

    if llm_client is None:
        raise ValueError("No LLM API key configured. Set LLM_API_KEY in .env to generate AI scenarios (or use Rapid Fire offline mode).")

    target_focus = (
        f"Illness Script: {script_row['condition']} (System: {script_row['system']}, Priority: {script_row['priority']})"
        if script_row is not None
        else f"Guideline / Specialty Focus: {specialty}"
    )
    user_prompt = (
        f"SCENARIO MODE: {req.mode}\n"
        f"TARGET FOCUS: {target_focus}\n"
        f"REQUESTED COUNT: {req.count} distinct scenario cards\n\n"
        f"SOURCE CHUNKS ({len(hits)}):\n{format_chunks_context(hits)}\n\n"
        f"Generate exactly {req.count} high-yield de-identified surgical recall scenario cards. "
        "Every citation MUST quote verbatim 8..60 words from the chunk body above."
    )

    llm_out: ScenarioBatchLLMOutput = _call_structured_json(
        llm_client=llm_client,
        response_model=ScenarioBatchLLMOutput,
        system_prompt=SCENARIO_GEN_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        model=settings.llm_model,
        temperature=0.25,
    )

    allowed_ids = [h.chunk_id for h in hits]
    created_cards: list[RecallCardOut] = []
    auto_approved_count = 0
    draft_count = 0

    for draft in llm_out.cards[: req.count]:
        verified_cits, _ = verify_citations_against_chunks(
            conn=conn,
            raw_citations=draft.citations,
            allowed_chunk_ids=allowed_ids,
        )
        is_grounded = len(verified_cits) > 0
        card_status: CardStatus = (
            "approved" if (is_grounded and req.auto_approve_if_grounded) else "draft"
        )
        if card_status == "approved":
            auto_approved_count += 1
        else:
            draft_count += 1

        card_id = str(uuid.uuid4())
        step2_json = (
            json.dumps(draft.escalation_step2.model_dump(), ensure_ascii=False)
            if draft.escalation_step2 is not None
            else None
        )
        citations_json = json.dumps([c.model_dump() for c in verified_cits], ensure_ascii=False)

        conn.execute(
            """
            INSERT INTO recall_cards (
                id, source_consult_id, script_id, guideline_id, specialty, card_mode,
                priority_tag, base_scenario, prompt_question, target_diagnosis,
                management_threshold, rationale_and_citation, citations_json,
                escalation_step2_json, active_variant_json, status, grounded,
                mutation_count, fsrs_state_json, due_date, updated_at, deleted_at
            )
            VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, 0, ?, ?, ?, NULL)
            """,
            (
                card_id,
                str(script_row["id"]) if script_row is not None else None,
                guideline_id,
                specialty,
                req.mode,
                priority_tag,
                draft.base_scenario.strip(),
                draft.prompt_question.strip(),
                draft.target_diagnosis.strip(),
                draft.management_threshold.strip(),
                draft.rationale_and_citation.strip(),
                citations_json,
                step2_json,
                card_status,
                1 if is_grounded else 0,
                new_card_state_json(),
                ts,
                ts,
            ),
        )
        row = conn.execute("SELECT * FROM recall_cards WHERE id = ?", (card_id,)).fetchone()
        if row is not None:
            created_cards.append(row_to_recall_card(row, now=ts_dt))

    conn.commit()
    warning = None
    if draft_count > 0:
        warning = (
            f"{draft_count} scenario(s) had zero verified verbatim citations and were saved as Drafts for manual review."
        )

    return GenerateScenarioResponse(
        created_count=len(created_cards),
        auto_approved_count=auto_approved_count,
        draft_count=draft_count,
        cards=created_cards,
        warning=warning,
    )


def create_card_from_consult(
    conn: sqlite3.Connection,
    consult_id: str,
    now: datetime | None = None,
) -> RecallCardOut:
    """Convert a verified Phase 2 consult session directly into an active FSRS recall card."""
    existing = conn.execute(
        "SELECT * FROM recall_cards WHERE source_consult_id = ? AND deleted_at IS NULL",
        (consult_id,),
    ).fetchone()
    if existing is not None:
        return row_to_recall_card(existing, now=now)

    c_row = conn.execute("SELECT * FROM consult_history WHERE id = ?", (consult_id,)).fetchone()
    if c_row is None:
        raise ValueError(f"Consult '{consult_id}' not found.")

    consult = ConsultResponse.model_validate_json(c_row["response_json"])
    ts = (now or datetime.now(timezone.utc)).isoformat()

    specialty = consult.specialty_filter or (
        consult.retrieved_chunks[0].specialty if consult.retrieved_chunks else "General Surgery"
    )
    top_dx = (
        "; ".join(f"{d.condition} ({d.probability_tier})" for d in consult.ranked_differential[:2])
        or "See differential"
    )
    if consult.management_algorithm is not None:
        mgmt = (
            f"Unstable: {consult.management_algorithm.unstable_patient}\n"
            f"Stable: {consult.management_algorithm.stable_patient}\n"
            f"Operative trigger: {consult.management_algorithm.operative_trigger}"
        )
    else:
        mgmt = consult.evidence_gap_note or "Insufficient guideline evidence."

    pearls = "\n".join(f"- {p.text}" for p in consult.surgical_pearls_and_pitfalls[:4])
    rationale = pearls or "Captured directly from verified Consult output."
    grounded = len(consult.citations) > 0
    card_status: CardStatus = "approved" if grounded else "draft"
    card_id = str(uuid.uuid4())

    conn.execute(
        """
        INSERT INTO recall_cards (
            id, source_consult_id, script_id, guideline_id, specialty, card_mode,
            priority_tag, base_scenario, prompt_question, target_diagnosis,
            management_threshold, rationale_and_citation, citations_json,
            escalation_step2_json, active_variant_json, status, grounded,
            mutation_count, fsrs_state_json, due_date, updated_at, deleted_at
        )
        VALUES (?, ?, NULL, NULL, ?, 'consult_derived', 'High-frequency', ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, 0, ?, ?, ?, NULL)
        """,
        (
            card_id,
            consult_id,
            specialty,
            consult.vignette.strip(),
            "State your top / Must-Rule-Out diagnosis, immediate discriminating workup, and operative trigger.",
            top_dx,
            mgmt,
            rationale,
            json.dumps([c.model_dump() for c in consult.citations], ensure_ascii=False),
            card_status,
            1 if grounded else 0,
            new_card_state_json(),
            ts,
            ts,
        ),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM recall_cards WHERE id = ?", (card_id,)).fetchone()
    assert row is not None
    return row_to_recall_card(row, now=now)


def _fetch_chunks_for_mutation(conn: sqlite3.Connection, card_row: sqlite3.Row) -> list[SearchHit]:
    hits: list[SearchHit] = []
    seen: set[str] = set()

    def _add(rows: Sequence[sqlite3.Row]) -> None:
        for r in rows:
            cid = str(r["id"])
            if cid not in seen:
                seen.add(cid)
                hits.append(_row_to_search_hit(r))

    citations = json.loads(card_row["citations_json"]) if card_row["citations_json"] else []
    cited_ids = [str(c.get("chunk_id")) for c in citations if c.get("chunk_id")]
    if cited_ids:
        placeholders = ",".join("?" for _ in cited_ids)
        rows = conn.execute(
            f"""
            SELECT c.id, c.guideline_id, g.title AS guideline_title, g.specialty, g.year,
                   c.page_number, c.section_header, c.kind, c.content
            FROM chunks c
            JOIN guidelines g ON g.id = c.guideline_id
            WHERE c.id IN ({placeholders})
            """,
            tuple(cited_ids),
        ).fetchall()
        _add(rows)

    if card_row["script_id"]:
        script = conn.execute("SELECT condition FROM illness_scripts WHERE id = ?", (card_row["script_id"],)).fetchone()
        if script is not None:
            for h in _fetch_script_chunks(conn, str(script["condition"]), limit=5):
                if h.chunk_id not in seen:
                    seen.add(h.chunk_id)
                    hits.append(h)

    if len(hits) < 4 and card_row["guideline_id"]:
        for h in _fetch_guideline_chunks(conn, str(card_row["guideline_id"]), limit=5):
            if h.chunk_id not in seen:
                seen.add(h.chunk_id)
                hits.append(h)

    if not hits:
        topic_query = build_consult_fts_query(
            f"{card_row['target_diagnosis']} {card_row['specialty']}"
        )
        if topic_query:
            for h in bm25_search(conn, topic_query, specialty=str(card_row["specialty"]), limit=6):
                if h.chunk_id not in seen:
                    seen.add(h.chunk_id)
                    hits.append(h)

    return hits[:8]


def mutate_card_scenario(
    conn: sqlite3.Connection,
    settings: Settings,
    llm_client: ConsultLLMClient,
    card_id: str,
    now: datetime | None = None,
) -> RecallCardOut:
    """Mutate a card's clinical presentation while preserving grounded guideline provenance."""
    card_row = conn.execute(
        "SELECT * FROM recall_cards WHERE id = ? AND deleted_at IS NULL",
        (card_id,),
    ).fetchone()
    if card_row is None:
        raise ValueError(f"Recall card '{card_id}' not found.")

    chunks = _fetch_chunks_for_mutation(conn, card_row)
    if not chunks:
        raise ValueError("No source chunks available to ground a case mutation.")

    prev_variant = (
        json.loads(card_row["active_variant_json"]).get("scenario")
        if card_row["active_variant_json"]
        else None
    )
    user_prompt = (
        f"ORIGINAL SCENARIO:\n{card_row['base_scenario']}\n\n"
        + (f"PREVIOUS VARIATION (do not repeat identically):\n{prev_variant}\n\n" if prev_variant else "")
        + f"ORIGINAL PROMPT: {card_row['prompt_question']}\n"
        f"TARGET DIAGNOSIS: {card_row['target_diagnosis']}\n"
        f"MANAGEMENT RULE: {card_row['management_threshold']}\n\n"
        f"GROUNDING CHUNKS ({len(chunks)}):\n{format_chunks_context(chunks)}\n\n"
        "Create one crisp clinical variation and cite 1-2 verbatim excerpts (8..60 words) from the chunks above."
    )

    mut_out: ScenarioMutateLLMOutput = _call_structured_json(
        llm_client=llm_client,
        response_model=ScenarioMutateLLMOutput,
        system_prompt=MUTATE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        model=settings.llm_model,
        temperature=0.35,
    )

    verified_cits, _ = verify_citations_against_chunks(
        conn=conn,
        raw_citations=mut_out.citations,
        allowed_chunk_ids=[h.chunk_id for h in chunks],
    )
    if not verified_cits:
        raise ValueError("Mutated scenario failed citation verification; keeping previous case.")

    ts_dt = now or datetime.now(timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=timezone.utc)
    ts = ts_dt.isoformat()
    state_obj = FSRSCardState.from_json(card_row["fsrs_state_json"])

    variant = ScenarioVariant(
        scenario=mut_out.scenario.strip(),
        prompt_question=mut_out.prompt_question.strip(),
        key_mutation=mut_out.key_mutation.strip(),
        escalation_step2=mut_out.escalation_step2,
        citations=verified_cits,
        generated_at_reps=state_obj.reps,
        updated_at=ts,
    )

    conn.execute(
        """
        UPDATE recall_cards
        SET active_variant_json = ?, mutation_count = mutation_count + 1, updated_at = ?
        WHERE id = ?
        """,
        (variant.model_dump_json(), ts, card_id),
    )
    conn.commit()
    updated = conn.execute("SELECT * FROM recall_cards WHERE id = ?", (card_id,)).fetchone()
    assert updated is not None
    return row_to_recall_card(updated, now=ts_dt)


def evaluate_free_text_answer(
    conn: sqlite3.Connection,
    settings: Settings,
    llm_client: ConsultLLMClient,
    card_id: str,
    user_answer: str,
    use_variant: bool = True,
) -> AnswerCheckResponse:
    """Compare user's typed recall attempt against the card's verified threshold and traps."""
    card_row = conn.execute(
        "SELECT * FROM recall_cards WHERE id = ? AND deleted_at IS NULL",
        (card_id,),
    ).fetchone()
    if card_row is None:
        raise ValueError(f"Recall card '{card_id}' not found.")

    scenario = str(card_row["base_scenario"])
    question = str(card_row["prompt_question"])
    if use_variant and card_row["active_variant_json"]:
        variant = json.loads(card_row["active_variant_json"])
        scenario = str(variant.get("scenario") or scenario)
        question = str(variant.get("prompt_question") or question)

    user_prompt = (
        f"SCENARIO:\n{scenario}\n\n"
        f"PROMPT QUESTION:\n{question}\n\n"
        f"VERIFIED TARGET DIAGNOSIS:\n{card_row['target_diagnosis']}\n\n"
        f"VERIFIED MANAGEMENT THRESHOLD / ACTION:\n{card_row['management_threshold']}\n\n"
        f"RATIONALE & TRAPS:\n{card_row['rationale_and_citation']}\n\n"
        f"TRAINEE RECALL ATTEMPT:\n{user_answer.strip()}"
    )
    return _call_structured_json(
        llm_client=llm_client,
        response_model=AnswerCheckResponse,
        system_prompt=ANSWER_CHECK_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        model=settings.llm_model,
        temperature=0.1,
    )


def _summarize_option_text(text: str, max_chars: int = 210) -> str:
    """Compact multi-line recall text into a clean single MCQ choice string."""
    compact = re.sub(r"\s+", " ", text.strip())
    if len(compact) <= max_chars:
        return compact
    trimmed = compact[: max_chars - 1].rsplit(" ", 1)[0].rstrip(".,;:")
    return f"{trimmed}…"


def _build_shuffled_mcq_response(
    *,
    card_id: str,
    question: str,
    raw_options: Sequence[dict[str, Any]],
    source: str,
    cached: bool,
) -> CardMCQResponse:
    shuffled = [
        CardMCQOption(
            text=str(opt["text"]),
            is_correct=bool(opt["is_correct"]),
            explanation=str(opt["explanation"]),
        )
        for opt in raw_options
    ]
    random.shuffle(shuffled)
    correct_idx = next((idx for idx, opt in enumerate(shuffled) if opt.is_correct), 0)
    src_literal: Literal["ai", "deck_fallback"] = "ai" if source == "ai" else "deck_fallback"
    return CardMCQResponse(
        card_id=card_id,
        question=question,
        options=shuffled,
        correct_index=correct_idx,
        source=src_literal,
        cached=cached,
    )


def generate_card_mcq(
    conn: sqlite3.Connection,
    settings: Settings,
    llm_client: Optional[ConsultLLMClient],
    card_id: str,
    *,
    use_variant: bool = True,
    force_refresh: bool = False,
) -> CardMCQResponse:
    """Return a shuffled 4-option MCQ for a recall card using cached AI options or deck fallback."""
    card_row = conn.execute(
        "SELECT * FROM recall_cards WHERE id = ? AND deleted_at IS NULL",
        (card_id,),
    ).fetchone()
    if card_row is None:
        raise ValueError(f"Recall card '{card_id}' not found.")

    scenario = str(card_row["base_scenario"])
    question = str(card_row["prompt_question"])
    if use_variant and card_row["active_variant_json"]:
        try:
            variant = json.loads(card_row["active_variant_json"])
            scenario = str(variant.get("scenario") or scenario)
            question = str(variant.get("prompt_question") or question)
        except json.JSONDecodeError:
            pass

    target_dx = str(card_row["target_diagnosis"])
    mgmt = str(card_row["management_threshold"])
    rationale = str(card_row["rationale_and_citation"] or "")
    cache_key = hashlib.sha256(f"{scenario}\n{question}\n{mgmt}".encode("utf-8")).hexdigest()[:16]

    if not force_refresh and card_row["mcq_cache_json"]:
        try:
            cache_obj = json.loads(card_row["mcq_cache_json"])
            cached_opts = cache_obj.get("options") or []
            cached_source = str(cache_obj.get("source") or "ai")
            if (
                cache_obj.get("key") == cache_key
                and len(cached_opts) == 4
                and sum(1 for o in cached_opts if bool(o.get("is_correct"))) == 1
                and not (cached_source == "deck_fallback" and llm_client is not None)
            ):
                return _build_shuffled_mcq_response(
                    card_id=card_id,
                    question=question,
                    raw_options=cached_opts,
                    source=cached_source,
                    cached=True,
                )
        except json.JSONDecodeError:
            pass

    raw_options: list[dict[str, Any]]
    source: str
    if llm_client is not None:
        user_prompt = (
            f"SCENARIO:\n{scenario}\n\n"
            f"PROMPT QUESTION:\n{question}\n\n"
            f"VERIFIED TARGET DIAGNOSIS:\n{target_dx}\n\n"
            f"VERIFIED MANAGEMENT THRESHOLD / ACTION:\n{mgmt}\n\n"
            f"RATIONALE & TRAPS:\n{rationale}\n\n"
            "Generate 4 comparable board-style options (1 correct, 3 realistic distractors) directly answering PROMPT QUESTION."
        )
        llm_out: CardMCQLLMOutput = _call_structured_json(
            llm_client=llm_client,
            response_model=CardMCQLLMOutput,
            system_prompt=MCQ_GEN_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            model=settings.llm_model,
            temperature=0.35,
        )
        correct_count = sum(1 for o in llm_out.options if o.is_correct)
        if len(llm_out.options) != 4 or correct_count != 1:
            raise ValueError(
                f"MCQ generator returned {len(llm_out.options)} options with {correct_count} marked correct."
            )
        raw_options = [
            {
                "text": o.text.strip(),
                "is_correct": bool(o.is_correct),
                "explanation": o.explanation.strip(),
            }
            for o in llm_out.options
        ]
        source = "ai"
    else:
        correct_text = _summarize_option_text(mgmt)
        peer_rows = conn.execute(
            """
            SELECT target_diagnosis, management_threshold
            FROM recall_cards
            WHERE deleted_at IS NULL AND id != ?
            ORDER BY CASE WHEN specialty = ? THEN 0 ELSE 1 END, RANDOM()
            LIMIT 24
            """,
            (card_id, str(card_row["specialty"])),
        ).fetchall()
        distractors: list[dict[str, Any]] = []
        seen_texts = {correct_text.lower()}
        for peer in peer_rows:
            cand = _summarize_option_text(str(peer["management_threshold"]))
            if cand.lower() in seen_texts or len(cand) < 8:
                continue
            seen_texts.add(cand.lower())
            distractors.append(
                {
                    "text": cand,
                    "is_correct": False,
                    "explanation": f"Belongs to {peer['target_diagnosis']}, not {target_dx}.",
                }
            )
            if len(distractors) == 3:
                break
        if len(distractors) < 3:
            raise ValueError(
                "LLM_API_KEY is not configured and fewer than 3 other cards exist to build offline MCQ distractors."
            )
        raw_options = [
            {
                "text": correct_text,
                "is_correct": True,
                "explanation": f"Matches the verified rule for {target_dx}.",
            },
            *distractors,
        ]
        source = "deck_fallback"

    conn.execute(
        "UPDATE recall_cards SET mcq_cache_json = ? WHERE id = ?",
        (
            json.dumps({"key": cache_key, "source": source, "options": raw_options}, ensure_ascii=False),
            card_id,
        ),
    )
    conn.commit()
    return _build_shuffled_mcq_response(
        card_id=card_id,
        question=question,
        raw_options=raw_options,
        source=source,
        cached=False,
    )


def submit_card_review(
    conn: sqlite3.Connection,
    card_id: str,
    req: CardReviewRequest,
    now: datetime | None = None,
) -> CardReviewResponse:
    """Apply FSRS scheduling, append review_log, and update local illness_scripts stats."""
    card_row = conn.execute(
        "SELECT * FROM recall_cards WHERE id = ? AND deleted_at IS NULL",
        (card_id,),
    ).fetchone()
    if card_row is None:
        raise ValueError(f"Recall card '{card_id}' not found.")

    ts_dt = now or datetime.now(timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=timezone.utc)
    ts = ts_dt.isoformat()

    outcome = schedule_review(card_row["fsrs_state_json"], rating=req.rating, now=ts_dt)
    due_iso = outcome.due_at.isoformat()

    conn.execute(
        """
        UPDATE recall_cards
        SET fsrs_state_json = ?, due_date = ?, updated_at = ?
        WHERE id = ?
        """,
        (outcome.next_state.to_json(), due_iso, ts, card_id),
    )
    conn.execute(
        """
        INSERT INTO review_logs (id, card_id, rating, reviewed_at, response_text, card_mutated)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            str(uuid.uuid4()),
            card_id,
            req.rating,
            ts,
            req.response_text.strip() if req.response_text else None,
            1 if req.card_mutated else 0,
        ),
    )

    script_times_tested: int | None = None
    if card_row["script_id"]:
        conn.execute(
            """
            UPDATE illness_scripts
            SET times_tested = times_tested + 1, last_reviewed = ?, updated_at = ?
            WHERE id = ?
            """,
            (ts[:10], ts, card_row["script_id"]),
        )
        s_row = conn.execute(
            "SELECT times_tested FROM illness_scripts WHERE id = ?",
            (card_row["script_id"],),
        ).fetchone()
        if s_row is not None:
            script_times_tested = int(s_row["times_tested"])

    conn.commit()
    updated_row = conn.execute("SELECT * FROM recall_cards WHERE id = ?", (card_id,)).fetchone()
    assert updated_row is not None
    return CardReviewResponse(
        card=row_to_recall_card(updated_row, now=ts_dt),
        interval_label=outcome.interval_label,
        next_due=due_iso,
        script_times_tested=script_times_tested,
    )


def update_recall_card(
    conn: sqlite3.Connection,
    card_id: str,
    payload: CardUpdateRequest,
    now: datetime | None = None,
) -> RecallCardOut:
    """Update status, editable card text, or reset active mutation variant."""
    row = conn.execute(
        "SELECT * FROM recall_cards WHERE id = ? AND deleted_at IS NULL",
        (card_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"Recall card '{card_id}' not found.")

    updates: list[str] = []
    values: list[Any] = []
    for field in (
        "status",
        "base_scenario",
        "prompt_question",
        "target_diagnosis",
        "management_threshold",
        "rationale_and_citation",
    ):
        val = getattr(payload, field)
        if val is not None:
            updates.append(f"{field} = ?")
            values.append(val.strip() if isinstance(val, str) else val)

    if payload.clear_variant:
        updates.append("active_variant_json = NULL")

    if updates:
        ts_dt = now or datetime.now(timezone.utc)
        if ts_dt.tzinfo is None:
            ts_dt = ts_dt.replace(tzinfo=timezone.utc)
        updates.append("updated_at = ?")
        values.append(ts_dt.isoformat())
        values.append(card_id)
        conn.execute(f"UPDATE recall_cards SET {', '.join(updates)} WHERE id = ?", values)
        conn.commit()

    updated = conn.execute("SELECT * FROM recall_cards WHERE id = ?", (card_id,)).fetchone()
    assert updated is not None
    return row_to_recall_card(updated, now=now)


def get_train_summary(conn: sqlite3.Connection, now: datetime | None = None) -> TrainSummaryResponse:
    """Return high-level Phase 3 queue counters."""
    ts_dt = now or datetime.now(timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=timezone.utc)
    ts = ts_dt.isoformat()

    due_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM recall_cards WHERE deleted_at IS NULL AND status = 'approved' AND due_date <= ?",
            (ts,),
        ).fetchone()[0]
    )
    approved_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM recall_cards WHERE deleted_at IS NULL AND status = 'approved'"
        ).fetchone()[0]
    )
    draft_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM recall_cards WHERE deleted_at IS NULL AND status = 'draft'"
        ).fetchone()[0]
    )
    archived_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM recall_cards WHERE deleted_at IS NULL AND status = 'archived'"
        ).fetchone()[0]
    )
    total_reviews = int(conn.execute("SELECT COUNT(*) FROM review_logs").fetchone()[0])
    personal_miss_due = int(
        conn.execute(
            "SELECT COUNT(*) FROM recall_cards WHERE deleted_at IS NULL AND status = 'approved' AND due_date <= ? AND priority_tag IN ('Personal miss', 'Mimic')",
            (ts,),
        ).fetchone()[0]
    )
    script_count = int(conn.execute("SELECT COUNT(*) FROM illness_scripts").fetchone()[0])
    guideline_count = int(conn.execute("SELECT COUNT(*) FROM guidelines").fetchone()[0])

    return TrainSummaryResponse(
        due_count=due_count,
        approved_count=approved_count,
        draft_count=draft_count,
        archived_count=archived_count,
        total_reviews=total_reviews,
        personal_miss_due=personal_miss_due,
        script_count=script_count,
        guideline_count=guideline_count,
    )


def list_train_queue(
    conn: sqlite3.Connection,
    filter_mode: str = "due",
    system: Optional[str] = None,
    card_mode: Optional[str] = None,
    source: Optional[str] = None,
    randomize: Optional[bool] = None,
    limit: int = 50,
    now: datetime | None = None,
) -> TrainQueueResponse:
    """Return FSRS-scheduled training or deck cards, randomized across due cards by default."""
    ts_dt = now or datetime.now(timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=timezone.utc)
    ts = ts_dt.isoformat()

    clauses = ["deleted_at IS NULL"]
    params: list[Any] = []

    if filter_mode == "due":
        clauses.append("status = 'approved'")
        clauses.append("due_date <= ?")
        params.append(ts)
    elif filter_mode in ("approved", "draft", "archived"):
        clauses.append("status = ?")
        params.append(filter_mode)
    # "all" keeps all non-deleted cards

    if system and system.lower() != "all":
        clauses.append("specialty = ?")
        params.append(system)
    if card_mode and card_mode.lower() != "all":
        clauses.append("card_mode = ?")
        params.append(card_mode)

    if source and source.lower() != "all":
        src = source.strip()
        src_lower = src.lower()
        notion_guideline_subquery = "SELECT id FROM guidelines WHERE filename = ?"
        if src_lower == "notion":
            clauses.append(
                f"(script_id IS NOT NULL OR card_mode = 'cold_recall' OR guideline_id IN ({notion_guideline_subquery}))"
            )
            params.append(NOTION_COMPILED_FILENAME)
        elif src_lower == "guideline":
            clauses.append(
                f"(source_consult_id IS NULL AND card_mode != 'consult_derived' "
                f"AND script_id IS NULL AND card_mode != 'cold_recall' "
                f"AND (guideline_id IS NULL OR guideline_id NOT IN ({notion_guideline_subquery})))"
            )
            params.append(NOTION_COMPILED_FILENAME)
        elif src_lower == "consult":
            clauses.append("(card_mode = 'consult_derived' OR source_consult_id IS NOT NULL)")
        elif src_lower.startswith("guideline:"):
            gid = src.split(":", 1)[1].strip()
            if not gid:
                raise ValueError("Guideline source filter requires an ID after 'guideline:'.")
            clauses.append("guideline_id = ?")
            params.append(gid)
        elif src_lower.startswith("script:"):
            sid = src.split(":", 1)[1].strip()
            if not sid:
                raise ValueError("Script source filter requires an ID after 'script:'.")
            clauses.append("script_id = ?")
            params.append(sid)
        else:
            raise ValueError(
                f"Unsupported source filter '{source}'. Use 'all', 'notion', 'guideline', 'consult', or 'guideline:<id>'."
            )

    use_random = (filter_mode == "due") if randomize is None else bool(randomize)
    order_sql = "RANDOM()" if use_random else "due_date ASC, updated_at DESC"

    where_sql = " AND ".join(clauses)
    rows = conn.execute(
        f"""
        SELECT * FROM recall_cards
        WHERE {where_sql}
        ORDER BY {order_sql}
        LIMIT ?
        """,
        (*params, max(1, min(limit, 200))),
    ).fetchall()

    due_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM recall_cards WHERE deleted_at IS NULL AND status = 'approved' AND due_date <= ?",
            (ts,),
        ).fetchone()[0]
    )
    total_matching = int(
        conn.execute(f"SELECT COUNT(*) FROM recall_cards WHERE {where_sql}", params).fetchone()[0]
    )

    cards = [row_to_recall_card(r, now=ts_dt) for r in rows]
    return TrainQueueResponse(cards=cards, due_count=due_count, total_matching=total_matching)
