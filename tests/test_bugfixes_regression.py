"""Regression tests verifying fixes for reported clinical, backend, and ingestion bugs."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import struct
import threading

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.cases import _library_fingerprint, _retrieve_case_chunks
from backend.config import Settings
from backend.db import db_session, init_db
from backend.fsrs import DEFAULT_W, FSRSCardState, _next_difficulty, new_card_state_json, schedule_review
from backend.ingest import OpenAIEmbeddingClient, ingest_guideline
from backend.main import create_app
from backend.models import (
    ConsultLLMOutput,
    GenerateScenarioRequest,
    NotionScriptRawPayload,
    ScenarioBatchLLMOutput,
    ScenarioMutateLLMOutput,
    SearchHit,
)
from backend.notion_scripts import import_notion_illness_scripts
from backend.rag import ConsultRetrievalResult, _enrich_with_dominant_management_chunks
from backend.scenario_gen import generate_scenario_cards, mutate_card_scenario
from backend.verify import is_excerpt_in_chunk, verify_consult_output


def _make_settings(
    tmp_path: Path,
    *,
    llm_api_key: str = "dummy-llm",
    embedding_api_key: str = "dummy-emb",
    llm_model: str = "gpt-4.1",
    embedding_model: str = "text-embedding-3-small",
    min_cosine: float = 0.45,
    top_k: int = 10,
    app_token: str = "tok-123",
) -> Settings:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        llm_base_url="https://example.invalid/v1",
        llm_api_key=llm_api_key,
        llm_model=llm_model,
        embedding_model=embedding_model,
        embedding_api_key=embedding_api_key,
        app_token=app_token,
        min_cosine=min_cosine,
        top_k=top_k,
        data_dir=data_dir,
        frontend_dist=tmp_path / "missing_dist",
    )


def _make_pdf_bytes(*paragraphs: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 70
    page.insert_text((60, y), "Surgical Clinical Practice Guideline", fontsize=14, fontname="hebo")
    y += 30
    for para in paragraphs:
        page.insert_textbox(
            pymupdf.Rect(60, y, 535, min(800, y + 120)),
            para,
            fontsize=10,
            fontname="helv",
        )
        y += 125
        if y > 700:
            page = doc.new_page(width=595, height=842)
            y = 70
    data = doc.tobytes()
    doc.close()
    return data


def _vec_blob(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


class _DummyEmbedder:
    def __init__(self, dim: int = 4) -> None:
        self.dim = dim

    def embed(self, texts, model: str) -> list[list[float]]:
        out: list[list[float]] = []
        for idx, t in enumerate(texts):
            v = [0.0] * self.dim
            v[idx % self.dim] = 1.0
            if "cholecyst" in t.lower():
                v[0] += 0.5
            out.append(v)
        return out


class TestGroundingAndVerificationFixes:
    def test_verify_consult_requires_verified_citation_per_chunk(self, tmp_path: Path) -> None:
        """Bug #1: citing a chunk in evidence_chunk_ids stays ungrounded unless its excerpt verified."""
        settings = _make_settings(tmp_path)
        init_db(settings.db_path)
        c1_id = "chunk-verified-1"
        c2_id = "chunk-failed-2"
        with db_session(settings.db_path) as conn:
            conn.execute(
                """
                INSERT INTO guidelines (id, title, specialty, year, filename, page_count, chunk_count, embedding_model, report_json, created_at)
                VALUES ('g1', 'WSES 2020', 'Biliary', 2020, 'g1.pdf', 5, 2, 'm1', '{}', '2026-01-01T00:00:00Z')
                """
            )
            conn.execute(
                "INSERT INTO chunks (id, guideline_id, page_number, section_header, kind, content) VALUES (?, 'g1', 1, 'Management', 'text', ?)",
                (c1_id, "Early laparoscopic cholecystectomy within 72 hours of symptom onset is recommended."),
            )
            conn.execute(
                "INSERT INTO chunks (id, guideline_id, page_number, section_header, kind, content) VALUES (?, 'g1', 2, 'Imaging', 'text', ?)",
                (c2_id, "Right upper quadrant abdominal ultrasound is the initial diagnostic imaging modality."),
            )

            raw = ConsultLLMOutput.model_validate(
                {
                    "ranked_differential": [
                        {
                            "condition": "Acute cholecystitis",
                            "probability_tier": "High",
                            "discriminating_features": "RUQ pain and fever",
                            "evidence_chunk_ids": [c1_id, c2_id],
                        },
                        {
                            "condition": "Mirizzi syndrome",
                            "probability_tier": "Moderate",
                            "discriminating_features": "External CBD compression",
                            "evidence_chunk_ids": [c2_id],
                        },
                    ],
                    "discriminating_workup": [],
                    "management_algorithm": {
                        "unstable_patient": "Resuscitate and drain",
                        "stable_patient": "Early cholecystectomy",
                        "operative_trigger": "Murphy sign",
                        "evidence_chunk_ids": [c2_id],
                    },
                    "surgical_pearls_and_pitfalls": [],
                    "citations": [
                        {
                            "chunk_id": c1_id,
                            "exact_excerpt": "Early laparoscopic cholecystectomy within 72 hours of symptom onset",
                        },
                        {
                            "chunk_id": c2_id,
                            "exact_excerpt": "Fabricated excerpt claiming MRI MRCP is mandatory first line",
                        },
                    ],
                    "insufficient_evidence": False,
                    "evidence_gap_note": None,
                }
            )
            res = verify_consult_output(conn, raw, retrieved_chunk_ids=[c1_id, c2_id])

        assert res.insufficient_evidence is False
        assert res.verification.citations_returned == 2
        assert res.verification.citations_verified == 1
        assert res.ranked_differential[0].evidence_chunk_ids == [c1_id]
        assert res.ranked_differential[0].ungrounded is False
        assert res.ranked_differential[1].evidence_chunk_ids == []
        assert res.ranked_differential[1].ungrounded is True
        assert res.management_algorithm.evidence_chunk_ids == []
        assert res.management_algorithm.ungrounded is True
        assert res.verification.items_ungrounded == 2

    def test_is_excerpt_in_chunk_rejects_trivial_substrings(self) -> None:
        """Bug #2: 1-word or trivial substrings cannot pass verbatim citation checks."""
        chunk = (
            "Patients presenting with acute calculous cholecystitis should undergo early "
            "laparoscopic cholecystectomy within 72 hours of hospital admission."
        )
        assert is_excerpt_in_chunk("surgery", chunk) is False
        assert is_excerpt_in_chunk("a", chunk) is False
        assert is_excerpt_in_chunk("acute calculous cholecystitis", chunk) is False
        assert is_excerpt_in_chunk("early laparoscopic cholecystectomy", chunk) is False
        assert (
            is_excerpt_in_chunk("early laparoscopic cholecystectomy within 72 hours", chunk)
            is True
        )


class TestScenarioForgeAndNotionFixes:
    def test_scenario_forge_system_isolation_and_guideline_lookup(self, tmp_path: Path) -> None:
        """Bug #3: constrained system/script requests never fall back to unrelated guidelines."""
        settings = _make_settings(tmp_path)
        settings.pdfs_dir.mkdir(parents=True, exist_ok=True)
        init_db(settings.db_path)
        embedder = _DummyEmbedder()

        class _MockForgeLLM:
            def generate_structured_json(self, response_model, system_prompt, user_prompt, model, temperature=0.2):
                assert response_model is ScenarioBatchLLMOutput
                m = re.search(
                    r'<chunk id="([^"]+)">\n[^\n]+\n(.+?)\n</chunk>',
                    user_prompt,
                    re.DOTALL,
                )
                assert m is not None
                cid = m.group(1)
                words = m.group(2).strip().split()
                excerpt = " ".join(words[:10])
                return ScenarioBatchLLMOutput.model_validate(
                    {
                        "cards": [
                            {
                                "base_scenario": "34F post-RYGB presents with intermittent colicky abdominal pain.",
                                "prompt_question": "What is the urgent operative decision?",
                                "target_diagnosis": "Internal hernia",
                                "management_threshold": "Urgent diagnostic laparoscopy",
                                "rationale_and_citation": "Normal CT does not exclude internal hernia.",
                                "escalation_step2": None,
                                "citations": [{"chunk_id": cid, "exact_excerpt": excerpt}],
                            }
                        ]
                    }
                )

        with db_session(settings.db_path) as conn:
            ingest_guideline(
                conn=conn,
                settings=settings,
                pdf_bytes=_make_pdf_bytes(
                    "Acute appendicitis in adults is managed by laparoscopic appendectomy with perioperative antibiotics and fluid resuscitation."
                ),
                filename="appendicitis.pdf",
                title="WSES Appendicitis",
                specialty="Emergency",
                year=2020,
                embedding_client=embedder,  # type: ignore[arg-type]
            )

            # Request Bariatric when only Emergency PDF exists -> must raise ValueError, not leak appendicitis
            with pytest.raises(ValueError, match="Bariatric"):
                generate_scenario_cards(
                    conn=conn,
                    settings=settings,
                    llm_client=_MockForgeLLM(),  # type: ignore[arg-type]
                    req=GenerateScenarioRequest(mode="standard", system="Bariatric", count=1),
                )

            # Now upload a Bariatric PDF (no Bariatric Notion script exists) -> finds Bariatric PDF chunks
            ingest_guideline(
                conn=conn,
                settings=settings,
                pdf_bytes=_make_pdf_bytes(
                    "Petersen space internal hernia after Roux-en-Y gastric bypass requires urgent diagnostic laparoscopy even when CT imaging is normal."
                ),
                filename="bariatric.pdf",
                title="Bariatric Complications",
                specialty="Bariatric",
                year=2024,
                embedding_client=embedder,  # type: ignore[arg-type]
            )

            res = generate_scenario_cards(
                conn=conn,
                settings=settings,
                llm_client=_MockForgeLLM(),  # type: ignore[arg-type]
                req=GenerateScenarioRequest(mode="standard", system="Bariatric", count=1),
            )
            assert res.created_count == 1
            assert res.cards[0].specialty == "Bariatric"
            assert res.cards[0].grounded is True

    def test_notion_reimport_preserves_chunk_ids_and_card_mutation(self, tmp_path: Path) -> None:
        """Bug #7: deterministic Notion chunk IDs stay valid across re-imports for card mutations."""
        settings = _make_settings(tmp_path)
        settings.pdfs_dir.mkdir(parents=True, exist_ok=True)
        init_db(settings.db_path)
        embedder = _DummyEmbedder()

        raw_script = NotionScriptRawPayload(
            id="page-chol-1",
            title="Acute Cholangitis",
            url="https://www.notion.so/Acute-Cholangitis-0123456789abcdef0123456789abcdef",
            text=(
                '<properties>\n{"Condition": "Acute Cholangitis", "System": "HPB", '
                '"Type": "Disease script", "Priority": "High-frequency", "Status": "Active"}\n</properties>\n'
                "<content>\n"
                "## Operative Management\n\n"
                "Grade III acute cholangitis with organ dysfunction requires urgent biliary "
                "decompression via ERCP after initial sepsis resuscitation and broad-spectrum antibiotics.\n"
                "</content>"
            ),
        )

        class _MockMutationLLM:
            def generate_structured_json(self, response_model, system_prompt, user_prompt, model, temperature=0.35):
                assert response_model is ScenarioMutateLLMOutput
                m = re.search(r'<chunk id="([^"]+)">', user_prompt)
                assert m is not None
                cid = m.group(1)
                return ScenarioMutateLLMOutput.model_validate(
                    {
                        "key_mutation": "Elderly patient on apixaban with hypotension",
                        "scenario": "78M on apixaban presents with fever, jaundice, BP 82/50.",
                        "prompt_question": "What is the priority intervention?",
                        "escalation_step2": None,
                        "citations": [
                            {
                                "chunk_id": cid,
                                "exact_excerpt": "urgent biliary decompression via ERCP after initial sepsis resuscitation",
                            }
                        ],
                    }
                )

        with db_session(settings.db_path) as conn:
            import_notion_illness_scripts(
                conn=conn,
                settings=settings,
                raw_scripts=[raw_script],
                embedding_client=embedder,  # type: ignore[arg-type]
                embed_chunks=True,
            )
            first_ids = [r["id"] for r in conn.execute("SELECT id FROM chunks ORDER BY id").fetchall()]
            assert len(first_ids) >= 1

            now_iso = datetime.now(timezone.utc).isoformat()
            card_id = "card-consult-derived-notion"
            conn.execute(
                """
                INSERT INTO recall_cards (
                    id, source_consult_id, script_id, guideline_id, specialty, card_mode, priority_tag,
                    base_scenario, prompt_question, target_diagnosis, management_threshold,
                    rationale_and_citation, citations_json, grounded, status,
                    fsrs_state_json, due_date, updated_at
                ) VALUES (?, NULL, NULL, NULL, 'HPB', 'consult_derived', 'High-frequency',
                          '62M fever jaundice RUQ pain', 'Next step?', 'Acute Cholangitis',
                          'Urgent ERCP drainage', 'Do not delay drainage', ?, 1, 'approved',
                          ?, ?, ?)
                """,
                (
                    card_id,
                    json.dumps(
                        [
                            {
                                "chunk_id": first_ids[0],
                                "guideline_id": "g",
                                "guideline_title": "Notion Illness Scripts",
                                "kind": "text",
                                "page_number": 1,
                                "section": "Acute Cholangitis — Operative Management",
                                "exact_excerpt": "urgent biliary decompression via ERCP after initial sepsis resuscitation",
                            }
                        ]
                    ),
                    new_card_state_json(),
                    now_iso,
                    now_iso,
                ),
            )

            import_notion_illness_scripts(
                conn=conn,
                settings=settings,
                raw_scripts=[raw_script],
                embedding_client=embedder,  # type: ignore[arg-type]
                embed_chunks=True,
            )
            second_ids = [r["id"] for r in conn.execute("SELECT id FROM chunks ORDER BY id").fetchall()]
            assert second_ids == first_ids

            mutated = mutate_card_scenario(
                conn=conn,
                settings=settings,
                llm_client=_MockMutationLLM(),  # type: ignore[arg-type]
                card_id=card_id,
            )
            assert mutated.mutation_count == 1
            assert mutated.active_variant is not None
            assert mutated.active_variant.scenario.startswith("78M on apixaban")


class TestFSRS5AndEmbeddingClientFixes:
    def test_fsrs5_subday_growth_damping_and_short_term_stability(self) -> None:
        """Bug #5: <24h reviews grow stability, difficulty uses linear damping, short-term uses w17/w18."""
        t0 = datetime(2026, 5, 1, 20, 0, tzinfo=timezone.utc)
        t_12h = datetime(2026, 5, 2, 8, 0, tzinfo=timezone.utc)
        review_card = FSRSCardState(
            state="review",
            stability=10.0,
            difficulty=5.0,
            elapsed_days=0,
            scheduled_days=10,
            reps=2,
            lapses=0,
            last_review=t0.isoformat(),
        )
        out = schedule_review(review_card.to_json(), rating=3, now=t_12h)
        assert out.next_state.elapsed_days == 0
        assert out.next_state.stability > 10.0

        d_next = _next_difficulty(8.5, 1)
        assert 8.8 < d_next < 9.1

        learn_card = FSRSCardState(
            state="learning",
            stability=DEFAULT_W[2],
            difficulty=5.28,
            elapsed_days=0,
            scheduled_days=0,
            reps=1,
            lapses=0,
            last_review=t0.isoformat(),
        )
        out_learn_good = schedule_review(
            learn_card.to_json(),
            rating=3,
            now=datetime(2026, 5, 1, 20, 10, tzinfo=timezone.utc),
        )
        assert out_learn_good.next_state.state == "review"
        assert pytest.approx(out_learn_good.next_state.stability, rel=1e-3) == 4.4669

    def test_embedding_client_respects_daily_cooldown_and_splits_cooled_tpm_batches(self, monkeypatch) -> None:
        """Bug #6: avoid re-hammering daily-exhausted keys; preserve message for TPM batch splits."""
        from openai import RateLimitError

        slept: list[float] = []
        monkeypatch.setattr("backend.ingest.time.sleep", lambda s: slept.append(s))

        class _FakeItem:
            def __init__(self, index: int, embedding: list[float]) -> None:
                self.index = index
                self.embedding = embedding

        class _FakeResp:
            def __init__(self, n: int) -> None:
                self.data = [_FakeItem(i, [float(i)]) for i in range(n)]

        daily_calls: dict[str, int] = {"k1": 0, "k2": 0}

        class _DailyEmb:
            def __init__(self, key: str) -> None:
                self.key = key

            def create(self, model, input):
                daily_calls[self.key] += 1
                req = httpx.Request("POST", "https://example.com/embeddings")
                resp = httpx.Response(429, request=req)
                raise RateLimitError(
                    "Embed content requests per day limit exceeded. Please retry in 10h00m00s.",
                    response=resp,
                    body=None,
                )

        class _FakeDailyOpenAI:
            def __init__(self, api_key: str, **_kw) -> None:
                self.embeddings = _DailyEmb(api_key)

        monkeypatch.setattr("openai.OpenAI", _FakeDailyOpenAI)
        client_daily = OpenAIEmbeddingClient(api_key="k1, k2")
        with pytest.raises(RateLimitError):
            client_daily.embed(["chunk 1"], model="gemini-embedding-001")
        assert daily_calls == {"k1": 1, "k2": 1}

        with pytest.raises(RateLimitError):
            client_daily.embed(["chunk 2"], model="gemini-embedding-001")
        assert daily_calls == {"k1": 1, "k2": 1}
        assert slept == []

        tpm_calls: list[tuple[str, int]] = []
        k2_call_count = 0

        class _MixedEmb:
            def __init__(self, key: str) -> None:
                self.key = key

            def create(self, model, input):
                nonlocal k2_call_count
                tpm_calls.append((self.key, len(input)))
                req = httpx.Request("POST", "https://example.com/embeddings")
                resp = httpx.Response(429, request=req)
                if self.key == "k1":
                    if len(input) > 16:
                        raise RateLimitError(
                            "429 Resource has been exhausted. Please retry in 2.0s.",
                            response=resp,
                            body=None,
                        )
                    return _FakeResp(len(input))
                k2_call_count += 1
                if k2_call_count == 1:
                    return _FakeResp(len(input))
                raise RateLimitError(
                    "Embed content requests per day limit exceeded. Please retry in 12h00m00s.",
                    response=resp,
                    body=None,
                )

        class _FakeMixedOpenAI:
            def __init__(self, api_key: str, **_kw) -> None:
                self.embeddings = _MixedEmb(api_key)

        monkeypatch.setattr("openai.OpenAI", _FakeMixedOpenAI)
        slept.clear()
        client_mixed = OpenAIEmbeddingClient(api_key="k1, k2")
        assert len(client_mixed.embed([f"a{i}" for i in range(32)], model="m")) == 32

        tpm_calls.clear()
        res2 = client_mixed.embed([f"b{i}" for i in range(32)], model="m")
        assert len(res2) == 32
        assert tpm_calls[0] == ("k2", 32)
        assert ("k1", 16) in tpm_calls


class TestCasesAndRagRetrievalFixes:
    def test_case_retrieval_reserves_phase_hybrid_slots(self, tmp_path: Path, monkeypatch) -> None:
        """Bug #8: generic proc_bm25 cannot starve phase-specific hybrid retrieval down to 2 slots."""
        settings = _make_settings(tmp_path, top_k=10, min_cosine=0.45)
        init_db(settings.db_path)

        def _hit(cid: str, section: str) -> SearchHit:
            return SearchHit(
                chunk_id=cid,
                guideline_id="g1",
                guideline_title="WSES",
                specialty="Biliary",
                year=2020,
                page_number=2,
                section_header=section,
                kind="text",
                content=f"{section} detailed clinical evidence text exceeding eighty chars easily in length.",
                cosine_score=0.75,
            )

        proc_hits = [_hit(f"proc-{i}", "General Overview") for i in range(10)]
        phase_hits = [_hit(f"phase-{i}", "Pre-Op Lab Protocol") for i in range(10)]

        monkeypatch.setattr("backend.cases.bm25_search", lambda *a, **kw: proc_hits)
        monkeypatch.setattr(
            "backend.cases.consult_retrieve",
            lambda **kw: ConsultRetrievalResult(
                retrieved_chunks=phase_hits,
                best_cosine=0.75,
                re_index_needed_guidelines=[],
                sanitized_fts_query="cholecystectomy",
            ),
        )

        with db_session(settings.db_path) as conn:
            case_row = {"title": "Laparoscopic Cholecystectomy", "search_keywords": "cholecystectomy"}
            merged, best_cos, _warn = _retrieve_case_chunks(
                conn=conn,
                index_cache=None,  # type: ignore[arg-type]
                settings=settings,
                embedding_client=None,
                case_row=case_row,  # type: ignore[arg-type]
                phase="preop",
            )

        assert best_cos == 0.75
        assert len(merged) == 12
        phase_count = sum(1 for h in merged if h.chunk_id.startswith("phase-"))
        assert phase_count >= 8

    def test_case_retrieval_caps_manual_notes_to_preserve_guideline_pdfs(self, tmp_path: Path, monkeypatch) -> None:
        """Dense manual_note scripts must not crowd out peer-reviewed guideline PDF chunks."""
        settings = _make_settings(tmp_path, top_k=10, min_cosine=0.45)
        init_db(settings.db_path)

        def _hit(cid: str, kind: str, title: str) -> SearchHit:
            return SearchHit(
                chunk_id=cid,
                guideline_id="g1" if kind == "manual_note" else "g2",
                guideline_title=title,
                specialty="Bariatric",
                year=2020,
                page_number=2,
                section_header="Management",
                kind=kind,
                content=f"{title} detailed clinical evidence text exceeding eighty chars easily in length.",
                cosine_score=0.72,
            )

        proc_hits = [_hit(f"note-p-{i}", "manual_note", "Notion Illness Scripts") for i in range(10)] + [
            _hit(f"pdf-p-{i}", "text", "BOMSS 2020") for i in range(6)
        ]
        phase_hits = [_hit(f"note-h-{i}", "manual_note", "Notion Illness Scripts") for i in range(8)] + [
            _hit(f"pdf-h-{i}", "text", "ERAS Bariatric 2022") for i in range(6)
        ]

        monkeypatch.setattr("backend.cases.bm25_search", lambda *a, **kw: proc_hits)
        monkeypatch.setattr(
            "backend.cases.consult_retrieve",
            lambda **kw: ConsultRetrievalResult(
                retrieved_chunks=phase_hits,
                best_cosine=0.72,
                re_index_needed_guidelines=[],
                sanitized_fts_query="rygb",
            ),
        )

        with db_session(settings.db_path) as conn:
            case_row = {"title": "Roux-en-Y Gastric Bypass (RYGB)", "search_keywords": "RYGB bariatric"}
            merged, _best_cos, _warn = _retrieve_case_chunks(
                conn=conn,
                index_cache=None,  # type: ignore[arg-type]
                settings=settings,
                embedding_client=None,
                case_row=case_row,  # type: ignore[arg-type]
                phase="preop",
            )

        assert len(merged) == 12
        manual_count = sum(1 for h in merged if h.kind == "manual_note")
        pdf_count = sum(1 for h in merged if h.kind == "text")
        assert manual_count <= 4
        assert pdf_count >= 8

    def test_library_fingerprint_captures_in_place_updates(self, tmp_path: Path) -> None:
        """Bug #9: fingerprint changes on embedding backfill, metadata edits, and model config changes."""
        s1 = _make_settings(tmp_path, llm_model="gpt-4.1", min_cosine=0.45)
        s2 = _make_settings(tmp_path, llm_model="gpt-5", min_cosine=0.45)
        init_db(s1.db_path)
        with db_session(s1.db_path) as conn:
            conn.execute(
                """
                INSERT INTO guidelines (id, title, specialty, year, filename, page_count, chunk_count, embedding_model, report_json, created_at)
                VALUES ('g1', 'Original Title', 'Biliary', 2020, 'g1.pdf', 2, 1, 'm1', '{}', '2026-01-01T00:00:00Z')
                """
            )
            conn.execute(
                "INSERT INTO chunks (id, guideline_id, page_number, section_header, kind, content, embedding) VALUES ('c1', 'g1', 1, 'Sec', 'text', 'Cholecystectomy text content.', NULL)"
            )
            fp0 = _library_fingerprint(conn, settings=s1)

            conn.execute("UPDATE chunks SET embedding = ? WHERE id = 'c1'", (_vec_blob([1.0, 0.0]),))
            fp_emb = _library_fingerprint(conn, settings=s1)
            assert fp_emb != fp0

            conn.execute("UPDATE guidelines SET title = 'Renamed Title' WHERE id = 'g1'")
            fp_meta = _library_fingerprint(conn, settings=s1)
            assert fp_meta != fp_emb

            fp_model = _library_fingerprint(conn, settings=s2)
            assert fp_model != fp_meta

    def test_dominant_management_enrichment_preserves_best_cosine_tail_hit(self, tmp_path: Path) -> None:
        """Bug #10: injecting management BM25 chunks never evicts the highest-cosine hit."""
        settings = _make_settings(tmp_path)
        init_db(settings.db_path)
        with db_session(settings.db_path) as conn:
            conn.execute(
                """
                INSERT INTO guidelines (id, title, specialty, year, filename, page_count, chunk_count, embedding_model, report_json, created_at)
                VALUES ('g1', 'WSES 2020', 'Biliary', 2020, 'g1.pdf', 10, 11, 'm1', '{}', '2026-01-01T00:00:00Z')
                """
            )
            mgmt_id = "c-mgmt-extra"
            mgmt_text = (
                "Definitive management recommend treatment surgery early cholecystectomy "
                "empiric antibiotics analgesia fluids operative drainage criteria guideline statement."
                * 3
            )
            conn.execute(
                "INSERT INTO chunks (id, guideline_id, page_number, section_header, kind, content) VALUES (?, 'g1', 5, 'Treatment Recommendations', 'text', ?)",
                (mgmt_id, mgmt_text),
            )
            conn.execute(
                "INSERT INTO chunks_fts (chunk_id, content, section_header) VALUES (?, ?, 'Treatment Recommendations')",
                (mgmt_id, mgmt_text),
            )

            fused = [
                SearchHit(
                    chunk_id=f"h-{i}",
                    guideline_id="g1",
                    guideline_title="WSES 2020",
                    specialty="Biliary",
                    year=2020,
                    page_number=2,
                    section_header="Diagnosis",
                    kind="text",
                    content=f"Diagnostic feature chunk {i} " * 20,
                    cosine_score=0.88 if i == 9 else 0.30,
                )
                for i in range(10)
            ]

            enriched = _enrich_with_dominant_management_chunks(conn, fused, top_k=10)

        enriched_ids = {h.chunk_id for h in enriched}
        assert len(enriched) == 10
        assert "h-9" in enriched_ids
        assert mgmt_id in enriched_ids


class TestApiAndAsyncFixes:
    def test_upload_guideline_does_not_block_healthz_event_loop(self, tmp_path: Path) -> None:
        """Bug #4: upload_guideline runs in threadpool so /healthz stays responsive."""
        settings = _make_settings(tmp_path)
        entered = threading.Event()
        release = threading.Event()

        class _BlockingEmbedder:
            def embed(self, texts, model: str) -> list[list[float]]:
                entered.set()
                assert release.wait(timeout=5.0)
                return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        app = create_app(settings)
        with TestClient(app):
            app.state.embedding_client = _BlockingEmbedder()
            app.state.embedding_client_cache_key = (
                settings.effective_embedding_base_url or None,
                settings.effective_embedding_api_keys,
            )
            pdf_bytes = _make_pdf_bytes(
                "Acute cholecystitis requires early laparoscopic cholecystectomy within 72 hours of presentation."
            )

            async def _run_concurrent() -> tuple[int, int]:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                    upload_task = asyncio.create_task(
                        ac.post(
                            "/api/guidelines/upload",
                            headers={"X-App-Token": "tok-123"},
                            files={"file": ("chole.pdf", pdf_bytes, "application/pdf")},
                            data={"title": "WSES Chole", "specialty": "Biliary", "year": "2020"},
                        )
                    )
                    while not entered.is_set():
                        await asyncio.sleep(0.01)

                    health_resp = await ac.get("/healthz")
                    release.set()
                    up_resp = await upload_task
                    return health_resp.status_code, up_resp.status_code

            health_code, upload_code = asyncio.run(_run_concurrent())
            assert health_code == 200
            assert upload_code == 201

    def test_patch_guideline_keeps_pending_count_and_manual_notes_work_without_key_or_quota(
        self, tmp_path: Path
    ) -> None:
        """Bugs #11 & #12: PATCH preserves pending_embedding_count; notes succeed without key or on quota."""
        from openai import RateLimitError

        settings = _make_settings(tmp_path)
        app = create_app(settings)
        with TestClient(app) as client:
            headers = {"X-App-Token": "tok-123"}

            class _QuotaFailEmbedder:
                def embed(self, texts, model: str):
                    req = httpx.Request("POST", "https://example.com/embeddings")
                    resp = httpx.Response(429, request=req)
                    raise RateLimitError(
                        "You exceeded your current quota, please check your plan and billing details.",
                        response=resp,
                        body=None,
                    )

            app.state.embedding_client = _QuotaFailEmbedder()
            app.state.embedding_client_cache_key = (
                settings.effective_embedding_base_url or None,
                settings.effective_embedding_api_keys,
            )
            pdf_bytes = _make_pdf_bytes(
                "Acute diverticulitis Hinchey classification guides laparoscopic lavage versus resection decisions."
            )
            up = client.post(
                "/api/guidelines/upload",
                headers=headers,
                files={"file": ("div.pdf", pdf_bytes, "application/pdf")},
                data={"title": "WSES Diverticulitis", "specialty": "Colorectal", "year": "2020"},
            )
            assert up.status_code == 201
            up_body = up.json()
            gid = up_body["id"]
            assert up_body["pending_embedding_count"] >= 1

            # Bug #11: PATCH metadata must preserve pending_embedding_count
            patch_res = client.patch(
                f"/api/guidelines/{gid}",
                headers=headers,
                json={"title": "WSES Diverticulitis Updated"},
            )
            assert patch_res.status_code == 200
            assert patch_res.json()["title"] == "WSES Diverticulitis Updated"
            assert patch_res.json()["pending_embedding_count"] == up_body["pending_embedding_count"]

            # Bug #12a: Manual note creation when embedder hits quota succeeds with embedded=False & warning
            note_quota = client.post(
                f"/api/guidelines/{gid}/notes",
                headers=headers,
                json={"page": 1, "text": "Pearl: stable Hinchey Ia can be managed without antibiotics."},
            )
            assert note_quota.status_code == 201
            qbody = note_quota.json()
            assert qbody["embedded"] is False
            assert qbody["warning"]

            # Bug #12b: Manual note creation with NO API key configured returns 201 (not 503) & indexes BM25
            app.state.settings = _make_settings(
                tmp_path,
                llm_api_key="",
                embedding_api_key="",
            )
            app.state.embedding_client = None
            app.state.embedding_client_cache_key = None
            note_nokey = client.post(
                f"/api/guidelines/{gid}/notes",
                headers=headers,
                json={"page": 1, "text": "UniquePearlXyz: Hartford criteria for Hartmann reversal timing."},
            )
            assert note_nokey.status_code == 201
            nbody = note_nokey.json()
            assert nbody["embedded"] is False
            assert nbody["warning"]
            assert "bm25 search is active" in nbody["warning"].lower()

            search_res = client.get("/api/search", headers=headers, params={"q": "UniquePearlXyz"})
            assert search_res.status_code == 200
            assert len(search_res.json()["bm25_hits"]) >= 1
