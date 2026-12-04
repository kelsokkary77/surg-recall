"""Tests for deterministic citation verification, consult pipeline, retrieval floor, and evaluation harness."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.consult import format_chunks_context
from backend.db import db_session, init_db
from backend.eval import run_evaluation
from backend.main import create_app, get_embedding_client, get_optional_embedding_client, get_optional_llm_client
from backend.models import ConsultLLMOutput, SearchHit
from backend.verify import verify_consult_output


class _ConsultFakeEmbeddings:
    """Deterministic keyword-based embedder so cosine similarity can be controlled in tests."""

    KEYWORDS = (
        "cholecystitis",
        "gallbladder",
        "biliary",
        "appendicitis",
        "hernia",
        "sbo",
        "diverticulitis",
        "abscess",
    )

    def embed(self, texts: Sequence[str], model: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vec = np.zeros(16, dtype=np.float32)
            for idx, kw in enumerate(self.KEYWORDS):
                if kw in lower:
                    vec[idx] += 3.0
            digest = hashlib.sha256(lower.encode("utf-8")).digest()
            for j in range(8, 16):
                vec[j] = ((digest[j] - 127.5) / 127.5) * 0.20
            norm = float(np.linalg.norm(vec))
            vectors.append((vec / norm).tolist() if norm > 0 else vec.tolist())
        return vectors


class _RecordingMockLLM:
    """Mock ConsultLLMClient recording calls and raw prompts."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, str]] = []

    def generate_consult(self, system_prompt: str, user_prompt: str, model: str) -> ConsultLLMOutput:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt, "model": model})
        return self._handler(system_prompt, user_prompt, model)


def _make_two_page_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 90), "Management of Acute Cholecystitis", fontsize=15, fontname="helv")
    p1.insert_text(
        (72, 130),
        "Early laparoscopic cholecystectomy should be performed within 7 days of symptom onset "
        "for mild and moderate acute calculous cholecystitis.",
        fontsize=11,
        fontname="helv",
    )
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 90), "Operative Drainage Criteria", fontsize=15, fontname="helv")
    p2.insert_text(
        (72, 130),
        "Percutaneous cholecystostomy is reserved for critically ill patients unfit for surgery.",
        fontsize=11,
        fontname="helv",
    )
    data = doc.tobytes()
    doc.close()
    return data


def _seed_db_for_verifier(db_path: Path) -> tuple[str, str, str]:
    """Create minimal SQLite DB with two PDF chunks (p.3 & p.7) and one manual note (p.3)."""
    init_db(db_path)
    gid = "guide-1"
    c1 = "chunk-1"
    c2 = "chunk-2"
    c_note = "chunk-note"
    chunk1_text = (
        "Early laparo-\nscopic cholecystectomy within 72 hours reduces hospital stay "
        "and “post-operative” biliary complications."
    )
    chunk2_text = (
        "CT with IV contrast is the diagnostic test of choice for suspected intra-abdominal "
        "abscess or anastomotic leak."
    )
    note_text = "Flowchart threshold: if Grade III organ dysfunction persists, place gallbladder drain."

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO guidelines (
                id, title, specialty, year, filename, page_count, chunk_count, embedding_model, report_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (gid, "Tokyo Guidelines 2018", "Biliary", 2018, "tg18.pdf", 10, 3, "embed-v1", "{}", "2026-01-01T00:00:00Z"),
        )
        conn.executemany(
            """
            INSERT INTO chunks (id, guideline_id, page_number, section_header, kind, content, embedding)
            VALUES (?, ?, ?, ?, ?, ?, NULL)
            """,
            [
                (c1, gid, 3, "Timing of Surgery", "text", chunk1_text),
                (c2, gid, 7, "Imaging", "text", chunk2_text),
                (c_note, gid, 3, "Flowchart Summary", "manual_note", note_text),
            ],
        )
    return c1, c2, c_note


class TestVerifier:
    def test_exact_whitespace_and_hyphenation_pass(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        c1, _c2, c_note = _seed_db_for_verifier(db_path)

        raw = ConsultLLMOutput.model_validate(
            {
                "ranked_differential": [
                    {
                        "condition": "Acute Calculous Cholecystitis",
                        "probability_tier": "High",
                        "discriminating_features": "RUQ pain and fever.",
                        "evidence_chunk_ids": [c1, c_note],
                    }
                ],
                "discriminating_workup": [
                    {
                        "test": "RUQ Ultrasound",
                        "target_finding": "Gallbladder wall thickening",
                        "priority": "STAT",
                        "evidence_chunk_ids": [c1],
                    }
                ],
                "management_algorithm": {
                    "unstable_patient": "Resuscitate and drain.",
                    "stable_patient": "Early laparoscopic cholecystectomy.",
                    "operative_trigger": "Failure to respond.",
                    "evidence_chunk_ids": [c1, c_note],
                },
                "surgical_pearls_and_pitfalls": [
                    {"text": "Operate within 72 hours.", "evidence_chunk_ids": [c1]}
                ],
                "citations": [
                    # Whitespace, curly quote normalization, line-break hyphen rejoining, and intra-word hyphen
                    {
                        "chunk_id": c1,
                        "exact_excerpt": (
                            'Early   laparoscopic\ncholecystectomy within 72 hours reduces hospital stay '
                            'and "postoperative" biliary complications.'
                        ),
                    },
                    # Exact match against manual note
                    {
                        "chunk_id": c_note,
                        "exact_excerpt": "if Grade III organ dysfunction persists, place gallbladder drain.",
                    },
                ],
                "insufficient_evidence": False,
                "evidence_gap_note": None,
            }
        )

        with db_session(db_path) as conn:
            res = verify_consult_output(conn, raw, retrieved_chunk_ids=[c1, c_note])

        assert res.verification.citations_returned == 2
        assert res.verification.citations_verified == 2
        assert res.verification.items_ungrounded == 0
        assert res.insufficient_evidence is False

        note_cit = next(c for c in res.citations if c.chunk_id == c_note)
        assert note_cit.is_manual_note is True
        assert "(your note)" in note_cit.section
        assert note_cit.page_number == 3
        assert note_cit.guideline_title == "Tokyo Guidelines 2018"

    def test_fabricated_excerpt_and_wrong_chunk_fail_and_force_insufficient(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        c1, c2, _c_note = _seed_db_for_verifier(db_path)

        raw = ConsultLLMOutput.model_validate(
            {
                "ranked_differential": [
                    {
                        "condition": "Gallbladder perforation",
                        "probability_tier": "Must-Rule-Out",
                        "discriminating_features": "Peritonitis.",
                        "evidence_chunk_ids": ["nonexistent-chunk-id"],
                    }
                ],
                "discriminating_workup": [],
                "management_algorithm": {
                    "unstable_patient": "OR",
                    "stable_patient": "Observe",
                    "operative_trigger": "Sepsis",
                    "evidence_chunk_ids": [c1],
                },
                "surgical_pearls_and_pitfalls": [],
                "citations": [
                    # Fabricated text not in c1
                    {
                        "chunk_id": c1,
                        "exact_excerpt": "Administer high-dose vancomycin 2g IV every 6 hours immediately.",
                    },
                    # Valid text, but taken from c2 while citing c1
                    {
                        "chunk_id": c1,
                        "exact_excerpt": "CT with IV contrast is the diagnostic test of choice for suspected intra-abdominal",
                    },
                ],
                "insufficient_evidence": False,
                "evidence_gap_note": None,
            }
        )

        with db_session(db_path) as conn:
            res = verify_consult_output(conn, raw, retrieved_chunk_ids=[c1, c2])

        assert res.verification.citations_returned == 2
        assert res.verification.citations_verified == 0
        assert res.citations == []
        # Zero surviving citations forces insufficient_evidence=True
        assert res.insufficient_evidence is True
        # Invalid or unverified evidence_chunk_ids removed -> items marked ungrounded
        assert res.ranked_differential[0].evidence_chunk_ids == []
        assert res.ranked_differential[0].ungrounded is True
        assert res.management_algorithm.evidence_chunk_ids == []
        assert res.management_algorithm.ungrounded is True
        assert res.verification.items_ungrounded == 2

    def test_model_cannot_inject_page_numbers_or_title(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        c1, c2, _c_note = _seed_db_for_verifier(db_path)

        # Model attempts to inject page_number=999 and guideline_title="Fake Guideline"
        raw = ConsultLLMOutput.model_validate(
            {
                "ranked_differential": [],
                "discriminating_workup": [],
                "management_algorithm": {
                    "unstable_patient": "Operate",
                    "stable_patient": "Supportive",
                    "operative_trigger": "Perforation",
                    "evidence_chunk_ids": [c2],
                },
                "surgical_pearls_and_pitfalls": [],
                "citations": [
                    {
                        "chunk_id": c2,
                        "page_number": 999,
                        "guideline_title": "Injected Fake Title",
                        "section": "Injected Section",
                        "exact_excerpt": "diagnostic test of choice for suspected intra-abdominal abscess",
                    }
                ],
                "insufficient_evidence": False,
            }
        )

        with db_session(db_path) as conn:
            res = verify_consult_output(conn, raw, retrieved_chunk_ids=[c1, c2])

        assert len(res.citations) == 1
        cit = res.citations[0]
        # Provenance strictly comes from SQLite DB, ignoring injected fields
        assert cit.page_number == 7
        assert cit.guideline_title == "Tokyo Guidelines 2018"
        assert cit.section == "Imaging"


class TestConsultEndpointAndFloor:
    def test_consult_pipeline_with_mocked_llm_and_history_persistence(self, tmp_path: Path) -> None:
        settings = Settings(
            llm_base_url="https://api.openai.com/v1",
            llm_api_key="llm-key",
            llm_model="mock-gpt",
            embedding_model="embed-v1",
            app_token="secret-token",
            min_cosine=0.0,
            top_k=5,
            data_dir=tmp_path / "data",
            frontend_dist=tmp_path / "dist",
        )
        fake_embedder = _ConsultFakeEmbeddings()

        def mock_handler(_sys: str, user_prompt: str, _model: str) -> ConsultLLMOutput:
            # Grab first <chunk id="..."> from prompt
            start = user_prompt.index('<chunk id="') + len('<chunk id="')
            end = user_prompt.index('"', start)
            first_cid = user_prompt[start:end]
            return ConsultLLMOutput.model_validate(
                {
                    "ranked_differential": [
                        {
                            "condition": "Acute calculous cholecystitis",
                            "probability_tier": "High",
                            "discriminating_features": "RUQ tenderness and fever",
                            "evidence_chunk_ids": [first_cid],
                        },
                        {
                            "condition": "Mesenteric ischemia",
                            "probability_tier": "Must-Rule-Out",
                            "discriminating_features": "Pain out of proportion",
                            "evidence_chunk_ids": [],
                        },
                    ],
                    "discriminating_workup": [
                        {
                            "test": "RUQ Ultrasound",
                            "target_finding": "Gallbladder wall thickening",
                            "priority": "STAT",
                            "evidence_chunk_ids": [first_cid],
                        }
                    ],
                    "management_algorithm": {
                        "unstable_patient": "Resuscitate and consider percutaneous cholecystostomy",
                        "stable_patient": "Early laparoscopic cholecystectomy",
                        "operative_trigger": "Clinical deterioration",
                        "evidence_chunk_ids": [first_cid],
                    },
                    "surgical_pearls_and_pitfalls": [
                        {
                            "text": "Early surgery within 7 days is favored.",
                            "evidence_chunk_ids": [first_cid],
                        }
                    ],
                    "citations": [
                        {
                            "chunk_id": first_cid,
                            "exact_excerpt": "Early laparoscopic cholecystectomy should be performed within 7 days of symptom onset",
                        },
                        {
                            "chunk_id": first_cid,
                            "exact_excerpt": "Nonexistent fabricated quote that should be dropped",
                        },
                    ],
                    "insufficient_evidence": False,
                    "evidence_gap_note": None,
                }
            )

        mock_llm = _RecordingMockLLM(mock_handler)
        app = create_app(settings_override=settings)
        app.dependency_overrides[get_embedding_client] = lambda: fake_embedder
        app.dependency_overrides[get_optional_embedding_client] = lambda: fake_embedder
        app.dependency_overrides[get_optional_llm_client] = lambda: mock_llm

        headers = {"X-App-Token": "secret-token"}
        with TestClient(app) as client:
            up = client.post(
                "/api/guidelines/upload",
                headers=headers,
                files={"file": ("cholecystitis.pdf", _make_two_page_pdf(), "application/pdf")},
                data={"title": "WSES ACC 2020", "specialty": "Biliary", "year": "2020"},
            )
            assert up.status_code == 201, up.text

            res = client.post(
                "/api/consult",
                headers=headers,
                json={"vignette": "Stable RUQ pain with fever and acute cholecystitis", "specialty_filter": "Biliary"},
            )
            assert res.status_code == 200, res.text
            body = res.json()

            assert len(mock_llm.calls) == 1
            assert '<chunk id="' in mock_llm.calls[0]["user_prompt"]
            assert "Guideline: WSES ACC 2020 | Page:" in mock_llm.calls[0]["user_prompt"]

            assert body["insufficient_evidence"] is False
            assert body["llm_skipped"] is False
            assert body["verification"]["citations_returned"] == 2
            assert body["verification"]["citations_verified"] == 1
            assert body["verification"]["items_ungrounded"] == 1
            assert body["ranked_differential"][0]["ungrounded"] is False
            assert body["ranked_differential"][1]["ungrounded"] is True
            assert body["citations"][0]["guideline_title"] == "WSES ACC 2020"
            assert body["citations"][0]["page_number"] == 1
            assert len(body["retrieved_chunks"]) >= 1

            # Confirm saved into consult_history
            with db_session(settings.db_path) as conn:
                hist_row = conn.execute(
                    "SELECT * FROM consult_history WHERE id = ?",
                    (body["consult_id"],),
                ).fetchone()
            assert hist_row is not None
            saved_resp = json.loads(hist_row["response_json"])
            assert saved_resp["consult_id"] == body["consult_id"]
            assert saved_resp["verification"]["citations_verified"] == 1

    def test_retrieval_floor_skips_llm_when_below_min_cosine(self, tmp_path: Path) -> None:
        # High min_cosine forces unrelated query below floor -> LLM must be skipped
        settings = Settings(
            llm_base_url="https://api.openai.com/v1",
            llm_api_key="llm-key",
            llm_model="mock-gpt",
            embedding_model="embed-v1",
            app_token="secret-token",
            min_cosine=0.90,
            top_k=5,
            data_dir=tmp_path / "data",
            frontend_dist=tmp_path / "dist",
        )
        fake_embedder = _ConsultFakeEmbeddings()
        def _forbid_llm(*_a):
            raise RuntimeError("LLM should not be called below MIN_COSINE")

        mock_llm = _RecordingMockLLM(_forbid_llm)

        app = create_app(settings_override=settings)
        app.dependency_overrides[get_embedding_client] = lambda: fake_embedder
        app.dependency_overrides[get_optional_embedding_client] = lambda: fake_embedder
        app.dependency_overrides[get_optional_llm_client] = lambda: mock_llm

        headers = {"X-App-Token": "secret-token"}
        with TestClient(app) as client:
            up = client.post(
                "/api/guidelines/upload",
                headers=headers,
                files={"file": ("cholecystitis.pdf", _make_two_page_pdf(), "application/pdf")},
                data={"title": "WSES ACC 2020", "specialty": "Biliary", "year": "2020"},
            )
            assert up.status_code == 201

            res = client.post(
                "/api/consult",
                headers=headers,
                json={"vignette": "Glioblastoma multiforme neurosurgical resection protocol"},
            )
            assert res.status_code == 200, res.text
            body = res.json()

            assert len(mock_llm.calls) == 0
            assert body["llm_skipped"] is True
            assert body["insufficient_evidence"] is True
            assert body["evidence_gap_note"] is not None
            assert "MIN_COSINE" in body["evidence_gap_note"]
            assert body["best_cosine"] is not None and body["best_cosine"] < 0.90
            # Retrieved chunks must still be returned for UI inspection
            assert len(body["retrieved_chunks"]) >= 1

    def test_consult_falls_back_to_bm25_when_embedding_hits_rate_limit(self, tmp_path: Path) -> None:
        import httpx
        from openai import RateLimitError

        settings = Settings(
            llm_base_url="https://api.deepseek.com/v1",
            llm_api_key="llm-key",
            llm_model="deepseek-flash",
            embedding_model="gemini-embedding-001",
            app_token="secret-token",
            min_cosine=0.62,
            top_k=5,
            data_dir=tmp_path / "data",
            frontend_dist=tmp_path / "dist",
        )
        fake_embedder = _ConsultFakeEmbeddings()

        class _QuotaExhaustedQueryEmbedder:
            def embed(self, texts: Sequence[str], model: str) -> list[list[float]]:
                req = httpx.Request("POST", "https://generativelanguage.googleapis.com/embeddings")
                resp = httpx.Response(429, request=req)
                raise RateLimitError(
                    "Embed content requests per day limit exceeded.",
                    response=resp,
                    body=None,
                )

        def mock_handler(_sys: str, user_prompt: str, _model: str) -> ConsultLLMOutput:
            start = user_prompt.index('<chunk id="') + len('<chunk id="')
            end = user_prompt.index('"', start)
            cid = user_prompt[start:end]
            return ConsultLLMOutput.model_validate(
                {
                    "ranked_differential": [
                        {
                            "condition": "Acute calculous cholecystitis",
                            "probability_tier": "High",
                            "discriminating_features": "Gallbladder symptoms",
                            "evidence_chunk_ids": [cid],
                        }
                    ],
                    "discriminating_workup": [],
                    "management_algorithm": {
                        "unstable_patient": "Drainage",
                        "stable_patient": "Early cholecystectomy",
                        "operative_trigger": "Sepsis",
                        "evidence_chunk_ids": [cid],
                    },
                    "surgical_pearls_and_pitfalls": [],
                    "citations": [
                        {
                            "chunk_id": cid,
                            "exact_excerpt": "Early laparoscopic cholecystectomy should be performed within 7 days of symptom onset",
                        }
                    ],
                    "insufficient_evidence": False,
                }
            )

        mock_llm = _RecordingMockLLM(mock_handler)
        app = create_app(settings_override=settings)
        app.dependency_overrides[get_embedding_client] = lambda: fake_embedder
        app.dependency_overrides[get_optional_embedding_client] = lambda: _QuotaExhaustedQueryEmbedder()
        app.dependency_overrides[get_optional_llm_client] = lambda: mock_llm

        headers = {"X-App-Token": "secret-token"}
        with TestClient(app) as client:
            up = client.post(
                "/api/guidelines/upload",
                headers=headers,
                files={"file": ("cholecystitis.pdf", _make_two_page_pdf(), "application/pdf")},
                data={"title": "WSES ACC 2020", "specialty": "Biliary", "year": "2020"},
            )
            assert up.status_code == 201

            # In-scope BM25 hit still invokes LLM cleanly with clear retrieval_warning
            ok_res = client.post(
                "/api/consult",
                headers=headers,
                json={"vignette": "Acute calculous cholecystitis early laparoscopic surgery"},
            )
            assert ok_res.status_code == 200, ok_res.text
            ok_body = ok_res.json()
            assert ok_body["llm_skipped"] is False
            assert ok_body["insufficient_evidence"] is False
            assert ok_body["best_cosine"] is None
            assert ok_body["retrieval_warning"] is not None
            assert "BM25 keyword retrieval only" in ok_body["retrieval_warning"]
            assert ok_body["active_llm_model"] == "deepseek-flash"
            assert ok_body["verification"]["citations_verified"] == 1
            assert len(mock_llm.calls) == 1

            # Out-of-scope query with 0 BM25 hits still abstains and skips LLM
            oob_res = client.post(
                "/api/consult",
                headers=headers,
                json={"vignette": "Glioblastoma multiforme craniotomy"},
            )
            assert oob_res.status_code == 200, oob_res.text
            oob_body = oob_res.json()
            assert oob_body["llm_skipped"] is True
            assert oob_body["insufficient_evidence"] is True
            assert len(mock_llm.calls) == 1

    def test_format_chunks_context_wraps_xml_and_tags_manual_note(self) -> None:
        chunks = [
            SearchHit(
                chunk_id="id-1",
                guideline_id="g-1",
                guideline_title="WSES 2020",
                specialty="Biliary",
                year=2020,
                page_number=4,
                section_header="Management",
                kind="manual_note",
                content="Check CBD diameter before LC.",
            )
        ]
        ctx = format_chunks_context(chunks)
        assert ctx.startswith('<chunk id="id-1">\n')
        assert "Guideline: WSES 2020 | Page: 4 | Section: Management (your note)" in ctx
        assert ctx.endswith("Check CBD diameter before LC.\n</chunk>")

    def test_consult_fts_query_cleans_vitals_and_expands_shorthand(self) -> None:
        from backend.rag import build_consult_fts_query

        fts = build_consult_fts_query("19 , RT lower quadrant pain , fever , dysuria, HR 110")
        assert '"19"' not in fts
        assert '"110"' not in fts
        assert '"HR"' not in fts
        for expected in ('"right"', '"tachycardia"', '"RLQ"', '"RIF"', '"urinary"', '"fever"'):
            assert expected in fts

    def test_consult_bm25_ignores_hazard_ratio_and_enriches_management(self, tmp_path: Path) -> None:
        from backend.rag import VectorIndexCache, consult_retrieve

        db_path = tmp_path / "consult_bm25.db"
        init_db(db_path)
        seed_rows = [
            (
                "hernia_hr",
                "g_hernia",
                14,
                "Mesh Recurrence",
                "text",
                "Multivariable Cox regression showed HR 1.45 and HR 2.10 for chronic pain 19 months after mesh repair.",
            ),
            (
                "hernia_stats_only",
                "g_hernia",
                15,
                "Hazard Ratios",
                "text",
                "Subgroup analysis HR 1.80 at 19 weeks follow-up for recurrence.",
            ),
            (
                "app_dx1",
                "g_app",
                2,
                "Clinical Diagnosis",
                "text",
                "Right lower quadrant pain and RLQ tenderness with fever suggest acute appendicitis.",
            ),
            (
                "app_dx2",
                "g_app",
                3,
                "Differential",
                "text",
                "In young patients with RIF pain, fever, and tachycardia, consider acute appendicitis and urinary causes.",
            ),
            (
                "app_mgmt",
                "g_app",
                8,
                "Recommendations",
                "table",
                (
                    "Recommendation 2.3: In non-operative management, administer initial intravenous antibiotics "
                    "followed by oral step-down based on clinical condition. Recommendation 3.1: Plan laparoscopic "
                    "appendectomy within 24 hours for uncomplicated acute appendicitis without delaying surgery."
                ),
            ),
        ]
        with db_session(db_path) as conn:
            conn.execute(
                """
                INSERT INTO guidelines (id, title, specialty, year, filename, page_count, chunk_count, embedding_model, report_json, created_at)
                VALUES
                    ('g_app', 'WSES 2020 Appendicitis', 'General Surgery', 2020, 'app.pdf', 10, 3, 'embed-v1', '{}', '2026-01-01T00:00:00Z'),
                    ('g_hernia', 'HerniaSurge 2023', 'General Surgery', 2023, 'hernia.pdf', 15, 1, 'embed-v1', '{}', '2026-01-01T00:00:00Z')
                """
            )
            conn.executemany(
                """
                INSERT INTO chunks (id, guideline_id, page_number, section_header, kind, content, embedding)
                VALUES (?, ?, ?, ?, ?, ?, NULL)
                """,
                seed_rows,
            )
            conn.executemany(
                "INSERT INTO chunks_fts (chunk_id, content, section_header) VALUES (?, ?, ?)",
                [(r[0], r[5], r[3]) for r in seed_rows],
            )

        settings = Settings(
            llm_base_url="https://api.deepseek.com/v1",
            llm_api_key="llm-key",
            llm_model="deepseek-flash",
            embedding_model="embed-v1",
            app_token="secret-token",
            min_cosine=0.0,
            top_k=8,
            data_dir=tmp_path / "data",
            frontend_dist=tmp_path / "dist",
        )
        cache = VectorIndexCache()
        with db_session(db_path) as conn:
            res = consult_retrieve(
                conn=conn,
                index_cache=cache,
                query="19 , RT lower quadrant pain , fever , dysuria, HR 110",
                settings=settings,
                embedding_client=None,
            )

        ids = [h.chunk_id for h in res.retrieved_chunks]
        assert "hernia_stats_only" not in ids
        assert set(ids[:2]) == {"app_dx1", "app_dx2"}
        assert "app_mgmt" in ids


class TestEvaluationHarness:
    def test_eval_skips_examples_computes_metrics_and_suggests_min_cosine(self, tmp_path: Path) -> None:
        settings = Settings(
            llm_base_url="https://api.openai.com/v1",
            llm_api_key="llm-key",
            llm_model="mock-gpt",
            embedding_model="embed-v1",
            app_token="secret-token",
            min_cosine=0.50,
            top_k=3,
            data_dir=tmp_path / "data",
            frontend_dist=tmp_path / "dist",
        )
        fake_embedder = _ConsultFakeEmbeddings()

        app = create_app(settings_override=settings)
        app.dependency_overrides[get_embedding_client] = lambda: fake_embedder
        app.dependency_overrides[get_optional_embedding_client] = lambda: fake_embedder

        headers = {"X-App-Token": "secret-token"}
        with TestClient(app) as client:
            up = client.post(
                "/api/guidelines/upload",
                headers=headers,
                files={"file": ("cholecystitis.pdf", _make_two_page_pdf(), "application/pdf")},
                data={"title": "WSES ACC 2020", "specialty": "Biliary", "year": "2020"},
            )
            assert up.status_code == 201

        def eval_mock_handler(_sys: str, user_prompt: str, _model: str) -> ConsultLLMOutput:
            start = user_prompt.index('<chunk id="') + len('<chunk id="')
            end = user_prompt.index('"', start)
            cid = user_prompt[start:end]
            return ConsultLLMOutput.model_validate(
                {
                    "ranked_differential": [
                        {
                            "condition": "Acute Calculous Cholecystitis",
                            "probability_tier": "High",
                            "discriminating_features": "RUQ pain and Murphy sign",
                            "evidence_chunk_ids": [cid],
                        }
                    ],
                    "discriminating_workup": [],
                    "management_algorithm": {
                        "unstable_patient": "Drainage",
                        "stable_patient": "Early LC",
                        "operative_trigger": "Sepsis",
                        "evidence_chunk_ids": [cid],
                    },
                    "surgical_pearls_and_pitfalls": [],
                    "citations": [
                        {
                            "chunk_id": cid,
                            "exact_excerpt": "Early laparoscopic cholecystectomy should be performed within 7 days",
                        }
                    ],
                    "insufficient_evidence": False,
                }
            )

        cases_path = tmp_path / "cases.jsonl"
        rows = [
            {
                "_example": True,
                "id": "skip-me",
                "vignette": "Skipped example",
                "should_abstain": False,
                "expected_dx_any_of": ["anything"],
                "expected_page": 99,
                "guideline_title": None,
                "notes": "must be skipped",
            },
            {
                "id": "case-acc",
                "vignette": "Acute cholecystitis gallbladder wall thickening",
                "should_abstain": False,
                "expected_dx_any_of": ["acute calculous cholecystitis"],
                "expected_page": 1,
                "guideline_title": "WSES ACC 2020",
                "notes": "positive biliary case",
            },
            {
                "id": "case-oob",
                "vignette": "Completely unrelated neurosurgical brain tumor craniotomy",
                "should_abstain": True,
                "expected_dx_any_of": [],
                "expected_page": None,
                "guideline_title": None,
                "notes": "should abstain",
            },
        ]
        cases_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

        out_dir = tmp_path / "eval_out"
        with db_session(settings.db_path) as conn:
            summary, suggestion, md_path, json_path = run_evaluation(
                conn=conn,
                settings=settings,
                cases_path=cases_path,
                output_dir=out_dir,
                embedding_client=fake_embedder,
                llm_client=_RecordingMockLLM(eval_mock_handler),
                now=datetime(2026, 11, 13, 19, 0),
            )

        assert summary.skipped_examples == 1
        assert summary.active_cases == 2
        assert summary.retrieval_hit_at_k == 1.0
        assert summary.top1_dx_hit_rate == 1.0
        assert summary.top3_dx_hit_rate == 1.0
        assert summary.citation_verification_rate == 1.0
        assert summary.share_items_ungrounded == 0.0
        assert summary.abstention_precision == 1.0
        assert summary.abstention_recall == 1.0
        assert suggestion.suggested_threshold is not None
        assert suggestion.separation_accuracy == 1.0
        assert md_path.name == "report-20261113-1900.md"
        assert json_path.name == "report-20261113-1900.json"
        assert md_path.exists()
        assert json_path.exists()
        report_data = json.loads(json_path.read_text(encoding="utf-8"))
        assert len(report_data["cases"]) == 2
