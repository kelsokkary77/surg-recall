"""Tests for FTS5 query sanitization and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from backend.config import Settings
from backend.db import db_session, init_db
from backend.models import SearchHit
from backend.rag import VectorIndexCache, hybrid_search, rrf_fuse, sanitize_fts_query, vector_search


class TestSanitizeFtsQuery:
    def test_empty_and_punctuation_only(self) -> None:
        assert sanitize_fts_query("") == ""
        assert sanitize_fts_query("   ") == ""
        assert sanitize_fts_query("!@#$%^&*()_+-=[]{}|;':\",./<>?") == ""

    def test_hostile_fts_operators_and_syntax(self) -> None:
        hostile = '"acute cholecystitis" AND (gallbladder* OR biliary:stone) NEAR/3 NOT "spam'
        sanitized = sanitize_fts_query(hostile)
        assert sanitized == '"acute" OR "cholecystitis" OR "gallbladder" OR "biliary" OR "stone" OR "3" OR "spam"'

        # Verify the sanitized query never raises an OperationalError in real SQLite FTS5
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE docs USING fts5(chunk_id UNINDEXED, content, section_header)")
        conn.execute("INSERT INTO docs VALUES ('1', 'acute cholecystitis biliary stone', 'Biliary')")
        rows = conn.execute("SELECT chunk_id FROM docs WHERE docs MATCH ?", (sanitized,)).fetchall()
        assert len(rows) == 1
        conn.close()

    def test_drops_stopwords_and_short_lowercase_keeps_uppercase_acronyms(self) -> None:
        q = "What is the WBC and CT or US findings in CBD dilatation of 12 mm?"
        sanitized = sanitize_fts_query(q)
        # "What", "is", "the", "and", "or", "in", "of" dropped; "mm" (2-char lowercase) dropped
        # "WBC", "CT", "US", "CBD", "findings", "dilatation", "12" kept
        assert sanitized == '"WBC" OR "CT" OR "US" OR "findings" OR "CBD" OR "dilatation" OR "12"'

    def test_all_stopwords_returns_empty(self) -> None:
        assert sanitize_fts_query("and or not near the in of to") == ""

    def test_hostile_colon_prefix_and_asterisks(self) -> None:
        q = "section_header:secret* OR content:((x) AND y*)"
        sanitized = sanitize_fts_query(q)
        # "x" and "y" are 1-char lowercase -> dropped
        assert sanitized == '"section" OR "header" OR "secret" OR "content"'


class TestRRFFusion:
    @staticmethod
    def _hit(chunk_id: str, bm25: float | None = None, cos: float | None = None) -> SearchHit:
        return SearchHit(
            chunk_id=chunk_id,
            guideline_id="g1",
            guideline_title="Test Guideline",
            specialty="General",
            year=2024,
            page_number=1,
            section_header="Management",
            kind="text",
            content=f"Content for {chunk_id}",
            bm25_score=bm25,
            cosine_score=cos,
        )

    def test_rrf_math_k60_and_overlap(self) -> None:
        bm25 = [
            self._hit("c1", bm25=5.0),
            self._hit("c2", bm25=4.0),
            self._hit("c3", bm25=3.0),
        ]
        vec = [
            self._hit("c2", cos=0.92),
            self._hit("c4", cos=0.88),
            self._hit("c1", cos=0.80),
        ]

        fused = rrf_fuse(bm25, vec, k=60)
        by_id = {h.chunk_id: h for h in fused}

        # c2: bm25 rank 2 (1/62) + vec rank 1 (1/61)
        expected_c2 = round(1.0 / 62 + 1.0 / 61, 8)
        # c1: bm25 rank 1 (1/61) + vec rank 3 (1/63)
        expected_c1 = round(1.0 / 61 + 1.0 / 63, 8)
        # c4: vec rank 2 (1/62)
        expected_c4 = round(1.0 / 62, 8)
        # c3: bm25 rank 3 (1/63)
        expected_c3 = round(1.0 / 63, 8)

        assert [h.chunk_id for h in fused] == ["c2", "c1", "c4", "c3"]
        assert by_id["c2"].rrf_score == pytest.approx(expected_c2)
        assert by_id["c1"].rrf_score == pytest.approx(expected_c1)
        assert by_id["c4"].rrf_score == pytest.approx(expected_c4)
        assert by_id["c3"].rrf_score == pytest.approx(expected_c3)
        assert by_id["c2"].bm25_score == 4.0
        assert by_id["c2"].cosine_score == 0.92
        assert by_id["c2"].bm25_rank == 2
        assert by_id["c2"].vector_rank == 1


class TestVectorMinCosineThreshold:
    def test_filters_out_unrelated_low_cosine_chunks(self, tmp_path) -> None:
        db_path = tmp_path / "rag_threshold.db"
        init_db(db_path)
        weak_vec = np.array([0.52, np.sqrt(1.0 - 0.52**2), 0.0], dtype=np.float32).tobytes()
        strong_vec = np.array([0.78, np.sqrt(1.0 - 0.78**2), 0.0], dtype=np.float32).tobytes()
        with db_session(db_path) as conn:
            conn.execute(
                """
                INSERT INTO guidelines (id, title, specialty, year, filename, page_count, chunk_count, embedding_model, report_json, created_at)
                VALUES ('g1', 'Diverticulitis Guideline', 'General Surgery', 2020, 'div.pdf', 1, 2, 'gemini-embedding-001', '{}', '2026-01-01T00:00:00Z')
                """
            )
            conn.execute(
                "INSERT INTO chunks (id, guideline_id, page_number, section_header, kind, content, embedding) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("c_weak", "g1", 1, "Intro", "text", "Unrelated baseline similarity chunk.", weak_vec),
            )
            conn.execute(
                "INSERT INTO chunks (id, guideline_id, page_number, section_header, kind, content, embedding) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("c_strong", "g1", 2, "Hartmann", "text", "Hartmann procedure vs primary anastomosis.", strong_vec),
            )

        cache = VectorIndexCache()
        q_vec = [1.0, 0.0, 0.0]

        with db_session(db_path) as conn:
            # At min_cosine=0.62, weak off-topic chunk (~0.52) is filtered out
            filtered = vector_search(conn, cache, q_vec, "gemini-embedding-001", min_cosine=0.62)
            assert [h.chunk_id for h in filtered] == ["c_strong"]

            # When no chunk passes min_cosine=0.85, returns empty list cleanly
            empty = vector_search(conn, cache, q_vec, "gemini-embedding-001", min_cosine=0.85)
            assert empty == []


class TestHybridSearchMultiTermAndTieBreak:
    def test_rrf_tie_breaker_prefers_higher_cosine_over_chunk_id(self) -> None:
        bm25 = [
            SearchHit(
                chunk_id="000-breast",
                guideline_id="g_breast",
                guideline_title="Palpable Breast Masses",
                specialty="Breast",
                year=2022,
                page_number=1,
                section_header="Palpable Breast Masses",
                kind="text",
                content="Palpable breast mass diagnostic imaging.",
                bm25_score=5.4,
            )
        ]
        vec = [
            SearchHit(
                chunk_id="zzz-appendicitis",
                guideline_id="g_app",
                guideline_title="WSES 2020 Acute Appendicitis",
                specialty="General Surgery",
                year=2020,
                page_number=31,
                section_header="Recommendation",
                kind="text",
                content="Non-operative management of appendiceal mass.",
                cosine_score=0.71,
            )
        ]

        fused = rrf_fuse(bm25, vec, k=60)
        assert fused[0].chunk_id == "zzz-appendicitis"

    def test_hybrid_search_appendicular_mass_beats_generic_breast_mass_repetition(self, tmp_path) -> None:
        db_path = tmp_path / "rag_hybrid.db"
        init_db(db_path)

        app_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes()
        breast_vec = np.array([0.2, 0.98, 0.0], dtype=np.float32).tobytes()

        with db_session(db_path) as conn:
            conn.execute(
                """
                INSERT INTO guidelines (id, title, specialty, year, filename, page_count, chunk_count, embedding_model, report_json, created_at)
                VALUES
                    ('g_breast', 'ACR Appropriateness Criteria: Palpable Breast Masses', 'Breast', 2022, 'breast.pdf', 10, 25, 'gemini-embedding-001', '{}', '2026-01-01T00:00:00Z'),
                    ('g_app', 'WSES 2020 Acute Appendicitis Jerusalem', 'General Surgery', 2020, 'app.pdf', 35, 2, 'gemini-embedding-001', '{}', '2026-01-01T00:00:00Z')
                """
            )
            # 25 breast chunks heavily repeating "mass" / "masses"
            for i in range(25):
                cid = f"000-breast-{i:02d}"
                text = "Palpable breast mass. Evaluate palpable mass with US for benign mass or suspicious breast masses."
                conn.execute(
                    "INSERT INTO chunks (id, guideline_id, page_number, section_header, kind, content, embedding) VALUES (?, 'g_breast', ?, 'Palpable Breast Masses', 'text', ?, ?)",
                    (cid, i + 1, text, breast_vec),
                )
                conn.execute(
                    "INSERT INTO chunks_fts (chunk_id, content, section_header) VALUES (?, ?, 'Palpable Breast Masses')",
                    (cid, text),
                )

            # Appendicitis chunks using "appendiceal mass" and "appendicular"
            app_mass_text = "Initial non-operative management of appendiceal mass followed by interval appendectomy if recurrent."
            conn.execute(
                "INSERT INTO chunks (id, guideline_id, page_number, section_header, kind, content, embedding) VALUES ('zzz-app-mass', 'g_app', 31, 'Recommendation', 'text', ?, ?)",
                (app_mass_text, app_vec),
            )
            conn.execute(
                "INSERT INTO chunks_fts (chunk_id, content, section_header) VALUES ('zzz-app-mass', ?, 'Recommendation')",
                (app_mass_text,),
            )

            app_only_text = "Appendicular stump closure and complicated appendicitis outcomes."
            conn.execute(
                "INSERT INTO chunks (id, guideline_id, page_number, section_header, kind, content, embedding) VALUES ('zzz-app-only', 'g_app', 26, 'Recommendation', 'text', ?, ?)",
                (app_only_text, app_vec),
            )
            conn.execute(
                "INSERT INTO chunks_fts (chunk_id, content, section_header) VALUES ('zzz-app-only', ?, 'Recommendation')",
                (app_only_text,),
            )

        class _QueryEmbedder:
            def embed(self, texts, model: str):
                return [[1.0, 0.0, 0.0] for _ in texts]

        settings = Settings(
            llm_base_url="https://example.invalid/v1",
            llm_api_key="dummy",
            llm_model="gpt-4.1",
            embedding_model="gemini-embedding-001",
            embedding_api_key="dummy",
            min_cosine=0.62,
            top_k=5,
            data_dir=tmp_path,
            frontend_dist=tmp_path / "dist",
        )
        cache = VectorIndexCache()
        with db_session(db_path) as conn:
            res = hybrid_search(
                conn=conn,
                index_cache=cache,
                query="appendicular mass",
                settings=settings,
                embedding_client=_QueryEmbedder(),  # type: ignore[arg-type]
            )

        assert res.bm25_hits[0].chunk_id == "zzz-app-mass"
        assert res.fused_hits[0].chunk_id == "zzz-app-mass"
        assert all(h.guideline_id == "g_app" for h in res.fused_hits[:2])
        assert "appendicular" in res.highlight_terms
        assert "appendiceal" in res.highlight_terms
        assert "mass" in res.highlight_terms
        assert "masses" in res.highlight_terms
