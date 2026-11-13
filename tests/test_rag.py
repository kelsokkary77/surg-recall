"""Tests for FTS5 query sanitization and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import sqlite3

import pytest

from backend.models import SearchHit
from backend.rag import rrf_fuse, sanitize_fts_query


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
