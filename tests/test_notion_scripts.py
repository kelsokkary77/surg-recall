"""Tests for Notion Illness Scripts parsing, PDF compilation, quota-safe import, and backfill."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import httpx
import numpy as np
from fastapi.testclient import TestClient
from openai import RateLimitError

from backend.config import Settings
from backend.main import (
    create_app,
    get_embedding_client,
    get_optional_embedding_client,
    get_optional_llm_client,
)
from backend.models import ConsultLLMOutput
from backend.notion_scripts import parse_notion_fetch_payload


class _QuotaExhaustedEmbedder:
    def embed(self, texts: Sequence[str], model: str) -> list[list[float]]:
        req = httpx.Request("POST", "https://generativelanguage.googleapis.com/embeddings")
        resp = httpx.Response(429, request=req)
        raise RateLimitError(
            "Error code: 429 - RESOURCE_EXHAUSTED: quota exceeded per day.",
            response=resp,
            body=None,
        )


class _DeterministicEmbedder:
    KEYWORDS = ("sleeve", "leak", "tachycardia", "trauma", "xabcde", "breast")

    def embed(self, texts: Sequence[str], model: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vec = np.zeros(8, dtype=np.float32)
            for idx, kw in enumerate(self.KEYWORDS):
                if kw in lower:
                    vec[idx] += 2.0
            vec[7] = 0.25
            norm = float(np.linalg.norm(vec))
            vectors.append((vec / norm).tolist() if norm > 0 else vec.tolist())
        return vectors


class _StaticMockLLM:
    def generate_consult(self, system_prompt: str, user_prompt: str, model: str) -> ConsultLLMOutput:
        start = user_prompt.index('<chunk id="') + len('<chunk id="')
        end = user_prompt.index('"', start)
        cid = user_prompt[start:end]
        return ConsultLLMOutput.model_validate(
            {
                "ranked_differential": [
                    {
                        "condition": "Post-sleeve gastrectomy staple line leak",
                        "probability_tier": "High",
                        "discriminating_features": "Sustained tachycardia >120 and fever after LSG.",
                        "evidence_chunk_ids": [cid],
                    }
                ],
                "discriminating_workup": [
                    {
                        "test": "CT abdomen with oral contrast",
                        "target_finding": "Extravasation or collection near angle of His",
                        "priority": "STAT",
                        "evidence_chunk_ids": [cid],
                    }
                ],
                "management_algorithm": {
                    "unstable_patient": "Theatre washout, wide-bore drainage, distal feeding.",
                    "stable_patient": "Antibiotics, NPO, percutaneous or endoscopic drainage.",
                    "operative_trigger": "Haemodynamic instability or negative CT with persistent tachycardia.",
                    "evidence_chunk_ids": [cid],
                },
                "surgical_pearls_and_pitfalls": [],
                "citations": [
                    {
                        "chunk_id": cid,
                        "exact_excerpt": "CT with oral contrast is the investigation of choice",
                    }
                ],
                "insufficient_evidence": False,
            }
        )


def _sample_sleeve_payload() -> dict[str, str]:
    return {
        "title": "🩺 Post-sleeve gastrectomy staple line leak",
        "url": "https://app.notion.com/p/3dc1533d31848125a6f0f987778ccd85?pvs=204",
        "text": """<page url="https://app.notion.com/p/3dc1533d31848125a6f0f987778ccd85">
<properties>
{"Condition":"Post-sleeve gastrectomy staple line leak","Guideline source":"Rosenthal consensus","Priority":"High-frequency","Status":"Draft","System":"Bariatric","Times tested":2,"Type":"Disease script"}
</properties>
<content>
> Compressed for recall under pressure. If this runs past one screen, it has stopped being a script.

# 1. Who gets it

Post-LSG, most commonly at the <b>angle of His</b>. Risk increases with bougie \\<40 Fr and narrowing \\<15 mm at the incisura.

# 5. Workup that changes management

- CT with oral contrast is the investigation of choice and negative UGI swallow does not exclude leak.
- Tachycardia \\>120 may be the sole presenting sign (~70%).

---

## Cold-recall prompt

<i>Before opening this page:</i> day 5 post-LSG with HR 124 and soft abdomen — first move?

<b>The answer this is testing:</b> CT with oral contrast plus bloods if stable; negative CT changes nothing if unstable.

## Second prompt

Name four risk factors for proximal sleeve staple line leak.
</content>
</page>""",
    }


def _sample_trauma_html_table_payload() -> dict[str, str]:
    return {
        "title": "🚨 Trauma primary survey — xABCDE (ATLS 11th edition)",
        "url": "https://app.notion.com/p/3de1533d31848154af48e80c70e24c16?pvs=204",
        "text": """<page url="https://app.notion.com/p/3de1533d31848154af48e80c70e24c16">
<properties>
{"Condition":"Trauma primary survey — xABCDE (ATLS 11th edition)","Guideline source":"ATLS 11th edition","Priority":"High-frequency","Status":"Draft","System":"Other","Times tested":0,"Type":"Approach / scheme"}
</properties>
<content>
# ⚡ The 60-second version

x → A → B → C → D → E, priority by lethality.

<table header-row="true">
<tr><td></td><td>Kills in</td></tr>
<tr><td>x</td><td><b>Exsanguinating external haemorrhage</b></td><td>Minutes</td></tr>
</table>

<embed />

---

## Cold-recall prompt

State xABCDE sequence and why x comes before A.
</content>
</page>""",
    }


def _sample_blank_payload() -> dict[str, str]:
    return {
        "title": "New page",
        "url": "https://app.notion.com/p/3df1533d318480328849c5687426728f",
        "text": '<page url="https://app.notion.com/p/3df1533d318480328849c5687426728f">\n<properties>{}</properties>\n<content>\n</content>\n</page>',
    }


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_base_url="https://api.deepseek.com/v1",
        llm_api_key="test-key",
        llm_model="deepseek-chat",
        embedding_model="gemini-embedding-001",
        app_token="secret-token",
        min_cosine=0.0,
        top_k=8,
        data_dir=tmp_path / "data",
        frontend_dist=tmp_path / "dist",
    )


class TestNotionParserAndImport:
    def test_parser_skips_blank_preserves_inequalities_converts_html_table_and_splits_prompts(self) -> None:
        assert parse_notion_fetch_payload(_sample_blank_payload()) is None

        sleeve = parse_notion_fetch_payload(_sample_sleeve_payload())
        assert sleeve is not None
        assert sleeve.id == "notion-3dc1533d31848125a6f0f987778ccd85"
        assert sleeve.system == "Bariatric"
        assert sleeve.times_tested == 2
        assert len(sleeve.sections) == 2
        assert "<40 Fr" in sleeve.sections[0].content
        assert "<15 mm" in sleeve.sections[0].content
        assert "<b>" not in sleeve.sections[0].content
        # Quiz prompt must not leak into clinical RAG sections
        assert "HR 124 and soft abdomen" not in sleeve.markdown_content
        assert len(sleeve.prompts) == 2
        assert sleeve.prompts[0].title == "Cold-recall prompt"
        assert "Before opening this page" not in sleeve.prompts[0].prompt
        assert sleeve.prompts[0].prompt.startswith("Day 5 post-LSG")
        assert sleeve.prompts[0].answer is not None
        assert "negative CT changes nothing" in sleeve.prompts[0].answer
        assert sleeve.prompts[1].answer is None

        trauma = parse_notion_fetch_payload(_sample_trauma_html_table_payload())
        assert trauma is not None
        assert "| x | Exsanguinating external haemorrhage | Minutes |" in trauma.sections[0].content
        assert "<embed" not in trauma.sections[0].content
        assert trauma.summary_60s.startswith("x → A → B → C → D → E")

    def test_import_survives_quota_error_searches_bm25_cites_as_note_and_backfills_vectors(
        self, tmp_path: Path
    ) -> None:
        settings = _make_settings(tmp_path)
        app = create_app(settings_override=settings)
        quota_embedder = _QuotaExhaustedEmbedder()
        good_embedder = _DeterministicEmbedder()

        app.dependency_overrides[get_optional_embedding_client] = lambda: quota_embedder
        app.dependency_overrides[get_embedding_client] = lambda: good_embedder
        app.dependency_overrides[get_optional_llm_client] = lambda: _StaticMockLLM()
        headers = {"X-App-Token": "secret-token"}

        with TestClient(app) as client:
            imp = client.post(
                "/api/illness-scripts/import",
                headers=headers,
                json={
                    "scripts": [
                        _sample_blank_payload(),
                        _sample_sleeve_payload(),
                        _sample_trauma_html_table_payload(),
                    ]
                },
            )
            assert imp.status_code == 201, imp.text
            body = imp.json()
            assert body["scripts_imported"] == 2
            assert body["embedded_chunks"] == 0
            assert body["pending_embedding_chunks"] == body["chunks_created"]
            assert body["warning"] is not None
            guideline_id = body["guideline"]["id"]

            # Health & Guidelines report pending embeddings accurately
            health = client.get("/api/health", headers=headers).json()
            assert health["pending_embedding_count"] == body["chunks_created"]

            scripts_res = client.get("/api/illness-scripts", headers=headers)
            assert scripts_res.status_code == 200
            scripts = scripts_res.json()["scripts"]
            assert len(scripts) == 2
            sleeve_item = next(s for s in scripts if "sleeve" in s["condition"].lower())
            assert sleeve_item["guideline_id"] == guideline_id
            assert sleeve_item["page_number"] == 1
            assert len(sleeve_item["prompts"]) == 2

            # Rendered compiled PDF page image loads cleanly in PageInspector
            img = client.get(
                f"/api/guidelines/{guideline_id}/pages/{sleeve_item['page_number']}/image",
                headers=headers,
            )
            assert img.status_code == 200
            assert img.headers["content-type"] == "image/png"

            # BM25 Search finds manual_note chunks right away despite NULL embeddings
            srch = client.get(
                "/api/search",
                headers=headers,
                params={"q": "sleeve gastrectomy staple line leak oral contrast"},
            )
            assert srch.status_code == 200
            bm25_hits = srch.json()["bm25_hits"]
            assert len(bm25_hits) >= 1
            assert bm25_hits[0]["kind"] == "manual_note"

            # Consult uses BM25 fallback, cites chunk verbatim, and labels it (your note)
            cons = client.post(
                "/api/consult",
                headers=headers,
                json={"vignette": "post sleeve gastrectomy leak oral contrast bougie"},
            )
            assert cons.status_code == 200, cons.text
            cons_body = cons.json()
            assert cons_body["insufficient_evidence"] is False
            assert cons_body["verification"]["citations_verified"] == 1
            cit = cons_body["citations"][0]
            assert cit["is_manual_note"] is True
            assert "(your note)" in cit["section"]

            # Re-importing same payload is idempotent (reuses guideline_id & script IDs)
            imp2 = client.post(
                "/api/illness-scripts/import",
                headers=headers,
                json={"scripts": [_sample_sleeve_payload(), _sample_trauma_html_table_payload()]},
            )
            assert imp2.status_code == 201
            assert imp2.json()["guideline"]["id"] == guideline_id
            assert client.get("/api/illness-scripts", headers=headers).json()["count"] == 2

            # Backfill pending embeddings once quota recovers
            backfill = client.post("/api/guidelines/embed-pending", headers=headers)
            assert backfill.status_code == 200, backfill.text
            bf = backfill.json()
            assert bf["embedded_now"] == body["chunks_created"]
            assert bf["remaining_pending"] == 0
            assert bf["warning"] is None

            health_after = client.get("/api/health", headers=headers).json()
            assert health_after["pending_embedding_count"] == 0

            # Vector search now returns hits for the newly embedded chunks
            app.dependency_overrides[get_optional_embedding_client] = lambda: good_embedder
            srch2 = client.get(
                "/api/search",
                headers=headers,
                params={"q": "sleeve gastrectomy leak"},
            )
            assert srch2.status_code == 200
            assert len(srch2.json()["vector_hits"]) >= 1

            # Even with populated vector matrix, quota exhaustion on query falls back cleanly to BM25
            app.dependency_overrides[get_optional_embedding_client] = lambda: quota_embedder
            srch_fallback = client.get(
                "/api/search",
                headers=headers,
                params={"q": "sleeve gastrectomy leak"},
            )
            assert srch_fallback.status_code == 200
            assert len(srch_fallback.json()["bm25_hits"]) >= 1
            assert srch_fallback.json()["vector_hits"] == []

    def test_init_db_strips_existing_before_opening_lead_in(self, tmp_path: Path) -> None:
        from backend.db import db_session, init_db
        from backend.fsrs import new_card_state_json

        db_path = tmp_path / "legacy_prompts.db"
        init_db(db_path)
        now_iso = "2026-11-14T12:00:00+00:00"
        with db_session(db_path) as conn:
            conn.execute(
                """
                INSERT INTO illness_scripts (
                    id, notion_url, condition, system, script_type, priority,
                    guideline_source, status, times_tested, last_reviewed,
                    guideline_id, page_number, summary_60s, markdown_content,
                    prompts_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, NULL, 1, 'sum', 'md', ?, ?)
                """,
                (
                    "script-legacy",
                    "https://app.notion.com/p/legacy",
                    "Sleeve leak",
                    "Bariatric",
                    "Disease script",
                    "High-frequency",
                    "Consensus",
                    "Approved",
                    json.dumps(
                        [
                            {
                                "title": "Cold-recall prompt",
                                "prompt": "Before opening this page: in a post-LSG patient on day 5 — first move?",
                                "answer": "CT with oral contrast",
                            },
                            {
                                "title": "Second prompt",
                                "prompt": "Name four risk factors.",
                                "answer": None,
                            },
                        ]
                    ),
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT INTO recall_cards (
                    id, script_id, specialty, card_mode, priority_tag,
                    base_scenario, prompt_question, target_diagnosis,
                    management_threshold, rationale_and_citation, citations_json,
                    status, grounded, fsrs_state_json, due_date, updated_at
                ) VALUES (?, ?, 'Bariatric', 'cold_recall', 'High-frequency',
                          'Sleeve leak', ?, 'Sleeve leak', 'CT', 'rat', '[]',
                          'approved', 0, ?, ?, ?)
                """,
                (
                    "card-legacy",
                    "script-legacy",
                    "Before opening this page: 34-year-old woman, RYGB 4 years ago.",
                    new_card_state_json(),
                    now_iso,
                    now_iso,
                ),
            )

        # Re-running init_db migrates existing rows idempotently
        init_db(db_path)
        with db_session(db_path) as conn:
            prompts = json.loads(
                conn.execute("SELECT prompts_json FROM illness_scripts WHERE id = 'script-legacy'").fetchone()[0]
            )
            assert prompts[0]["prompt"] == "In a post-LSG patient on day 5 — first move?"
            assert prompts[1]["prompt"] == "Name four risk factors."
            card_prompt = conn.execute(
                "SELECT prompt_question FROM recall_cards WHERE id = 'card-legacy'"
            ).fetchone()[0]
            assert card_prompt == "34-year-old woman, RYGB 4 years ago."
