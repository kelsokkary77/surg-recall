"""End-to-end API tests: auth enforcement, guideline lifecycle, inspector, manual notes, and search."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import pymupdf
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app, get_embedding_client, get_optional_embedding_client


class DeterministicFakeEmbeddings:
    """Fast deterministic 16-d unit-vector embedder keyed by medical keywords for offline tests."""

    KEYWORDS = (
        "cholecystitis",
        "gallbladder",
        "biliary",
        "appendicitis",
        "hernia",
        "flowchart",
        "cbd",
        "drainage",
    )

    def embed(self, texts: Sequence[str], model: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vec = np.zeros(16, dtype=np.float32)
            for idx, kw in enumerate(self.KEYWORDS):
                if kw in lower:
                    vec[idx] += 2.0
            # Stable fallback component from text hash so every vector is non-zero
            digest = hashlib.sha256(lower.encode("utf-8")).digest()
            for j in range(8, 16):
                vec[j] = (digest[j] / 255.0) * 0.25
            norm = float(np.linalg.norm(vec))
            vectors.append((vec / norm).tolist() if norm > 0 else vec.tolist())
        return vectors


def _make_sample_pdf(text: str = "Acute cholecystitis requires early laparoscopic cholecystectomy.") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "Biliary Surgery", fontsize=16, fontname="helv")
    page.insert_text((72, 140), text, fontsize=11, fontname="helv")
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def test_env(tmp_path: Path):
    settings = Settings(
        llm_base_url="https://api.openai.com/v1",
        llm_api_key="test-key",
        llm_model="gpt-4o-mini",
        embedding_model="embed-model-v1",
        app_token="super-secret-token",
        host="127.0.0.1",
        port=8000,
        min_cosine=0.0,
        top_k=5,
        data_dir=tmp_path / "data",
        frontend_dist=tmp_path / "dist",
    )
    app = create_app(settings_override=settings)
    fake_embedder = DeterministicFakeEmbeddings()
    app.dependency_overrides[get_embedding_client] = lambda: fake_embedder
    app.dependency_overrides[get_optional_embedding_client] = lambda: fake_embedder

    with TestClient(app) as client:
        yield client, settings, app


class TestApiAuthAndLifecycle:
    def test_requires_x_app_token_on_every_api_route(self, test_env) -> None:
        client, _settings, _app = test_env

        assert client.get("/api/health").status_code == 401
        assert client.get("/api/health", headers={"X-App-Token": "wrong"}).status_code == 401
        assert client.get("/api/guidelines").status_code == 401
        assert client.get("/api/search?q=biliary").status_code == 401

        ok = client.get("/api/health", headers={"X-App-Token": "super-secret-token"})
        assert ok.status_code == 200
        body = ok.json()
        assert body["status"] == "ok"
        assert body["fts5"] is True

    def test_upload_inspect_image_note_search_and_delete(self, test_env) -> None:
        client, _settings, _app = test_env
        headers = {"X-App-Token": "super-secret-token"}

        pdf_bytes = _make_sample_pdf(
            "Acute cholecystitis management involves early laparoscopic cholecystectomy and biliary assessment."
        )
        upload_res = client.post(
            "/api/guidelines/upload",
            headers=headers,
            files={"file": ("tokyo.pdf", pdf_bytes, "application/pdf")},
            data={"title": "Tokyo 2018", "specialty": "Biliary", "year": "2018"},
        )
        assert upload_res.status_code == 201, upload_res.text
        guideline = upload_res.json()
        gid = guideline["id"]
        assert guideline["title"] == "Tokyo 2018"
        assert guideline["page_count"] == 1
        assert guideline["chunk_count"] >= 1
        assert guideline["re_index_needed"] is False

        # List guidelines
        list_res = client.get("/api/guidelines", headers=headers)
        assert list_res.status_code == 200
        assert len(list_res.json()["guidelines"]) == 1

        # Page inspector JSON
        inspect_res = client.get(f"/api/guidelines/{gid}/pages/1", headers=headers)
        assert inspect_res.status_code == 200
        inspect_data = inspect_res.json()
        assert "cholecystitis" in inspect_data["text"].lower()
        assert len(inspect_data["chunks"]) >= 1

        # Page inspector PNG image (110 dpi)
        img_res = client.get(f"/api/guidelines/{gid}/pages/1/image", headers=headers)
        assert img_res.status_code == 200
        assert img_res.headers["content-type"] == "image/png"
        assert img_res.content.startswith(b"\x89PNG")

        # Add manual note chunk
        note_res = client.post(
            f"/api/guidelines/{gid}/notes",
            headers=headers,
            json={"page": 1, "text": "Flowchart branch: if CBD stone suspected, proceed to ERCP."},
        )
        assert note_res.status_code == 201
        assert note_res.json()["chunk"]["kind"] == "manual_note"

        # Hybrid search hits both original chunk and manual note
        search_res = client.get(
            "/api/search",
            headers=headers,
            params={"q": "CBD flowchart cholecystitis", "specialty": "Biliary"},
        )
        assert search_res.status_code == 200
        sdata = search_res.json()
        assert len(sdata["bm25_hits"]) >= 1
        assert len(sdata["vector_hits"]) >= 1
        assert len(sdata["fused_hits"]) >= 1
        assert sdata["fused_hits"][0]["rrf_score"] > 0

        # Delete guideline
        del_res = client.delete(f"/api/guidelines/{gid}", headers=headers)
        assert del_res.status_code == 200
        assert client.get("/api/guidelines", headers=headers).json()["guidelines"] == []

    def test_embedding_model_mismatch_flags_reindex_and_excludes_from_vector_search(self, test_env) -> None:
        client, settings, app = test_env
        headers = {"X-App-Token": "super-secret-token"}

        pdf_bytes = _make_sample_pdf("Appendicitis diagnosis requires clinical scoring and ultrasound.")
        upload_res = client.post(
            "/api/guidelines/upload",
            headers=headers,
            files={"file": ("appendicitis.pdf", pdf_bytes, "application/pdf")},
            data={"title": "WSES Appendicitis", "specialty": "Emergency", "year": "2020"},
        )
        assert upload_res.status_code == 201

        # Simulate changing EMBEDDING_MODEL in config
        app.state.settings = Settings(
            **{**settings.__dict__, "embedding_model": "embed-model-v2"}
        )
        app.state.vector_cache.invalidate()

        list_res = client.get("/api/guidelines", headers=headers)
        assert list_res.status_code == 200
        g = list_res.json()["guidelines"][0]
        assert g["re_index_needed"] is True

        search_res = client.get("/api/search", headers=headers, params={"q": "appendicitis"})
        assert search_res.status_code == 200
        sdata = search_res.json()
        # Excluded from vector search, still listed in re_index_needed_guidelines
        assert sdata["vector_hits"] == []
        assert len(sdata["bm25_hits"]) >= 1
        assert len(sdata["re_index_needed_guidelines"]) == 1
        assert sdata["re_index_needed_guidelines"][0]["stored_embedding_model"] == "embed-model-v1"

    def test_spa_fallback_and_api_404_separation(self, test_env) -> None:
        client, settings, _app = test_env
        settings.frontend_dist.mkdir(parents=True, exist_ok=True)
        (settings.frontend_dist / "index.html").write_text("<html><body>SurgRecall SPA</body></html>")

        root_res = client.get("/")
        assert root_res.status_code == 200
        assert "SurgRecall SPA" in root_res.text

        spa_res = client.get("/library/inspect")
        assert spa_res.status_code == 200
        assert "SurgRecall SPA" in spa_res.text

        api_missing = client.get("/api/nonexistent", headers={"X-App-Token": "super-secret-token"})
        assert api_missing.status_code == 404

    def test_embedding_settings_fallback_and_override(self) -> None:
        base = Settings(
            llm_base_url="https://api.deepseek.com/v1",
            llm_api_key="ds-key",
            llm_model="deepseek-flash",
            embedding_model="gemini-embedding-001",
        )
        assert base.effective_embedding_base_url == "https://api.deepseek.com/v1"
        assert base.effective_embedding_api_key == "ds-key"

        split = Settings(
            llm_base_url="https://api.deepseek.com/v1",
            llm_api_key="ds-key",
            llm_model="deepseek-flash",
            embedding_model="gemini-embedding-001",
            embedding_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            embedding_api_key="gem-key",
        )
        assert split.effective_embedding_base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
        assert split.effective_embedding_api_key == "gem-key"

    def test_blocks_duplicate_pdf_upload_with_409(self, test_env) -> None:
        client, _settings, _app = test_env
        headers = {"X-App-Token": "super-secret-token"}

        pdf_bytes = _make_sample_pdf("Groin hernia repair guidelines recommend mesh repair for symptomatic patients.")
        first = client.post(
            "/api/guidelines/upload",
            headers=headers,
            files={"file": ("hernia_v1.pdf", pdf_bytes, "application/pdf")},
            data={"title": "HerniaSurge 2023", "specialty": "Hernia", "year": "2023"},
        )
        assert first.status_code == 201, first.text

        duplicate = client.post(
            "/api/guidelines/upload",
            headers=headers,
            files={"file": ("renamed_copy.pdf", pdf_bytes, "application/pdf")},
            data={"title": "Another Title", "specialty": "General", "year": "2026"},
        )
        assert duplicate.status_code == 409, duplicate.text
        assert "already uploaded" in duplicate.json()["detail"].lower()
        assert "HerniaSurge 2023" in duplicate.json()["detail"]

    def test_updates_guideline_metadata_via_patch(self, test_env) -> None:
        client, _settings, _app = test_env
        headers = {"X-App-Token": "super-secret-token"}

        pdf_bytes = _make_sample_pdf("Acute cholecystitis management involves early laparoscopic cholecystectomy.")
        upload_res = client.post(
            "/api/guidelines/upload",
            headers=headers,
            files={"file": ("tg18.pdf", pdf_bytes, "application/pdf")},
            data={"title": "Wrong Title", "specialty": "General", "year": "2026"},
        )
        assert upload_res.status_code == 201, upload_res.text
        gid = upload_res.json()["id"]

        patch_res = client.patch(
            f"/api/guidelines/{gid}",
            headers=headers,
            json={"title": "Tokyo Guidelines 2018", "specialty": "Biliary", "year": 2018},
        )
        assert patch_res.status_code == 200, patch_res.text
        updated = patch_res.json()
        assert updated["title"] == "Tokyo Guidelines 2018"
        assert updated["specialty"] == "Biliary"
        assert updated["year"] == 2018

        list_res = client.get("/api/guidelines", headers=headers)
        assert list_res.status_code == 200
        items = list_res.json()["guidelines"]
        assert len(items) == 1
        assert items[0]["title"] == "Tokyo Guidelines 2018"
        assert items[0]["specialty"] == "Biliary"
        assert items[0]["year"] == 2018

        search_res = client.get(
            "/api/search",
            headers=headers,
            params={"q": "cholecystitis", "specialty": "Biliary"},
        )
        assert search_res.status_code == 200
        fused = search_res.json()["fused_hits"]
        assert len(fused) >= 1
        assert fused[0]["guideline_title"] == "Tokyo Guidelines 2018"
        assert fused[0]["specialty"] == "Biliary"
        assert fused[0]["year"] == 2018

        empty_title = client.patch(
            f"/api/guidelines/{gid}",
            headers=headers,
            json={"title": "   "},
        )
        assert empty_title.status_code == 400

        missing = client.patch(
            "/api/guidelines/nonexistent-id",
            headers=headers,
            json={"year": 2020},
        )
        assert missing.status_code == 404

    def test_upload_survives_embedding_quota_and_backfills_pending_vectors(self, test_env) -> None:
        client, _settings, app = test_env
        headers = {"X-App-Token": "super-secret-token"}

        class QuotaExceededEmbedder:
            def embed(self, texts: Sequence[str], model: str) -> list[list[float]]:
                raise RuntimeError("Error code: 429 - RESOURCE_EXHAUSTED quota exceeded")

        app.dependency_overrides[get_embedding_client] = lambda: QuotaExceededEmbedder()
        app.dependency_overrides[get_optional_embedding_client] = lambda: QuotaExceededEmbedder()

        pdf_bytes = _make_sample_pdf(
            "Emergency laparotomy enhanced recovery protocol covers preoperative sepsis resuscitation and early feeding."
        )
        upload_res = client.post(
            "/api/guidelines/upload",
            headers=headers,
            files={"file": ("eras_laparotomy.pdf", pdf_bytes, "application/pdf")},
            data={"title": "ERAS Emergency Laparotomy", "specialty": "General Surgery", "year": "2021"},
        )
        assert upload_res.status_code == 201, upload_res.text
        created = upload_res.json()
        assert created["chunk_count"] >= 1
        assert created["pending_embedding_count"] == created["chunk_count"]

        search_res = client.get("/api/search", headers=headers, params={"q": "emergency laparotomy sepsis"})
        assert search_res.status_code == 200
        sdata = search_res.json()
        assert len(sdata["bm25_hits"]) >= 1
        assert sdata["vector_hits"] == []

        # Once quota resets, backfill pending vectors cleanly
        good_embedder = DeterministicFakeEmbeddings()
        app.dependency_overrides[get_embedding_client] = lambda: good_embedder
        app.dependency_overrides[get_optional_embedding_client] = lambda: good_embedder

        backfill = client.post("/api/guidelines/embed-pending", headers=headers)
        assert backfill.status_code == 200, backfill.text
        assert backfill.json()["embedded_now"] == created["chunk_count"]
        assert backfill.json()["remaining_pending"] == 0
