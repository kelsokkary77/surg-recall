"""Tests for Phase 4 Surgical Cases directory and strictly verified Pre-Op / Post-Op checklists."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import re
from typing import Any, Iterator, Sequence

import numpy as np
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app, get_optional_embedding_client, get_optional_llm_client
from backend.models import CaseChecklistLLMOutput


class _CasesFakeEmbedder:
    """Fast deterministic keyword embedder for offline Phase 4 tests."""

    KEYWORDS = (
        "cholecystitis",
        "cholecystectomy",
        "rygb",
        "hernia",
        "laparoscopy",
        "biliary",
        "lactate",
    )

    def embed(self, texts: Sequence[str], model: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vec = np.zeros(8, dtype=np.float32)
            for idx, kw in enumerate(self.KEYWORDS):
                if kw in lower:
                    vec[idx] += 2.5
            vec[7] = 0.25
            norm = float(np.linalg.norm(vec))
            vectors.append((vec / norm).tolist() if norm > 0 else vec.tolist())
        return vectors


class _CasesMockLLM:
    """Controllable mock implementing generate_structured_json for case checklists."""

    def __init__(self, handler=None) -> None:
        self._handler = handler
        self.calls: list[dict[str, str]] = []

    def generate_structured_json(
        self,
        response_model: type[Any],
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float = 0.1,
    ) -> Any:
        self.calls.append(
            {
                "schema": response_model.__name__,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "model": model,
            }
        )
        assert response_model is CaseChecklistLLMOutput
        if self._handler is not None:
            return self._handler(system_prompt, user_prompt, model)
        raise AssertionError("No handler provided for _CasesMockLLM")


def _first_chunk_and_excerpt(prompt: str) -> tuple[str, str]:
    """Extract first <chunk id='...'> body and a verbatim 12-word substring."""
    m = re.search(r'<chunk id="([^"]+)">\n[^\n]+\n(.*?)\n</chunk>', prompt, re.DOTALL)
    assert m is not None, f"Expected chunk block in prompt, got:\n{prompt[:400]}"
    cid = m.group(1)
    body = re.sub(r"\s+", " ", m.group(2)).strip()
    words = body.split(" ")
    excerpt = " ".join(words[: min(14, len(words))])
    assert len(excerpt.split()) >= 8, f"Chunk too short for 8+ word citation: {body}"
    return cid, excerpt


def _make_settings(tmp_path: Path, min_cosine: float = 0.0) -> Settings:
    return Settings(
        llm_base_url="https://api.deepseek.com/v1",
        llm_api_key="test-key",
        llm_model="deepseek-chat",
        embedding_model="gemini-embedding-001",
        app_token="secret-token",
        min_cosine=min_cosine,
        top_k=8,
        data_dir=tmp_path / "data",
        frontend_dist=tmp_path / "dist",
    )


def _headers() -> dict[str, str]:
    return {"X-App-Token": "secret-token"}


def _sample_scripts() -> list[dict[str, str]]:
    return [
        {
            "title": "Acute cholecystitis",
            "url": "https://app.notion.com/p/chole11122233344455566677788899900",
            "text": """<page url="https://app.notion.com/p/chole11122233344455566677788899900">
<properties>
{"Condition":"Acute cholecystitis","System":"HPB","Priority":"High-frequency","Times tested":0,"Type":"Disease script","Guideline source":"TG18 / WSES 2020","date:Last reviewed:start":"2026-10-01"}
</properties>
<content>
## 60-second summary

Early laparoscopic cholecystectomy within seventy two hours of symptom onset is preferred for mild and moderate acute calculous cholecystitis using critical view of safety before clipping structures and subtotal cholecystectomy as bailout if hepatocystic triangle is hostile.
</content>
</page>""",
        },
        {
            "title": "Internal hernia after RYGB",
            "url": "https://app.notion.com/p/rygb11122233344455566677788899911",
            "text": """<page url="https://app.notion.com/p/rygb11122233344455566677788899911">
<properties>
{"Condition":"Internal hernia after RYGB","System":"Bariatric","Priority":"Personal miss","Times tested":0,"Type":"Disease script","Guideline source":"ASMBS 2023","date:Last reviewed:start":"2026-10-01"}
</properties>
<content>
## Postoperative warning

Any patient post RYGB with recurrent severe colicky abdominal pain needs urgent diagnostic laparoscopy even when CT abdomen is completely normal and serum lactate remains normal because up to thirty percent of internal hernias have normal imaging.
</content>
</page>""",
        },
    ]


@contextmanager
def _client_with_cases(
    tmp_path: Path,
    llm_mock: _CasesMockLLM | None = None,
    seed_scripts: bool = True,
    min_cosine: float = 0.0,
) -> Iterator[TestClient]:
    settings = _make_settings(tmp_path, min_cosine=min_cosine)
    app = create_app(settings_override=settings)
    app.dependency_overrides[get_optional_embedding_client] = lambda: _CasesFakeEmbedder()
    app.dependency_overrides[get_optional_llm_client] = lambda: llm_mock
    with TestClient(app) as client:
        if seed_scripts:
            imp = client.post(
                "/api/illness-scripts/import",
                headers=_headers(),
                json={"scripts": _sample_scripts()},
            )
            assert imp.status_code == 201, imp.text
        yield client


class TestSurgicalCaseDirectory:
    def test_default_seeding_custom_create_duplicate_409_and_persistent_delete(
        self, tmp_path: Path
    ) -> None:
        with _client_with_cases(tmp_path, seed_scripts=False) as client:
            res = client.get("/api/cases", headers=_headers())
            assert res.status_code == 200, res.text
            data = res.json()
            assert data["count"] == 12
            assert len(data["cases"]) == 12
            titles = {c["title"] for c in data["cases"]}
            assert "Laparoscopic Cholecystectomy" in titles
            assert "Roux-en-Y Gastric Bypass (RYGB)" in titles
            for c in data["cases"]:
                assert c["is_custom"] is False
                assert c["has_preop_cache"] is False
                assert c["has_postop_cache"] is False

            create_res = client.post(
                "/api/cases",
                headers=_headers(),
                json={
                    "title": "Laparoscopic Splenectomy",
                    "system": "Hepatobiliary",
                    "search_keywords": "splenectomy pneumococcal vaccination OPSI portal vein thrombosis",
                },
            )
            assert create_res.status_code == 201, create_res.text
            created = create_res.json()
            assert created["is_custom"] is True
            assert created["title"] == "Laparoscopic Splenectomy"
            assert created["system"] == "Hepatobiliary"

            dup_custom = client.post(
                "/api/cases",
                headers=_headers(),
                json={
                    "title": "  laparoscopic splenectomy ",
                    "system": "Hepatobiliary",
                    "search_keywords": "",
                },
            )
            assert dup_custom.status_code == 409

            dup_default = client.post(
                "/api/cases",
                headers=_headers(),
                json={
                    "title": "Laparoscopic Cholecystectomy",
                    "system": "Hepatobiliary",
                    "search_keywords": "",
                },
            )
            assert dup_default.status_code == 409

            del_custom = client.delete(f"/api/cases/{created['id']}", headers=_headers())
            assert del_custom.status_code == 200
            assert del_custom.json() == {"deleted": True, "id": created["id"]}

            # Recreating after soft-delete should succeed cleanly
            recreate = client.post(
                "/api/cases",
                headers=_headers(),
                json={
                    "title": "Laparoscopic Splenectomy",
                    "system": "Hepatobiliary",
                    "search_keywords": "splenectomy OPSI",
                },
            )
            assert recreate.status_code == 201
            assert client.delete(f"/api/cases/{recreate.json()['id']}", headers=_headers()).status_code == 200

            # Deleting a default curated case must not resurrect on future GET /api/cases calls
            del_default = client.delete("/api/cases/case-breast-surgery", headers=_headers())
            assert del_default.status_code == 200
            after = client.get("/api/cases", headers=_headers()).json()
            assert after["count"] == 11
            assert all(c["id"] != "case-breast-surgery" for c in after["cases"])


class TestStrictChecklistVerificationAndCaching:
    def test_drops_ungrounded_items_caches_refreshes_and_invalidates_on_import(
        self, tmp_path: Path
    ) -> None:
        def handler(_sys: str, user_prompt: str, _model: str) -> CaseChecklistLLMOutput:
            cid, excerpt = _first_chunk_and_excerpt(user_prompt)
            if "PHASE: Post-Op" in user_prompt:
                return CaseChecklistLLMOutput.model_validate(
                    {
                        "sections": [
                            {
                                "id": "red_flags",
                                "title": "Red Flags & Operative Re-Exploration Triggers",
                                "items": [
                                    {
                                        "title": "Diagnostic laparoscopy despite negative CT",
                                        "detail": "Operate for recurrent severe colicky abdominal pain after RYGB even with normal CT and normal lactate.",
                                        "timing_or_trigger": "Up to 30% of internal hernias have normal CT",
                                        "critical": True,
                                        "evidence_chunk_ids": [cid],
                                    }
                                ],
                            }
                        ],
                        "citations": [{"chunk_id": cid, "exact_excerpt": excerpt}],
                        "insufficient_evidence": False,
                        "missing_guidelines_note": "Marginal ulcer PPI duration not included in uploaded chunks.",
                    }
                )

            return CaseChecklistLLMOutput.model_validate(
                {
                    "sections": [
                        {
                            "id": "timing_and_severity",
                            "title": "Pre-Op Operative Timing & Strategy",
                            "items": [
                                {
                                    "title": "Early laparoscopic cholecystectomy within 72h",
                                    "detail": "Prefer early laparoscopic cholecystectomy using critical view of safety; bailout with subtotal if hostile.",
                                    "timing_or_trigger": "Within 72 hours of symptom onset",
                                    "critical": True,
                                    "evidence_chunk_ids": [cid],
                                },
                                {
                                    "title": "Routine pre-op CBC, PT/INR, ECG, and CXR",
                                    "detail": "Generic hospital pre-op panel not present in guideline chunks.",
                                    "timing_or_trigger": "Morning of surgery",
                                    "critical": False,
                                    "evidence_chunk_ids": ["uncited-or-fabricated-chunk-id"],
                                },
                            ],
                        },
                        {
                            "id": "prophylaxis",
                            "title": "Pre-Op Prophylaxis",
                            "items": [
                                {
                                    "title": "Routine NPO 6 hours solid / 2 hours clear",
                                    "detail": "Generic fasting instruction lacking verified citation.",
                                    "timing_or_trigger": "Pre-induction",
                                    "critical": False,
                                    "evidence_chunk_ids": ["nonexistent-chunk-999"],
                                }
                            ],
                        },
                    ],
                    "citations": [
                        {"chunk_id": cid, "exact_excerpt": excerpt},
                        {
                            "chunk_id": cid,
                            "exact_excerpt": "Fabricated sentence claiming routine INR and ECG are required before cholecystectomy",
                        },
                    ],
                    "insufficient_evidence": False,
                    "missing_guidelines_note": (
                        "Routine pre-op fasting, VTE prophylaxis, and ASA anesthetic workup are not covered in uploaded guidelines."
                    ),
                }
            )

        llm = _CasesMockLLM(handler=handler)
        with _client_with_cases(tmp_path, llm_mock=llm, seed_scripts=True) as client:
            first = client.get("/api/cases/case-cholecystectomy/checklist?phase=preop", headers=_headers())
            assert first.status_code == 200, first.text
            body = first.json()
            assert body["cached"] is False
            assert body["insufficient_evidence"] is False
            assert body["items_omitted_ungrounded"] == 2
            assert body["verification"] == {
                "citations_returned": 2,
                "citations_verified": 1,
                "items_ungrounded": 2,
            }
            assert len(body["citations"]) == 1
            assert len(body["sections"]) == 1
            assert len(body["sections"][0]["items"]) == 1
            kept = body["sections"][0]["items"][0]
            assert kept["title"] == "Early laparoscopic cholecystectomy within 72h"
            assert kept["critical"] is True
            assert len(kept["evidence_chunk_ids"]) == 1
            assert "VTE prophylaxis" in (body["missing_guidelines_note"] or "")
            assert len(llm.calls) == 1

            # Directory reflects cache availability per phase
            dir_rows = {c["id"]: c for c in client.get("/api/cases", headers=_headers()).json()["cases"]}
            assert dir_rows["case-cholecystectomy"]["has_preop_cache"] is True
            assert dir_rows["case-cholecystectomy"]["has_postop_cache"] is False

            # Repeat fetch hits cache without calling LLM
            second = client.get("/api/cases/case-cholecystectomy/checklist?phase=preop", headers=_headers())
            assert second.status_code == 200
            second_body = second.json()
            assert second_body["cached"] is True
            assert second_body["sections"] == body["sections"]
            assert len(llm.calls) == 1

            # Explicit refresh=true bypasses cache
            refreshed = client.get(
                "/api/cases/case-cholecystectomy/checklist?phase=preop&refresh=true",
                headers=_headers(),
            )
            assert refreshed.status_code == 200
            assert refreshed.json()["cached"] is False
            assert len(llm.calls) == 2

            # Separate phase (Post-Op on RYGB) builds & caches independently
            rygb_post = client.get("/api/cases/case-rygb/checklist?phase=postop", headers=_headers())
            assert rygb_post.status_code == 200
            assert rygb_post.json()["cached"] is False
            assert rygb_post.json()["sections"][0]["items"][0]["critical"] is True
            assert len(llm.calls) == 3

            # Adding a new Notion script marks the cached checklist stale without discarding it
            new_imp = client.post(
                "/api/illness-scripts/import",
                headers=_headers(),
                json={
                    "scripts": [
                        {
                            "title": "CBD injury prevention",
                            "url": "https://app.notion.com/p/cbd11122233344455566677788899922",
                            "text": """<page url="https://app.notion.com/p/cbd11122233344455566677788899922">
<properties>
{"Condition":"CBD injury prevention","System":"HPB","Priority":"High-frequency","Times tested":0,"Type":"Disease script","Guideline source":"WSES 2020","date:Last reviewed:start":"2026-10-02"}
</properties>
<content>
## 60-second summary

If severe hepatocystic inflammation prevents achieving the critical view of safety during laparoscopic cholecystectomy perform intraoperative cholangiography or convert to bailout subtotal cholecystectomy.
</content>
</page>""",
                        }
                    ]
                },
            )
            assert new_imp.status_code == 201

            dir_after_import = {
                c["id"]: c for c in client.get("/api/cases", headers=_headers()).json()["cases"]
            }
            assert dir_after_import["case-cholecystectomy"]["has_preop_cache"] is True
            assert dir_after_import["case-cholecystectomy"]["preop_cache_stale"] is True
            assert dir_after_import["case-rygb"]["has_postop_cache"] is True
            assert dir_after_import["case-rygb"]["postop_cache_stale"] is True

            after_import = client.get("/api/cases/case-cholecystectomy/checklist?phase=preop", headers=_headers())
            assert after_import.status_code == 200
            after_body = after_import.json()
            assert after_body["cached"] is True
            assert after_body["cache_stale"] is True
            assert after_body["sections"] == body["sections"]
            assert len(llm.calls) == 3

            # Explicit refresh=true regenerates against updated library and clears stale flag
            regenerated = client.get(
                "/api/cases/case-cholecystectomy/checklist?phase=preop&refresh=true",
                headers=_headers(),
            )
            assert regenerated.status_code == 200
            regen_body = regenerated.json()
            assert regen_body["cached"] is False
            assert regen_body["cache_stale"] is False
            assert len(llm.calls) == 4

            dir_after_refresh = {
                c["id"]: c for c in client.get("/api/cases", headers=_headers()).json()["cases"]
            }
            assert dir_after_refresh["case-cholecystectomy"]["has_preop_cache"] is True
            assert dir_after_refresh["case-cholecystectomy"]["preop_cache_stale"] is False


class TestCasesInsufficientEvidenceAndErrors:
    def test_empty_library_returns_insufficient_evidence_without_llm_call(self, tmp_path: Path) -> None:
        llm = _CasesMockLLM()
        with _client_with_cases(tmp_path, llm_mock=llm, seed_scripts=False) as client:
            resp = client.get("/api/cases/case-asbo/checklist?phase=preop", headers=_headers())
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["insufficient_evidence"] is True
            assert body["sections"] == []
            assert body["citations"] == []
            assert "No uploaded guideline chunks matched" in (body["evidence_gap_note"] or "")
            assert len(llm.calls) == 0

            missing = client.get("/api/cases/nonexistent-case/checklist?phase=preop", headers=_headers())
            assert missing.status_code == 404

    def test_fabricated_citations_force_insufficient_evidence_and_omit_sections(
        self, tmp_path: Path
    ) -> None:
        def handler(_sys: str, user_prompt: str, _model: str) -> CaseChecklistLLMOutput:
            cid, _ = _first_chunk_and_excerpt(user_prompt)
            return CaseChecklistLLMOutput.model_validate(
                {
                    "sections": [
                        {
                            "id": "postop_checks",
                            "title": "Post-Op Bedside Checks",
                            "items": [
                                {
                                    "title": "Remove drain at POD 1",
                                    "detail": "Fabricated drain rule with hallucinated quote.",
                                    "timing_or_trigger": "POD 1",
                                    "critical": False,
                                    "evidence_chunk_ids": [cid],
                                }
                            ],
                        }
                    ],
                    "citations": [
                        {
                            "chunk_id": cid,
                            "exact_excerpt": "Completely hallucinated guideline recommendation that does not exist in uploaded text",
                        }
                    ],
                    "insufficient_evidence": False,
                }
            )

        llm = _CasesMockLLM(handler=handler)
        with _client_with_cases(tmp_path, llm_mock=llm, seed_scripts=True) as client:
            resp = client.get("/api/cases/case-cholecystectomy/checklist?phase=postop", headers=_headers())
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["insufficient_evidence"] is True
            assert body["sections"] == []
            assert body["citations"] == []
            assert body["items_omitted_ungrounded"] == 1
            assert body["verification"]["citations_verified"] == 0
            assert "do not contain verified Post-Op" in (body["evidence_gap_note"] or "")
