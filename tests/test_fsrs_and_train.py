"""Tests for FSRS-5 scheduler, Notion seeding, scenario generation, mutation, and Consult-to-Train."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
from typing import Any, Iterator, Sequence

import numpy as np
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.db import db_session
from backend.fsrs import FSRSCardState, new_card_state_json, preview_intervals, schedule_review
from backend.main import create_app, get_optional_embedding_client, get_optional_llm_client
from backend.models import (
    AnswerCheckResponse,
    ConsultLLMOutput,
    ScenarioBatchLLMOutput,
    ScenarioMutateLLMOutput,
)


class _TrainFakeEmbedder:
    """Fast deterministic keyword embedder for offline Phase 3 tests."""

    KEYWORDS = ("hernia", "rygb", "cholecystitis", "murphy", "mesh", "laparoscopy", "bariatric")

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


class _TrainMockLLM:
    """Controllable mock implementing Consult + Phase 3 structured JSON calls."""

    def __init__(self, json_handler=None, consult_handler=None) -> None:
        self._json_handler = json_handler
        self._consult_handler = consult_handler
        self.json_calls: list[dict[str, str]] = []
        self.consult_calls: list[dict[str, str]] = []

    def generate_consult(self, system_prompt: str, user_prompt: str, model: str) -> ConsultLLMOutput:
        self.consult_calls.append(
            {"system_prompt": system_prompt, "user_prompt": user_prompt, "model": model}
        )
        if self._consult_handler is not None:
            return self._consult_handler(system_prompt, user_prompt, model)
        cid, excerpt = _first_chunk_and_excerpt(user_prompt)
        return ConsultLLMOutput.model_validate(
            {
                "ranked_differential": [
                    {
                        "condition": "Internal hernia after RYGB",
                        "probability_tier": "Must-Rule-Out",
                        "discriminating_features": "Colicky abdominal pain with negative CT still requires laparoscopy.",
                        "evidence_chunk_ids": [cid],
                    }
                ],
                "discriminating_workup": [
                    {
                        "test": "CT abdomen/pelvis with IV contrast + urgent diagnostic laparoscopy",
                        "target_finding": "Mesenteric swirl sign, recognizing 20-30% CT miss rate",
                        "priority": "STAT",
                        "evidence_chunk_ids": [cid],
                    }
                ],
                "management_algorithm": {
                    "unstable_patient": "Immediate diagnostic laparoscopy or laparotomy to relieve bowel incarceration.",
                    "stable_patient": "Proceed to diagnostic laparoscopy if severe pain persists despite normal CT.",
                    "operative_trigger": "Unrelenting abdominal pain after RYGB even with normal CT and normal lactate.",
                    "evidence_chunk_ids": [cid],
                },
                "surgical_pearls_and_pitfalls": [
                    {
                        "text": "Do not delay diagnostic laparoscopy waiting for lactate rise or positive CT.",
                        "evidence_chunk_ids": [cid],
                    }
                ],
                "citations": [{"chunk_id": cid, "exact_excerpt": excerpt}],
                "insufficient_evidence": False,
            }
        )

    def generate_structured_json(
        self,
        response_model: type[Any],
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float = 0.1,
    ) -> Any:
        self.json_calls.append(
            {
                "schema": response_model.__name__,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "model": model,
            }
        )
        if self._json_handler is not None:
            return self._json_handler(response_model, system_prompt, user_prompt, model)
        raise AssertionError(f"Unhandled schema call: {response_model.__name__}")


def _first_chunk_and_excerpt(prompt: str) -> tuple[str, str]:
    """Extract first <chunk id='...'> body and a clean verbatim 10..16 word substring."""
    m = re.search(r'<chunk id="([^"]+)">\n[^\n]+\n(.*?)\n</chunk>', prompt, re.DOTALL)
    assert m is not None, f"Expected chunk block in prompt, got:\n{prompt[:400]}"
    cid = m.group(1)
    body = re.sub(r"\s+", " ", m.group(2)).strip()
    words = body.split(" ")
    excerpt = " ".join(words[: min(16, len(words))])
    assert len(excerpt.split()) >= 8, f"Chunk too short for 8+ word citation: {body}"
    return cid, excerpt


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


def _headers() -> dict[str, str]:
    return {"X-App-Token": "secret-token"}


def _sample_notion_scripts() -> list[dict[str, str]]:
    return [
        {
            "title": "Internal hernia after RYGB",
            "url": "https://app.notion.com/p/aaa11122233344455566677788899900",
            "text": """<page url="https://app.notion.com/p/aaa11122233344455566677788899900">
<properties>
{"Condition":"Internal hernia after RYGB","System":"Bariatric","Priority":"Personal miss","Times tested":0,"Type":"Disease script","Guideline source":"ASMBS 2023","date:Last reviewed:start":"2026-10-01"}
</properties>
<content>
## 60-second summary

Any patient post RYGB with severe recurrent colicky abdominal pain needs diagnostic laparoscopy even when CT abdomen is completely normal and serum lactate remains normal because up to thirty percent of internal hernias show normal imaging.

---

## Management trap

Never reassure or discharge a Roux-en-Y gastric bypass patient based solely on negative CT scan or normal white cell count when pain persists out of proportion.

---

## Cold-recall prompt

State the classic imaging trap in post-RYGB internal hernia and exact operative threshold.

## Second prompt

State the three mesenteric defects inspected during laparoscopic exploration for internal hernia.
</content>
</page>""",
        },
        {
            "title": "Acute cholecystitis",
            "url": "https://app.notion.com/p/bbb11122233344455566677788899911",
            "text": """<page url="https://app.notion.com/p/bbb11122233344455566677788899911">
<properties>
{"Condition":"Acute cholecystitis","System":"HPB","Priority":"High-frequency","Times tested":0,"Type":"Disease script","Guideline source":"TG18 / WSES 2020","date:Last reviewed:start":"2026-10-01"}
</properties>
<content>
## 60-second summary

Early laparoscopic cholecystectomy within seventy two hours of symptom onset is preferred for mild and moderate acute calculous cholecystitis using critical view of safety before clipping structures.

---

## Cold-recall prompt

State Tokyo Guidelines Grade I versus Grade II cholecystitis criteria and timing of cholecystectomy.
</content>
</page>""",
        },
    ]


@contextmanager
def _client_with_scripts(
    tmp_path: Path,
    llm_mock: _TrainMockLLM | None = None,
) -> Iterator[tuple[TestClient, Settings]]:
    settings = _make_settings(tmp_path)
    app = create_app(settings_override=settings)
    app.dependency_overrides[get_optional_embedding_client] = lambda: _TrainFakeEmbedder()
    app.dependency_overrides[get_optional_llm_client] = lambda: llm_mock
    with TestClient(app) as client:
        resp = client.post(
            "/api/illness-scripts/import",
            headers=_headers(),
            json={"scripts": _sample_notion_scripts()},
        )
        assert resp.status_code == 201, resp.text
        yield client, settings


class TestFSRS5Scheduler:
    def test_new_card_initial_intervals_and_progression(self) -> None:
        t0 = datetime(2026, 11, 13, 10, 0, tzinfo=timezone.utc)
        initial = new_card_state_json()

        again = schedule_review(initial, 1, now=t0)
        hard = schedule_review(initial, 2, now=t0)
        good = schedule_review(initial, 3, now=t0)
        easy = schedule_review(initial, 4, now=t0)

        assert again.next_state.state == "learning"
        assert hard.next_state.state == "learning"
        assert good.next_state.state == "review"
        assert easy.next_state.state == "review"
        assert again.due_at < hard.due_at < good.due_at < easy.due_at
        assert good.next_state.scheduled_days >= 1
        assert easy.next_state.scheduled_days >= 4
        assert again.next_state.reps == 1

        previews = preview_intervals(initial, now=t0)
        assert previews == {
            "1": again.interval_label,
            "2": hard.interval_label,
            "3": good.interval_label,
            "4": easy.interval_label,
        }

    def test_review_growth_and_lapse_relearning(self) -> None:
        t0 = datetime(2026, 11, 13, 10, 0, tzinfo=timezone.utc)
        step1 = schedule_review(new_card_state_json(), 3, now=t0)
        t1 = t0 + timedelta(days=max(1, step1.next_state.scheduled_days))
        step2 = schedule_review(step1.next_state.to_json(), 3, now=t1)
        assert step2.next_state.state == "review"
        assert step2.next_state.scheduled_days >= step1.next_state.scheduled_days

        t2 = t1 + timedelta(days=step2.next_state.scheduled_days)
        lapsed = schedule_review(step2.next_state.to_json(), 1, now=t2)
        assert lapsed.next_state.state == "relearning"
        assert lapsed.next_state.lapses == 1
        assert lapsed.next_state.scheduled_days == 0
        assert FSRSCardState.from_json(lapsed.next_state.to_json()).reps == 3


class TestTrainSeedAndQueue:
    def test_seed_from_scripts_is_idempotent_and_ranks_personal_miss_first(self, tmp_path: Path) -> None:
        with _client_with_scripts(tmp_path) as (client, _):
            seed1 = client.post("/api/train/seed-scripts", headers=_headers())
            assert seed1.status_code == 200, seed1.text
            body1 = seed1.json()
            assert body1["created_count"] == 3
            assert body1["skipped_existing"] == 0
            for card in body1["cards"]:
                assert card["status"] == "approved"
                assert card["grounded"] is True
                assert card["card_mode"] == "cold_recall"
                assert card["citations"][0]["is_manual_note"] is True
                assert "(your note)" in card["citations"][0]["section"]

            seed2 = client.post("/api/train/seed-scripts", headers=_headers())
            assert seed2.status_code == 200
            assert seed2.json()["created_count"] == 0
            assert seed2.json()["skipped_existing"] == 3

            queue = client.get("/api/train/queue?filter_mode=due", headers=_headers())
            assert queue.status_code == 200
            q_data = queue.json()
            assert q_data["due_count"] == 3
            assert q_data["cards"][0]["priority_tag"] == "Personal miss"
            assert q_data["cards"][-1]["priority_tag"] == "High-frequency"


class TestScenarioGeneration:
    def test_auto_approves_grounded_cards_and_holds_ungrounded_in_draft(self, tmp_path: Path) -> None:
        def json_handler(schema: type[Any], _sys: str, user_prompt: str, _model: str) -> Any:
            assert schema is ScenarioBatchLLMOutput
            cid, excerpt = _first_chunk_and_excerpt(user_prompt)
            return ScenarioBatchLLMOutput.model_validate(
                {
                    "cards": [
                        {
                            "base_scenario": "32yo post-RYGB presents with recurrent severe epigastric pain and normal CT scan.",
                            "prompt_question": "What trap must not falsely reassure you, and what is the operative step?",
                            "target_diagnosis": "Internal hernia after RYGB",
                            "management_threshold": "Diagnostic laparoscopy despite normal CT and normal lactate.",
                            "rationale_and_citation": "Up to 30% of internal hernias have normal CT.",
                            "citations": [{"chunk_id": cid, "exact_excerpt": excerpt}],
                        },
                        {
                            "base_scenario": "Fabricated citation check scenario with non-matching quote.",
                            "prompt_question": "Test ungrounded quarantine.",
                            "target_diagnosis": "Cholecystitis",
                            "management_threshold": "Prompt cholecystectomy.",
                            "rationale_and_citation": "Needs verification.",
                            "citations": [
                                {
                                    "chunk_id": cid,
                                    "exact_excerpt": "Completely fabricated sentence not appearing anywhere in your ingested guidelines",
                                }
                            ],
                        },
                    ]
                }
            )

        llm = _TrainMockLLM(json_handler=json_handler)
        with _client_with_scripts(tmp_path, llm_mock=llm) as (client, _):
            gen = client.post(
                "/api/train/generate",
                headers=_headers(),
                json={
                    "system": "Bariatric",
                    "mode": "trap_breaker",
                    "count": 2,
                    "auto_approve_if_grounded": True,
                },
            )
            assert gen.status_code == 201, gen.text
            data = gen.json()
            assert data["created_count"] == 2
            assert data["auto_approved_count"] == 1
            assert data["draft_count"] == 1
            assert "draft" in (data["warning"] or "").lower()

            approved_card, draft_card = data["cards"]
            assert approved_card["status"] == "approved"
            assert approved_card["grounded"] is True
            assert draft_card["status"] == "draft"
            assert draft_card["grounded"] is False

            summary = client.get("/api/train/summary", headers=_headers()).json()
            assert summary["approved_count"] == 1
            assert summary["draft_count"] == 1
            assert summary["due_count"] == 1

            # Manual override moves draft into approved queue
            patch = client.patch(
                f"/api/train/cards/{draft_card['id']}",
                headers=_headers(),
                json={"status": "approved"},
            )
            assert patch.status_code == 200
            assert patch.json()["status"] == "approved"

    def test_escalation_and_offline_rapid_fire(self, tmp_path: Path) -> None:
        def esc_handler(schema: type[Any], _sys: str, user_prompt: str, _model: str) -> Any:
            assert schema is ScenarioBatchLLMOutput
            cid, excerpt = _first_chunk_and_excerpt(user_prompt)
            return ScenarioBatchLLMOutput.model_validate(
                {
                    "cards": [
                        {
                            "base_scenario": "On-call consult for RUQ pain, fever 38.4C, Murphy positive.",
                            "prompt_question": "What initial imaging and early operative timeframe apply?",
                            "target_diagnosis": "Acute cholecystitis",
                            "management_threshold": "Early laparoscopic cholecystectomy within 72 hours.",
                            "rationale_and_citation": "TG18 / WSES 2020 early lap chole.",
                            "escalation_step2": {
                                "finding": "At 2 AM patient becomes hypotensive BP 82/50 with worsening sepsis.",
                                "question": "What immediate shift in operative vs drainage plan is required?",
                                "expected_decision": "Resuscitate and perform urgent source control / cholecystostomy if unfit.",
                            },
                            "citations": [{"chunk_id": cid, "exact_excerpt": excerpt}],
                        }
                    ]
                }
            )

        with _client_with_scripts(tmp_path / "ai", llm_mock=_TrainMockLLM(json_handler=esc_handler)) as (
            client_ai,
            _,
        ):
            esc = client_ai.post(
                "/api/train/generate",
                headers=_headers(),
                json={"system": "HPB", "mode": "escalation", "count": 1},
            )
            assert esc.status_code == 201, esc.text
            esc_card = esc.json()["cards"][0]
            assert esc_card["escalation_step2"] is not None
            assert "BP 82/50" in esc_card["escalation_step2"]["finding"]

        # Offline Rapid-Fire works cleanly with llm_client=None
        with _client_with_scripts(tmp_path / "offline", llm_mock=None) as (client_offline, _):
            rf = client_offline.post(
                "/api/train/generate",
                headers=_headers(),
                json={"mode": "rapid_fire", "count": 2},
            )
            assert rf.status_code == 201, rf.text
            rf_data = rf.json()
            assert rf_data["created_count"] == 2
            assert rf_data["auto_approved_count"] == 2
            assert all(c["card_mode"] == "rapid_fire" and c["grounded"] is True for c in rf_data["cards"])


class TestReviewAndCaseMutation:
    def test_review_schedules_fsrs_updates_local_script_and_mutates_case(self, tmp_path: Path) -> None:
        state = {"mutate_fail": False}

        def handler(schema: type[Any], _sys: str, user_prompt: str, _model: str) -> Any:
            if schema is AnswerCheckResponse:
                return AnswerCheckResponse.model_validate(
                    {
                        "verdict": "Strong",
                        "what_you_nailed": "Identified internal hernia and operative diagnostic laparoscopy.",
                        "what_you_missed": "Mentioned checking all three mesenteric defects.",
                        "critical_rule": "Never rely on normal CT to rule out post-RYGB internal hernia.",
                    }
                )
            cid, excerpt = _first_chunk_and_excerpt(user_prompt)
            if schema is ScenarioBatchLLMOutput:
                return ScenarioBatchLLMOutput.model_validate(
                    {
                        "cards": [
                            {
                                "base_scenario": "Original presentation of post-RYGB severe colicky epigastric pain.",
                                "prompt_question": "Name the Must-Rule-Out diagnosis and decision regardless of CT.",
                                "target_diagnosis": "Internal hernia after RYGB",
                                "management_threshold": "Diagnostic laparoscopy even with normal CT.",
                                "rationale_and_citation": "Normal CT cannot exclude internal hernia.",
                                "citations": [{"chunk_id": cid, "exact_excerpt": excerpt}],
                            }
                        ]
                    }
                )
            if schema is ScenarioMutateLLMOutput:
                if state["mutate_fail"]:
                    return ScenarioMutateLLMOutput.model_validate(
                        {
                            "scenario": "Invalid hallucinated mutation",
                            "prompt_question": "What now?",
                            "key_mutation": "Fake",
                            "citations": [
                                {
                                    "chunk_id": cid,
                                    "exact_excerpt": "Nonexistent fabricated quote that must fail substring check immediately",
                                }
                            ],
                        }
                    )
                return ScenarioMutateLLMOutput.model_validate(
                    {
                        "scenario": "Mutated surface vignette: 28yo night-shift nurse 18 months post-RYGB with intermittent postprandial pain.",
                        "prompt_question": "Despite normal lactate and reassuring CT, what operative decision stands?",
                        "key_mutation": "Late 18-month post-RYGB presentation masquerading as intermittent pain",
                        "citations": [{"chunk_id": cid, "exact_excerpt": excerpt}],
                    }
                )
            raise AssertionError(f"Unexpected schema {schema}")

        with _client_with_scripts(tmp_path, llm_mock=_TrainMockLLM(json_handler=handler)) as (
            client,
            settings,
        ):
            gen = client.post(
                "/api/train/generate",
                headers=_headers(),
                json={"system": "Bariatric", "mode": "standard", "count": 1},
            )
            assert gen.status_code == 201
            card = gen.json()["cards"][0]
            assert card["needs_auto_mutation"] is False

            # AI Check My Answer before grading
            chk = client.post(
                f"/api/train/cards/{card['id']}/check-answer",
                headers=_headers(),
                json={"user_answer": "Internal hernia; take to theatre for diagnostic laparoscopy despite normal CT."},
            )
            assert chk.status_code == 200, chk.text
            assert chk.json()["verdict"] == "Strong"

            # Rate Good (3) -> FSRS moves to reps=1, local script times_tested++, needs_auto_mutation=True
            rev = client.post(
                f"/api/train/cards/{card['id']}/review",
                headers=_headers(),
                json={"rating": 3, "response_text": "Diagnostic laparoscopy.", "card_mutated": False},
            )
            assert rev.status_code == 200, rev.text
            rev_data = rev.json()
            assert rev_data["card"]["fsrs_state"]["reps"] == 1
            assert rev_data["card"]["needs_auto_mutation"] is True
            assert rev_data["script_times_tested"] == 1

            with db_session(settings.db_path) as conn:
                row = conn.execute(
                    "SELECT times_tested FROM illness_scripts WHERE id = ?",
                    (card["script_id"],),
                ).fetchone()
                assert row is not None and int(row["times_tested"]) == 1

            # Trigger Case Mutation -> base_scenario stays intact, active_variant populated
            mut = client.post(f"/api/train/cards/{card['id']}/mutate", headers=_headers())
            assert mut.status_code == 200, mut.text
            mut_card = mut.json()
            assert mut_card["mutation_count"] == 1
            assert mut_card["base_scenario"] == card["base_scenario"]
            assert mut_card["active_variant"] is not None
            assert mut_card["active_variant"]["generated_at_reps"] == 1
            assert mut_card["needs_auto_mutation"] is False

            # Fabricated mutation rejects cleanly with 400 and preserves prior active_variant
            state["mutate_fail"] = True
            bad_mut = client.post(f"/api/train/cards/{card['id']}/mutate", headers=_headers())
            assert bad_mut.status_code == 400
            q_after = client.get("/api/train/queue?filter_mode=all", headers=_headers()).json()
            kept = next(c for c in q_after["cards"] if c["id"] == card["id"])
            assert kept["mutation_count"] == 1
            assert kept["active_variant"]["scenario"] == mut_card["active_variant"]["scenario"]


class TestConsultToTrain:
    def test_capture_consult_as_approved_card_idempotently(self, tmp_path: Path) -> None:
        with _client_with_scripts(tmp_path, llm_mock=_TrainMockLLM()) as (client, _):
            consult = client.post(
                "/api/consult",
                headers=_headers(),
                json={
                    "vignette": "32yo post-RYGB POD 400 with recurrent colicky pain and normal CT abdomen.",
                    "specialty_filter": None,
                },
            )
            assert consult.status_code == 200, consult.text
            consult_id = consult.json()["consult_id"]

            card_resp = client.post(f"/api/train/from-consult/{consult_id}", headers=_headers())
            assert card_resp.status_code == 201, card_resp.text
            card = card_resp.json()
            assert card["card_mode"] == "consult_derived"
            assert card["source_consult_id"] == consult_id
            assert card["status"] == "approved"
            assert card["grounded"] is True
            assert len(card["citations"]) >= 1

            # Second click returns the same card rather than duplicating
            second = client.post(f"/api/train/from-consult/{consult_id}", headers=_headers())
            assert second.status_code == 201
            assert second.json()["id"] == card["id"]
