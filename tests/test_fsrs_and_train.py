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
    CardMCQLLMOutput,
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
    def test_seed_from_scripts_is_idempotent_and_queue_enforces_fsrs_and_source_filters(self, tmp_path: Path) -> None:
        with _client_with_scripts(tmp_path) as (client, settings):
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

            # Set explicit FSRS due_date values:
            # - High-frequency earliest due (past_earliest)
            # - One Personal miss due later (past_later) -> must NOT jump ahead of High-frequency
            # - One Personal miss due in future (future_due) -> excluded by FSRS due_date <= now
            now = datetime.now(timezone.utc)
            past_earliest = (now - timedelta(hours=4)).isoformat()
            past_later = (now - timedelta(hours=1)).isoformat()
            future_due = (now + timedelta(days=2)).isoformat()
            with db_session(settings.db_path) as conn:
                conn.execute(
                    "UPDATE recall_cards SET due_date = ? WHERE priority_tag = 'High-frequency'",
                    (past_earliest,),
                )
                pm_rows = conn.execute(
                    "SELECT id FROM recall_cards WHERE priority_tag = 'Personal miss' ORDER BY id"
                ).fetchall()
                assert len(pm_rows) == 2
                due_pm_id = str(pm_rows[0]["id"])
                future_pm_id = str(pm_rows[1]["id"])
                conn.execute(
                    "UPDATE recall_cards SET due_date = ? WHERE id = ?",
                    (past_later, due_pm_id),
                )
                conn.execute(
                    "UPDATE recall_cards SET due_date = ? WHERE id = ?",
                    (future_due, future_pm_id),
                )

                # Add a non-Notion PDF guideline card and a consult_derived card (both due now)
                pdf_gid = "pdf-guideline-1"
                conn.execute(
                    """
                    INSERT INTO guidelines (
                        id, title, specialty, year, filename, page_count, chunk_count,
                        embedding_model, report_json, created_at
                    ) VALUES (?, 'WSES 2020 Appendicitis', 'Colorectal', 2020, 'wses_app.pdf',
                              5, 1, 'gemini-embedding-001', '{}', ?)
                    """,
                    (pdf_gid, past_earliest),
                )
                conn.execute(
                    """
                    INSERT INTO recall_cards (
                        id, source_consult_id, script_id, guideline_id, specialty, card_mode,
                        priority_tag, base_scenario, prompt_question, target_diagnosis,
                        management_threshold, rationale_and_citation, citations_json,
                        status, grounded, fsrs_state_json, due_date, updated_at
                    ) VALUES (?, NULL, NULL, ?, 'Colorectal', 'standard', 'High-frequency',
                              'PDF base scenario', 'PDF prompt?', 'Appendicitis',
                              'Appendicectomy', 'PDF rationale', '[]',
                              'approved', 1, ?, ?, ?)
                    """,
                    ("card-pdf", pdf_gid, new_card_state_json(), past_later, past_later),
                )
                conn.execute(
                    """
                    INSERT INTO recall_cards (
                        id, source_consult_id, script_id, guideline_id, specialty, card_mode,
                        priority_tag, base_scenario, prompt_question, target_diagnosis,
                        management_threshold, rationale_and_citation, citations_json,
                        status, grounded, fsrs_state_json, due_date, updated_at
                    ) VALUES (?, NULL, NULL, NULL, 'Colorectal', 'consult_derived', 'High-frequency',
                              'Consult scenario', 'Consult prompt?', 'Appendicitis',
                              'Laparoscopy', 'Consult rationale', '[]',
                              'approved', 1, ?, ?, ?)
                    """,
                    ("card-consult", new_card_state_json(), past_later, past_later),
                )

            # Future Personal miss is excluded by FSRS due_date <= now; deterministic order ignores priority_tag
            det_queue = client.get("/api/train/queue?filter_mode=due&randomize=false", headers=_headers())
            assert det_queue.status_code == 200
            det_data = det_queue.json()
            assert det_data["due_count"] == 4
            assert det_data["cards"][0]["priority_tag"] == "High-frequency"
            assert all(c["id"] != future_pm_id for c in det_data["cards"])

            # Default due queue randomizes across due cards (multiple draws produce varying orders)
            first_ids = {
                client.get("/api/train/queue?filter_mode=due", headers=_headers()).json()["cards"][0]["id"]
                for _ in range(25)
            }
            assert len(first_ids) > 1

            # Source filters isolate Notion vs PDF guidelines vs specific PDF vs Consult cards
            q_notion = client.get("/api/train/queue?filter_mode=due&source=notion", headers=_headers()).json()
            assert q_notion["total_matching"] == 2
            assert all(c["card_mode"] == "cold_recall" for c in q_notion["cards"])

            q_pdf = client.get("/api/train/queue?filter_mode=due&source=guideline", headers=_headers()).json()
            assert [c["id"] for c in q_pdf["cards"]] == ["card-pdf"]

            q_pdf_specific = client.get(
                f"/api/train/queue?filter_mode=due&source=guideline:{pdf_gid}",
                headers=_headers(),
            ).json()
            assert [c["id"] for c in q_pdf_specific["cards"]] == ["card-pdf"]

            q_consult = client.get("/api/train/queue?filter_mode=due&source=consult", headers=_headers()).json()
            assert [c["id"] for c in q_consult["cards"]] == ["card-consult"]

            bad_src = client.get("/api/train/queue?filter_mode=due&source=invalid", headers=_headers())
            assert bad_src.status_code == 400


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


class TestCardMCQ:
    def test_mcq_ai_generation_caching_and_offline_fallback_upgrade(self, tmp_path: Path) -> None:
        calls = {"mcq": 0}

        def mcq_handler(schema: type[Any], _sys: str, _user: str, _model: str) -> Any:
            assert schema is CardMCQLLMOutput
            calls["mcq"] += 1
            return CardMCQLLMOutput.model_validate(
                {
                    "options": [
                        {
                            "text": "Proceed directly to diagnostic laparoscopy despite normal CT and lactate.",
                            "is_correct": True,
                            "explanation": "Normal CT and lactate do not exclude internal hernia after RYGB.",
                        },
                        {
                            "text": "Reassure and discharge with oral analgesia after normal CT abdomen.",
                            "is_correct": False,
                            "explanation": "Premature closure risks closed-loop strangulation.",
                        },
                        {
                            "text": "Repeat contrast CT in twenty four hours if pain persists.",
                            "is_correct": False,
                            "explanation": "Waiting 24 hours risks bowel infarction.",
                        },
                        {
                            "text": "Start outpatient PPI therapy and arrange elective gastroscopy.",
                            "is_correct": False,
                            "explanation": "Misses surgical mechanical obstruction.",
                        },
                    ]
                }
            )

        mock_llm = _TrainMockLLM(json_handler=mcq_handler)
        with _client_with_scripts(tmp_path, llm_mock=mock_llm) as (client, settings):
            seed = client.post("/api/train/seed-scripts", headers=_headers())
            assert seed.status_code == 200
            cards = seed.json()["cards"]
            # Ensure >= 4 distinct management_threshold peers exist for offline deck fallback
            with db_session(settings.db_path) as conn:
                for idx, (dx, mgmt_text) in enumerate(
                    [
                        ("Sigmoid volvulus", "Flexible sigmoidoscopic decompression if no peritonitis or ischaemia."),
                        ("Boerhaave syndrome", "Immediate broad-spectrum IV antibiotics, NPO, and urgent thoracic surgical repair."),
                        ("Mesenteric ischaemia", "Immediate CT angiography followed by endovascular or open revascularization."),
                    ]
                ):
                    conn.execute(
                        """
                        INSERT INTO recall_cards (
                            id, specialty, card_mode, priority_tag, base_scenario, prompt_question,
                            target_diagnosis, management_threshold, rationale_and_citation, citations_json,
                            status, grounded, fsrs_state_json, due_date, updated_at
                        ) VALUES (?, 'Colorectal', 'standard', 'High-frequency', ?, 'Next step?',
                                  ?, ?, 'Verified rationale', '[]', 'approved', 1, ?, '2026-11-14T12:00:00+00:00', '2026-11-14T12:00:00+00:00')
                        """,
                        (
                            f"peer-mcq-{idx}",
                            f"Scenario for {dx}",
                            dx,
                            mgmt_text,
                            new_card_state_json(),
                        ),
                    )
            target_id = cards[0]["id"]

            # 1. AI MCQ generation
            res1 = client.post(f"/api/train/cards/{target_id}/mcq", headers=_headers(), json={})
            assert res1.status_code == 200, res1.text
            body1 = res1.json()
            assert body1["source"] == "ai"
            assert body1["cached"] is False
            assert len(body1["options"]) == 4
            assert sum(1 for o in body1["options"] if o["is_correct"]) == 1
            assert body1["options"][body1["correct_index"]]["is_correct"] is True
            assert calls["mcq"] == 1

            # 2. Second request uses cached options without invoking LLM
            res2 = client.post(f"/api/train/cards/{target_id}/mcq", headers=_headers(), json={})
            assert res2.status_code == 200
            body2 = res2.json()
            assert body2["cached"] is True
            assert calls["mcq"] == 1
            assert body2["options"][body2["correct_index"]]["is_correct"] is True

            # 3. force_refresh regenerates via LLM
            res3 = client.post(
                f"/api/train/cards/{target_id}/mcq",
                headers=_headers(),
                json={"force_refresh": True},
            )
            assert res3.status_code == 200
            assert res3.json()["cached"] is False
            assert calls["mcq"] == 2

            # 4. Missing card returns 404
            missing = client.post("/api/train/cards/nonexistent/mcq", headers=_headers(), json={})
            assert missing.status_code == 404

            # 5. Offline deck_fallback works without LLM key, then upgrades when LLM returns
            other_id = cards[2]["id"]
            app = client.app
            app.dependency_overrides[get_optional_llm_client] = lambda: None
            off = client.post(f"/api/train/cards/{other_id}/mcq", headers=_headers(), json={})
            assert off.status_code == 200, off.text
            off_body = off.json()
            assert off_body["source"] == "deck_fallback"
            assert len(off_body["options"]) == 4
            assert off_body["options"][off_body["correct_index"]]["is_correct"] is True

            # Second offline call hits deck_fallback cache
            off2 = client.post(f"/api/train/cards/{other_id}/mcq", headers=_headers(), json={})
            assert off2.status_code == 200
            assert off2.json()["cached"] is True

            # Coming back online automatically upgrades deck_fallback to AI
            app.dependency_overrides[get_optional_llm_client] = lambda: mock_llm
            upgraded = client.post(f"/api/train/cards/{other_id}/mcq", headers=_headers(), json={})
            assert upgraded.status_code == 200
            assert upgraded.json()["source"] == "ai"
            assert upgraded.json()["cached"] is False
            assert calls["mcq"] == 3
