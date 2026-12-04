"""Evaluation harness for Phase 2 consult retrieval, citation grounding, and MIN_COSINE calibration."""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

from backend.config import PROJECT_ROOT, Settings, get_settings
from backend.consult import ConsultLLMClient, OpenAIConsultLLMClient, run_consult
from backend.db import db_session, init_db
from backend.ingest import EmbeddingClient, OpenAIEmbeddingClient
from backend.rag import VectorIndexCache


@dataclass
class EvalCase:
    """Single evaluation case parsed from eval/cases.jsonl."""

    id: str
    vignette: str
    should_abstain: bool
    expected_dx_any_of: list[str] = field(default_factory=list)
    expected_page: Optional[int] = None
    guideline_title: Optional[str] = None
    notes: str = ""


@dataclass
class CaseMetrics:
    """Computed metrics for one evaluated case."""

    case_id: str
    should_abstain: bool
    predicted_abstain: bool
    best_cosine: Optional[float]
    llm_skipped: bool
    retrieval_hit: Optional[bool]
    top1_dx_hit: Optional[bool]
    top3_dx_hit: Optional[bool]
    citations_returned: int
    citations_verified: int
    items_total: int
    items_ungrounded: int
    error: Optional[str] = None


@dataclass
class MinCosineSuggestion:
    """Recommended MIN_COSINE separating should_abstain cases from in-scope cases."""

    suggested_threshold: Optional[float]
    in_scope_min: Optional[float]
    in_scope_max: Optional[float]
    abstain_min: Optional[float]
    abstain_max: Optional[float]
    separation_accuracy: Optional[float]
    note: str


@dataclass
class EvalSummary:
    """Aggregate Phase 2 evaluation metrics."""

    total_rows_read: int
    skipped_examples: int
    active_cases: int
    cases_evaluated: int
    cases_errored: int
    top_k: int
    current_min_cosine: float
    retrieval_hit_at_k: Optional[float]
    retrieval_hits: int
    retrieval_eligible: int
    citation_verification_rate: Optional[float]
    total_citations_verified: int
    total_citations_returned: int
    share_items_ungrounded: Optional[float]
    total_items_ungrounded: int
    total_items: int
    top1_dx_hit_rate: Optional[float]
    top1_dx_hits: int
    top3_dx_hit_rate: Optional[float]
    top3_dx_hits: int
    dx_eligible: int
    abstention_precision: Optional[float]
    abstention_recall: Optional[float]
    abstention_tp: int
    abstention_fp: int
    abstention_fn: int
    abstention_tn: int


def load_eval_cases(cases_path: Path) -> tuple[list[EvalCase], int]:
    """Read JSONL evaluation cases, skipping rows where _example is truthy."""
    if not cases_path.exists():
        raise FileNotFoundError(f"Evaluation cases file not found: {cases_path}")

    cases: list[EvalCase] = []
    skipped_examples = 0

    for line_no, raw_line in enumerate(cases_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {cases_path}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Line {line_no} in {cases_path} must be a JSON object.")
        if bool(obj.get("_example")):
            skipped_examples += 1
            continue

        expected_page_raw = obj.get("expected_page")
        expected_page = int(expected_page_raw) if expected_page_raw is not None else None
        guideline_title_raw = obj.get("guideline_title")
        guideline_title = (
            str(guideline_title_raw).strip() if guideline_title_raw not in (None, "") else None
        )

        cases.append(
            EvalCase(
                id=str(obj.get("id") or f"case-{line_no}"),
                vignette=str(obj.get("vignette") or "").strip(),
                should_abstain=bool(obj.get("should_abstain", False)),
                expected_dx_any_of=[
                    str(dx).strip() for dx in (obj.get("expected_dx_any_of") or []) if str(dx).strip()
                ],
                expected_page=expected_page,
                guideline_title=guideline_title,
                notes=str(obj.get("notes") or ""),
            )
        )

    return cases, skipped_examples


def _matches_any_dx(condition: str, expected_dx_any_of: Sequence[str]) -> bool:
    cond_low = condition.strip().lower()
    if not cond_low:
        return False
    for dx in expected_dx_any_of:
        dx_low = dx.strip().lower()
        if not dx_low:
            continue
        if dx_low in cond_low or (len(cond_low) >= 4 and cond_low in dx_low):
            return True
    return False


def suggest_min_cosine(results: Sequence[CaseMetrics]) -> MinCosineSuggestion:
    """Compute the cosine threshold that best separates should_abstain cases from the rest."""
    abstain_scores = [
        r.best_cosine for r in results if r.should_abstain and r.best_cosine is not None and r.error is None
    ]
    keep_scores = [
        r.best_cosine for r in results if not r.should_abstain and r.best_cosine is not None and r.error is None
    ]

    if not abstain_scores or not keep_scores:
        return MinCosineSuggestion(
            suggested_threshold=None,
            in_scope_min=round(min(keep_scores), 4) if keep_scores else None,
            in_scope_max=round(max(keep_scores), 4) if keep_scores else None,
            abstain_min=round(min(abstain_scores), 4) if abstain_scores else None,
            abstain_max=round(max(abstain_scores), 4) if abstain_scores else None,
            separation_accuracy=None,
            note=(
                "Need at least one should_abstain=true case and one should_abstain=false case "
                "with vector scores to compute a MIN_COSINE separator."
            ),
        )

    max_abs = max(abstain_scores)
    min_keep = min(keep_scores)

    if max_abs < min_keep:
        threshold = round((max_abs + min_keep) / 2.0, 4)
        return MinCosineSuggestion(
            suggested_threshold=threshold,
            in_scope_min=round(min_keep, 4),
            in_scope_max=round(max(keep_scores), 4),
            abstain_min=round(min(abstain_scores), 4),
            abstain_max=round(max_abs, 4),
            separation_accuracy=1.0,
            note=(
                f"Clean separation between abstain max ({max_abs:.4f}) and in-scope min ({min_keep:.4f})."
            ),
        )

    unique_scores = sorted(set(abstain_scores + keep_scores))
    candidates: list[float] = [max(0.0, unique_scores[0] - 0.01)]
    for i in range(len(unique_scores) - 1):
        candidates.append((unique_scores[i] + unique_scores[i + 1]) / 2.0)
    candidates.append(min(1.0, unique_scores[-1] + 0.01))

    mean_mid = ((sum(abstain_scores) / len(abstain_scores)) + (sum(keep_scores) / len(keep_scores))) / 2.0
    best_tuple: tuple[int, float, float, float] | None = None

    total = len(abstain_scores) + len(keep_scores)
    for t in candidates:
        tp_abs = sum(1 for s in abstain_scores if s < t)
        tp_keep = sum(1 for s in keep_scores if s >= t)
        correct = tp_abs + tp_keep
        balanced = 0.5 * ((tp_abs / len(abstain_scores)) + (tp_keep / len(keep_scores)))
        rank = (correct, round(balanced, 6), -abs(t - mean_mid), t)
        if best_tuple is None or rank > best_tuple:
            best_tuple = rank

    assert best_tuple is not None
    best_correct, _best_bal, _neg_dist, best_t = best_tuple
    threshold = round(best_t, 4)
    acc = round(best_correct / total, 4)
    return MinCosineSuggestion(
        suggested_threshold=threshold,
        in_scope_min=round(min_keep, 4),
        in_scope_max=round(max(keep_scores), 4),
        abstain_min=round(min(abstain_scores), 4),
        abstain_max=round(max_abs, 4),
        separation_accuracy=acc,
        note=(
            f"Best overlapping separator across {total} cases: MIN_COSINE={threshold:.4f} "
            f"(accuracy {best_correct}/{total} = {acc:.1%}; abstain max {max_abs:.4f} overlaps in-scope min {min_keep:.4f})."
        ),
    )


def _fmt_pct(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def _render_markdown_report(
    timestamp_str: str,
    cases_path: Path,
    summary: EvalSummary,
    suggestion: MinCosineSuggestion,
    per_case_records: Sequence[dict[str, Any]],
) -> str:
    lines = [
        f"# SurgRecall Evaluation Report ({timestamp_str})",
        "",
        f"- **Dataset:** `{cases_path}`",
        f"- **Active cases evaluated:** {summary.cases_evaluated}/{summary.active_cases} "
        f"(skipped `{summary.skipped_examples}` `_example` row(s); errors: {summary.cases_errored})",
        f"- **TOP_K:** {summary.top_k} | **Current MIN_COSINE:** {summary.current_min_cosine}",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Value | Counts |",
        "| --- | --- | --- |",
        f"| Retrieval Hit@{summary.top_k} | {_fmt_pct(summary.retrieval_hit_at_k)} | "
        f"{summary.retrieval_hits}/{summary.retrieval_eligible} |",
        f"| Citation Verification Rate | {_fmt_pct(summary.citation_verification_rate)} | "
        f"{summary.total_citations_verified}/{summary.total_citations_returned} |",
        f"| Share of Items Ungrounded | {_fmt_pct(summary.share_items_ungrounded)} | "
        f"{summary.total_items_ungrounded}/{summary.total_items} |",
        f"| Top-1 Differential Hit | {_fmt_pct(summary.top1_dx_hit_rate)} | "
        f"{summary.top1_dx_hits}/{summary.dx_eligible} |",
        f"| Top-3 Differential Hit | {_fmt_pct(summary.top3_dx_hit_rate)} | "
        f"{summary.top3_dx_hits}/{summary.dx_eligible} |",
        f"| Abstention Precision | {_fmt_pct(summary.abstention_precision)} | "
        f"TP={summary.abstention_tp}, FP={summary.abstention_fp} |",
        f"| Abstention Recall | {_fmt_pct(summary.abstention_recall)} | "
        f"TP={summary.abstention_tp}, FN={summary.abstention_fn} |",
        "",
        "## MIN_COSINE Suggestion",
        "",
        f"- **Suggested MIN_COSINE:** "
        f"{f'`{suggestion.suggested_threshold:.4f}`' if suggestion.suggested_threshold is not None else 'N/A'}",
        f"- **Note:** {suggestion.note}",
    ]
    if suggestion.in_scope_min is not None or suggestion.abstain_min is not None:
        lines.append(
            f"- **Observed best_cosine ranges:** "
            f"in-scope [{suggestion.in_scope_min}, {suggestion.in_scope_max}] vs "
            f"abstain [{suggestion.abstain_min}, {suggestion.abstain_max}]"
        )

    lines.extend(["", "## Per-Case Breakdown", ""])
    if not per_case_records:
        lines.append("_No active cases were present (`_example: true` rows were skipped)._")
    else:
        lines.extend(
            [
                "| ID | Should Abstain | Predicted Abstain | Best Cosine | Retrieval Hit | Top-1 Dx | Top-3 Dx | Verified Cites | Ungrounded |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rec in per_case_records:
            m = rec["metrics"]
            cos_str = f"{m['best_cosine']:.3f}" if m["best_cosine"] is not None else "N/A"
            ret_str = "N/A" if m["retrieval_hit"] is None else ("PASS" if m["retrieval_hit"] else "MISS")
            dx1_str = "N/A" if m["top1_dx_hit"] is None else ("PASS" if m["top1_dx_hit"] else "MISS")
            dx3_str = "N/A" if m["top3_dx_hit"] is None else ("PASS" if m["top3_dx_hit"] else "MISS")
            cites_str = f"{m['citations_verified']}/{m['citations_returned']}"
            ung_str = f"{m['items_ungrounded']}/{m['items_total']}"
            lines.append(
                f"| `{m['case_id']}` | {m['should_abstain']} | {m['predicted_abstain']} | "
                f"{cos_str} | {ret_str} | {dx1_str} | {dx3_str} | {cites_str} | {ung_str} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    *,
    conn: sqlite3.Connection,
    settings: Settings,
    cases_path: Path,
    output_dir: Path,
    embedding_client: Optional[EmbeddingClient],
    llm_client: Optional[ConsultLLMClient],
    index_cache: Optional[VectorIndexCache] = None,
    specialty_filter: Optional[str] = None,
    now: Optional[datetime] = None,
) -> tuple[EvalSummary, MinCosineSuggestion, Path, Path]:
    """Run all non-example cases and write Markdown + per-case JSON reports."""
    cases, skipped_examples = load_eval_cases(cases_path)
    cache = index_cache or VectorIndexCache()
    run_dt = now or datetime.now()
    timestamp_str = run_dt.strftime("%Y%m%d-%H%M")

    case_metrics: list[CaseMetrics] = []
    per_case_records: list[dict[str, Any]] = []

    retrieval_hits = 0
    retrieval_eligible = 0
    total_cites_verified = 0
    total_cites_returned = 0
    total_items_ungrounded = 0
    total_items = 0
    top1_hits = 0
    top3_hits = 0
    dx_eligible = 0
    abs_tp = 0
    abs_fp = 0
    abs_fn = 0
    abs_tn = 0
    errored = 0

    for case in cases:
        try:
            resp = run_consult(
                conn=conn,
                index_cache=cache,
                vignette=case.vignette,
                settings=settings,
                embedding_client=embedding_client,
                llm_client=llm_client,
                specialty_filter=specialty_filter,
                save_history=False,
            )

            # 1. Retrieval hit@TOP_K (only for cases expecting a non-null page)
            ret_hit: Optional[bool] = None
            if not case.should_abstain and case.expected_page is not None:
                retrieval_eligible += 1
                title_needle = case.guideline_title.lower() if case.guideline_title else None
                ret_hit = any(
                    c.page_number == case.expected_page
                    and (title_needle is None or title_needle in c.guideline_title.lower())
                    for c in resp.retrieved_chunks
                )
                if ret_hit:
                    retrieval_hits += 1

            # 2. Top-1 & Top-3 differential hit
            dx1_hit: Optional[bool] = None
            dx3_hit: Optional[bool] = None
            if not case.should_abstain and case.expected_dx_any_of:
                dx_eligible += 1
                dx1_hit = bool(
                    resp.ranked_differential
                    and _matches_any_dx(resp.ranked_differential[0].condition, case.expected_dx_any_of)
                )
                dx3_hit = any(
                    _matches_any_dx(item.condition, case.expected_dx_any_of)
                    for item in resp.ranked_differential[:3]
                )
                if dx1_hit:
                    top1_hits += 1
                if dx3_hit:
                    top3_hits += 1

            # 3. Citations & ungrounded items
            c_ret = resp.verification.citations_returned
            c_ver = resp.verification.citations_verified
            total_cites_returned += c_ret
            total_cites_verified += c_ver

            items_cnt = (
                len(resp.ranked_differential)
                + len(resp.discriminating_workup)
                + (1 if resp.management_algorithm is not None else 0)
                + len(resp.surgical_pearls_and_pitfalls)
            )
            items_ung = resp.verification.items_ungrounded
            total_items += items_cnt
            total_items_ungrounded += items_ung

            # 4. Abstention confusion matrix
            pred_abs = resp.insufficient_evidence
            if pred_abs and case.should_abstain:
                abs_tp += 1
            elif pred_abs and not case.should_abstain:
                abs_fp += 1
            elif not pred_abs and case.should_abstain:
                abs_fn += 1
            else:
                abs_tn += 1

            cm = CaseMetrics(
                case_id=case.id,
                should_abstain=case.should_abstain,
                predicted_abstain=pred_abs,
                best_cosine=resp.best_cosine,
                llm_skipped=resp.llm_skipped,
                retrieval_hit=ret_hit,
                top1_dx_hit=dx1_hit,
                top3_dx_hit=dx3_hit,
                citations_returned=c_ret,
                citations_verified=c_ver,
                items_total=items_cnt,
                items_ungrounded=items_ung,
            )
            case_metrics.append(cm)
            per_case_records.append(
                {
                    "case": asdict(case),
                    "metrics": asdict(cm),
                    "response": resp.model_dump(mode="json"),
                }
            )
        except Exception as exc:
            errored += 1
            cm = CaseMetrics(
                case_id=case.id,
                should_abstain=case.should_abstain,
                predicted_abstain=False,
                best_cosine=None,
                llm_skipped=False,
                retrieval_hit=None,
                top1_dx_hit=None,
                top3_dx_hit=None,
                citations_returned=0,
                citations_verified=0,
                items_total=0,
                items_ungrounded=0,
                error=f"{type(exc).__name__}: {exc}",
            )
            case_metrics.append(cm)
            per_case_records.append(
                {
                    "case": asdict(case),
                    "metrics": asdict(cm),
                    "response": None,
                }
            )

    summary = EvalSummary(
        total_rows_read=len(cases) + skipped_examples,
        skipped_examples=skipped_examples,
        active_cases=len(cases),
        cases_evaluated=len(cases) - errored,
        cases_errored=errored,
        top_k=settings.top_k,
        current_min_cosine=settings.min_cosine,
        retrieval_hit_at_k=(retrieval_hits / retrieval_eligible) if retrieval_eligible > 0 else None,
        retrieval_hits=retrieval_hits,
        retrieval_eligible=retrieval_eligible,
        citation_verification_rate=(
            total_cites_verified / total_cites_returned if total_cites_returned > 0 else None
        ),
        total_citations_verified=total_cites_verified,
        total_citations_returned=total_cites_returned,
        share_items_ungrounded=(total_items_ungrounded / total_items) if total_items > 0 else None,
        total_items_ungrounded=total_items_ungrounded,
        total_items=total_items,
        top1_dx_hit_rate=(top1_hits / dx_eligible) if dx_eligible > 0 else None,
        top1_dx_hits=top1_hits,
        top3_dx_hit_rate=(top3_hits / dx_eligible) if dx_eligible > 0 else None,
        top3_dx_hits=top3_hits,
        dx_eligible=dx_eligible,
        abstention_precision=(abs_tp / (abs_tp + abs_fp)) if (abs_tp + abs_fp) > 0 else None,
        abstention_recall=(abs_tp / (abs_tp + abs_fn)) if (abs_tp + abs_fn) > 0 else None,
        abstention_tp=abs_tp,
        abstention_fp=abs_fp,
        abstention_fn=abs_fn,
        abstention_tn=abs_tn,
    )
    suggestion = suggest_min_cosine(case_metrics)

    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"report-{timestamp_str}.md"
    json_path = output_dir / f"report-{timestamp_str}.json"

    md_text = _render_markdown_report(timestamp_str, cases_path, summary, suggestion, per_case_records)
    md_path.write_text(md_text, encoding="utf-8")

    json_payload = {
        "timestamp": timestamp_str,
        "cases_file": str(cases_path),
        "summary": asdict(summary),
        "min_cosine_suggestion": asdict(suggestion),
        "cases": per_case_records,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    return summary, suggestion, md_path, json_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate SurgRecall Consult retrieval & grounding.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=PROJECT_ROOT / "eval" / "cases.jsonl",
        help="Path to JSONL evaluation cases file (default: eval/cases.jsonl)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "eval",
        help="Directory for report-YYYYMMDD-HHMM.md and per-case JSON (default: eval)",
    )
    parser.add_argument(
        "--specialty",
        type=str,
        default=None,
        help="Optional specialty filter passed to consult retrieval",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    init_db(settings.db_path)

    embedding_client = (
        OpenAIEmbeddingClient(
            api_key=settings.effective_embedding_api_keys,
            base_url=settings.effective_embedding_base_url or None,
        )
        if settings.effective_embedding_api_keys
        else None
    )
    llm_client = (
        OpenAIConsultLLMClient(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url or None,
        )
        if settings.llm_api_key
        else None
    )

    with db_session(settings.db_path) as conn:
        summary, suggestion, md_path, json_path = run_evaluation(
            conn=conn,
            settings=settings,
            cases_path=args.cases,
            output_dir=args.output_dir,
            embedding_client=embedding_client,
            llm_client=llm_client,
            specialty_filter=args.specialty,
        )

    print(
        f"Evaluated {summary.cases_evaluated}/{summary.active_cases} active case(s) "
        f"(skipped {summary.skipped_examples} _example row(s))."
    )
    print(f"  Retrieval hit@{summary.top_k}:       {_fmt_pct(summary.retrieval_hit_at_k)} ({summary.retrieval_hits}/{summary.retrieval_eligible})")
    print(f"  Citation verification rate: {_fmt_pct(summary.citation_verification_rate)} ({summary.total_citations_verified}/{summary.total_citations_returned})")
    print(f"  Share of items ungrounded:  {_fmt_pct(summary.share_items_ungrounded)} ({summary.total_items_ungrounded}/{summary.total_items})")
    print(f"  Top-1 differential hit:     {_fmt_pct(summary.top1_dx_hit_rate)} ({summary.top1_dx_hits}/{summary.dx_eligible})")
    print(f"  Top-3 differential hit:     {_fmt_pct(summary.top3_dx_hit_rate)} ({summary.top3_dx_hits}/{summary.dx_eligible})")
    print(f"  Abstention precision:       {_fmt_pct(summary.abstention_precision)} (TP={summary.abstention_tp}, FP={summary.abstention_fp})")
    print(f"  Abstention recall:          {_fmt_pct(summary.abstention_recall)} (TP={summary.abstention_tp}, FN={summary.abstention_fn})")
    if suggestion.suggested_threshold is not None:
        print(f"MIN_COSINE suggestion: {suggestion.suggested_threshold:.4f} — {suggestion.note}")
    else:
        print(f"MIN_COSINE suggestion: N/A — {suggestion.note}")
    print(f"Reports written:\n  - {md_path}\n  - {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
