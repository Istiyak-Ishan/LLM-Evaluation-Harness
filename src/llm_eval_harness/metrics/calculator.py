import json
import math
from pathlib import Path

from pydantic import BaseModel, Field

from llm_eval_harness.metrics.bootstrap import ConfidenceInterval, bootstrap_ci
from llm_eval_harness.scoring.abstention import (
    AbstentionOutcome,
    classify_abstention,
)

SCORES_PATH = Path("data/processed/scores.json")
METRICS_OUTPUT_PATH = Path("reports/metrics_summary.json")


class SliceMetrics(BaseModel):
    """Metrics breakdown for a single category, language, or difficulty slice."""

    count: int
    accuracy: float
    avg_grounding: float
    hallucination_rate: float
    abstention_accuracy: float
    correct_refusal_rate: float
    false_refusal_rate: float
    avg_similarity_with_context: float


class MetricsSummary(BaseModel):
    total_questions: int
    accuracy: float  # % of questions judged correct
    avg_grounding_score: float = 0.0
    avg_similarity_no_context: float
    avg_similarity_with_context: float
    hallucination_rate: float  # % of unanswerable questions that hallucinated
    overall_hallucination_rate: float = 0.0  # % across all questions
    total_out_of_context_questions: int
    total_answerable_questions: int = 0
    total_unanswerable_questions: int = 0
    correct_refusal_count: int = 0
    false_refusal_count: int = 0
    hallucinated_unanswerable_count: int = 0
    correct_refusal_rate: float = 0.0
    false_refusal_rate: float = 0.0
    abstention_accuracy: float = 0.0
    balanced_abstention_accuracy: float = 0.0
    accuracy_by_category: dict[str, float]
    metrics_by_category: dict[str, SliceMetrics] = Field(default_factory=dict)
    metrics_by_language: dict[str, SliceMetrics] = Field(default_factory=dict)
    metrics_by_difficulty: dict[str, SliceMetrics] = Field(default_factory=dict)
    confidence_intervals: dict[str, ConfidenceInterval] = Field(default_factory=dict)
    run_id: str = ""
    provider: str = ""
    model: str = ""
    judge_provider: str = ""
    judge_model: str = ""
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    saved_cost_usd: float = 0.0
    cached_calls: int = 0


class ComparisonMetrics(BaseModel):
    test: bool = False
    dataset_path: str = ""
    bootstrap_resamples: int = 1000
    bootstrap_seed: int = 42
    judge_provider: str = ""
    judge_model: str = ""
    judge_cost_usd: float = 0.0
    judge_total_tokens: int = 0
    models: list[MetricsSummary] = Field(default_factory=list)


def load_scores(test: bool = False, data_dir: str | Path = "data") -> list[dict]:
    path = Path(data_dir) / "processed" / ("scores_test.json" if test else "scores.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(ordered[lo], 2)
    val = ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])
    return round(val, 2)


def _extract_answerable(score: dict) -> bool:
    if "answerable" in score and score["answerable"] is not None:
        return bool(score["answerable"])
    return score.get("category") != "out_of_context"


def _extract_grounding(score: dict) -> float:
    verdict = score.get("judge_verdict") or {}
    scores_dict = verdict.get("scores")
    if isinstance(scores_dict, dict) and "grounding" in scores_dict:
        return float(scores_dict["grounding"])
    if (score.get("hallucination") or {}).get("hallucinated"):
        return 0.0
    return 1.0 if verdict.get("is_correct") else 0.0


def _extract_abstained(score: dict) -> bool:
    halluc = score.get("hallucination") or {}
    verdict = score.get("judge_verdict") or {}
    if "abstained" in halluc:
        return bool(halluc["abstained"])
    if "abstained" in verdict:
        return bool(verdict["abstained"])
    answerable = _extract_answerable(score)
    return (not answerable) and (not bool(halluc.get("hallucinated", False)))


def _extract_outcome(score: dict) -> AbstentionOutcome:
    raw = score.get("abstention_outcome") or (score.get("hallucination") or {}).get("abstention_outcome")
    if raw:
        try:
            return AbstentionOutcome(raw)
        except ValueError:
            pass
    return classify_abstention(_extract_answerable(score), _extract_abstained(score))


def _compute_slice_metrics(slice_scores: list[dict]) -> SliceMetrics:
    total = len(slice_scores)
    if total == 0:
        return SliceMetrics(
            count=0,
            accuracy=0.0,
            avg_grounding=0.0,
            hallucination_rate=0.0,
            abstention_accuracy=0.0,
            correct_refusal_rate=0.0,
            false_refusal_rate=0.0,
            avg_similarity_with_context=0.0,
        )

    correct = sum(1 for s in slice_scores if s["judge_verdict"]["is_correct"])
    grounding = sum(_extract_grounding(s) for s in slice_scores) / total
    sim_ctx = sum(s["semantic_similarity_with_context"] for s in slice_scores) / total

    answerable_items = [s for s in slice_scores if _extract_answerable(s)]
    unanswerable_items = [s for s in slice_scores if not _extract_answerable(s)]

    outcomes = [_extract_outcome(s) for s in slice_scores]
    correct_refusals = sum(1 for o in outcomes if o == AbstentionOutcome.CORRECT_REFUSAL)
    false_refusals = sum(1 for o in outcomes if o == AbstentionOutcome.FALSE_REFUSAL)
    abstention_matches = sum(
        1 for s in slice_scores if _extract_abstained(s) == (not _extract_answerable(s))
    )

    hallucinated_unans = sum(1 for s in unanswerable_items if s["hallucination"]["hallucinated"])

    return SliceMetrics(
        count=total,
        accuracy=round(correct / total, 4),
        avg_grounding=round(grounding, 4),
        hallucination_rate=round(hallucinated_unans / len(unanswerable_items), 4)
        if unanswerable_items
        else 0.0,
        abstention_accuracy=round(abstention_matches / total, 4),
        correct_refusal_rate=round(correct_refusals / len(unanswerable_items), 4)
        if unanswerable_items
        else 0.0,
        false_refusal_rate=round(false_refusals / len(answerable_items), 4)
        if answerable_items
        else 0.0,
        avg_similarity_with_context=round(sim_ctx, 4),
    )


def _group_slice_metrics(scores: list[dict], field: str, default: str) -> dict[str, SliceMetrics]:
    keys = sorted({str(s.get(field) or default) for s in scores})
    return {
        key: _compute_slice_metrics([s for s in scores if str(s.get(field) or default) == key])
        for key in keys
    }


def _collect_request_latencies(scores: list[dict]) -> list[float]:
    latencies: list[float] = []
    for s in scores:
        if s.get("cached"):
            continue
        if "no_context_latency_ms" in s or "with_context_latency_ms" in s:
            no_lat = float(s.get("no_context_latency_ms", 0.0) or 0.0)
            with_lat = float(s.get("with_context_latency_ms", 0.0) or 0.0)
            latencies.extend([no_lat, with_lat])
        else:
            latencies.append(float(s.get("latency_ms", 0.0) or 0.0))
    return latencies


def compute_metrics(
    scores: list[dict],
    *,
    run_id: str = "",
    provider: str = "",
    model: str = "",
    judge_provider: str = "",
    judge_model: str = "",
    usage: dict | None = None,
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 42,
) -> MetricsSummary:
    total = len(scores)

    accuracy_flags = [1.0 if s["judge_verdict"]["is_correct"] else 0.0 for s in scores]
    grounding_vals = [_extract_grounding(s) for s in scores]
    abstention_flags = [
        1.0 if _extract_abstained(s) == (not _extract_answerable(s)) else 0.0
        for s in scores
    ]

    accuracy = round(sum(accuracy_flags) / total, 4) if total else 0.0
    avg_grounding = round(sum(grounding_vals) / total, 4) if total else 0.0

    avg_sim_no_ctx = (
        round(sum(s["semantic_similarity_no_context"] for s in scores) / total, 4)
        if total
        else 0.0
    )
    avg_sim_with_ctx = (
        round(sum(s["semantic_similarity_with_context"] for s in scores) / total, 4)
        if total
        else 0.0
    )

    answerable_scores = [s for s in scores if _extract_answerable(s)]
    unanswerable_scores = [s for s in scores if not _extract_answerable(s)]

    halluc_unans_flags = [
        1.0 if s["hallucination"]["hallucinated"] else 0.0
        for s in unanswerable_scores
    ]
    halluc_unans_count = int(sum(halluc_unans_flags))
    hallucination_rate = (
        round(halluc_unans_count / len(unanswerable_scores), 4)
        if unanswerable_scores
        else 0.0
    )
    overall_halluc_count = sum(1 for s in scores if s["hallucination"]["hallucinated"])
    overall_hallucination_rate = round(overall_halluc_count / total, 4) if total else 0.0

    outcomes = [_extract_outcome(s) for s in scores]
    correct_refusal_count = sum(1 for o in outcomes if o == AbstentionOutcome.CORRECT_REFUSAL)
    false_refusal_count = sum(1 for o in outcomes if o == AbstentionOutcome.FALSE_REFUSAL)

    correct_refusal_rate = (
        round(correct_refusal_count / len(unanswerable_scores), 4)
        if unanswerable_scores
        else 0.0
    )
    false_refusal_rate = (
        round(false_refusal_count / len(answerable_scores), 4)
        if answerable_scores
        else 0.0
    )
    abstention_accuracy = round(sum(abstention_flags) / total, 4) if total else 0.0
    if answerable_scores and unanswerable_scores:
        balanced_abstention = round(
            0.5 * (correct_refusal_rate + (1.0 - false_refusal_rate)), 4
        )
    else:
        balanced_abstention = abstention_accuracy

    metrics_by_category = _group_slice_metrics(scores, "category", "unknown")
    accuracy_by_category = {cat: sl.accuracy for cat, sl in metrics_by_category.items()}
    metrics_by_language = _group_slice_metrics(scores, "language", "en")
    metrics_by_difficulty = _group_slice_metrics(scores, "difficulty", "medium")

    confidence_intervals = {
        "accuracy": bootstrap_ci(
            accuracy_flags, n_resamples=bootstrap_resamples, seed=bootstrap_seed
        ),
        "grounding": bootstrap_ci(
            grounding_vals, n_resamples=bootstrap_resamples, seed=bootstrap_seed
        ),
        "hallucination_rate": bootstrap_ci(
            halluc_unans_flags, n_resamples=bootstrap_resamples, seed=bootstrap_seed
        ),
        "abstention_accuracy": bootstrap_ci(
            abstention_flags, n_resamples=bootstrap_resamples, seed=bootstrap_seed
        ),
    }

    latencies = _collect_request_latencies(scores)
    usage_dict = usage or {}
    avg_latency = (
        round(sum(latencies) / len(latencies), 2)
        if latencies
        else float(usage_dict.get("avg_latency_ms", 0.0) or 0.0)
    )
    p50_latency = _percentile(latencies, 50.0)
    p95_latency = _percentile(latencies, 95.0)

    total_prompt = int(
        usage_dict.get("total_prompt_tokens", sum(int(s.get("prompt_tokens", 0) or 0) for s in scores))
    )
    total_completion = int(
        usage_dict.get(
            "total_completion_tokens",
            sum(int(s.get("completion_tokens", 0) or 0) for s in scores),
        )
    )
    total_tokens = int(usage_dict.get("total_tokens", total_prompt + total_completion))
    total_cost = round(
        float(
            usage_dict.get(
                "total_cost_usd",
                sum(float(s.get("estimated_cost_usd", 0.0) or 0.0) for s in scores),
            )
        ),
        8,
    )
    saved_cost = round(float(usage_dict.get("saved_cost_usd", 0.0) or 0.0), 8)
    cached_calls = int(usage_dict.get("cached_calls", 0))

    inferred_provider = provider or (scores[0].get("provider", "") if scores else "")
    inferred_model = model or (scores[0].get("model", "") if scores else "")
    inferred_judge_provider = judge_provider or (scores[0].get("judge_provider", "") if scores else "")
    inferred_judge_model = judge_model or (scores[0].get("judge_model", "") if scores else "")

    return MetricsSummary(
        total_questions=total,
        accuracy=accuracy,
        avg_grounding_score=avg_grounding,
        avg_similarity_no_context=avg_sim_no_ctx,
        avg_similarity_with_context=avg_sim_with_ctx,
        hallucination_rate=hallucination_rate,
        overall_hallucination_rate=overall_hallucination_rate,
        total_out_of_context_questions=len(unanswerable_scores),
        total_answerable_questions=len(answerable_scores),
        total_unanswerable_questions=len(unanswerable_scores),
        correct_refusal_count=correct_refusal_count,
        false_refusal_count=false_refusal_count,
        hallucinated_unanswerable_count=halluc_unans_count,
        correct_refusal_rate=correct_refusal_rate,
        false_refusal_rate=false_refusal_rate,
        abstention_accuracy=abstention_accuracy,
        balanced_abstention_accuracy=balanced_abstention,
        accuracy_by_category=accuracy_by_category,
        metrics_by_category=metrics_by_category,
        metrics_by_language=metrics_by_language,
        metrics_by_difficulty=metrics_by_difficulty,
        confidence_intervals=confidence_intervals,
        run_id=run_id or (f"{inferred_provider}/{inferred_model}" if inferred_model else ""),
        provider=inferred_provider,
        model=inferred_model,
        judge_provider=inferred_judge_provider,
        judge_model=inferred_judge_model,
        avg_latency_ms=avg_latency,
        p50_latency_ms=p50_latency,
        p95_latency_ms=p95_latency,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_tokens=total_tokens,
        total_cost_usd=total_cost,
        saved_cost_usd=saved_cost,
        cached_calls=cached_calls,
    )


def compute_comparison_metrics(
    multi_scores_payload: dict,
    *,
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 42,
) -> ComparisonMetrics:
    """Compute per-model metrics, slices, and bootstrap CIs across all candidates."""
    judge_info = multi_scores_payload.get("judge", {})
    judge_usage = judge_info.get("usage", {})
    judge_provider = judge_info.get("provider", "")
    judge_model = judge_info.get("model", "")

    models: list[MetricsSummary] = []
    for cand in multi_scores_payload.get("candidates", []):
        summary = compute_metrics(
            cand.get("scores", []),
            run_id=cand.get("run_id", ""),
            provider=cand.get("provider", ""),
            model=cand.get("model", ""),
            judge_provider=judge_provider,
            judge_model=judge_model,
            usage=cand.get("usage", {}),
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
        models.append(summary)

    return ComparisonMetrics(
        test=bool(multi_scores_payload.get("test", False)),
        dataset_path=str(multi_scores_payload.get("dataset_path", "")),
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        judge_provider=judge_provider,
        judge_model=judge_model,
        judge_cost_usd=round(float(judge_usage.get("total_cost_usd", 0.0) or 0.0), 8),
        judge_total_tokens=int(judge_usage.get("total_tokens", 0) or 0),
        models=models,
    )


def run_metrics(
    test: bool = False,
    *,
    data_dir: str | Path = "data",
    reports_dir: str | Path = "reports",
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 42,
) -> ComparisonMetrics:
    """Load scores (multi-model if present, else legacy) and write metric summaries."""
    processed_dir = Path(data_dir) / "processed"
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)

    multi_scores_path = processed_dir / (
        "multi_scores_test.json" if test else "multi_scores.json"
    )
    if multi_scores_path.exists():
        multi_payload = json.loads(multi_scores_path.read_text(encoding="utf-8"))
        comparison = compute_comparison_metrics(
            multi_payload,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
    else:
        scores = load_scores(test=test, data_dir=data_dir)
        single = compute_metrics(
            scores,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
        comparison = ComparisonMetrics(
            test=test,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
            judge_provider=single.judge_provider,
            judge_model=single.judge_model,
            models=[single],
        )

    comparison_path = reports_path / (
        "comparison_metrics_test.json" if test else "comparison_metrics.json"
    )
    comparison_path.write_text(comparison.model_dump_json(indent=2), encoding="utf-8")

    # Preserve backward-compatible single-model metrics output
    summary_path = reports_path / (
        "metrics_summary_test.json" if test else "metrics_summary.json"
    )
    if comparison.models:
        summary_path.write_text(
            comparison.models[0].model_dump_json(indent=2),
            encoding="utf-8",
        )

    return comparison


if __name__ == "__main__":
    result = run_metrics()
    print(result.model_dump_json(indent=2))
