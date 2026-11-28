import json
import math
from pathlib import Path

from pydantic import BaseModel, Field

SCORES_PATH = Path("data/processed/scores.json")
METRICS_OUTPUT_PATH = Path("reports/metrics_summary.json")


class MetricsSummary(BaseModel):
    total_questions: int
    accuracy: float  # % of questions judged correct
    avg_similarity_no_context: float
    avg_similarity_with_context: float
    hallucination_rate: float  # % of out_of_context questions that hallucinated
    total_out_of_context_questions: int
    accuracy_by_category: dict[str, float]
    run_id: str = ""
    provider: str = ""
    model: str = ""
    judge_provider: str = ""
    judge_model: str = ""
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    cached_calls: int = 0


class ComparisonMetrics(BaseModel):
    test: bool = False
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
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def compute_metrics(
    scores: list[dict],
    *,
    run_id: str = "",
    provider: str = "",
    model: str = "",
    judge_provider: str = "",
    judge_model: str = "",
    usage: dict | None = None,
) -> MetricsSummary:
    total = len(scores)

    correct_count = sum(1 for s in scores if s["judge_verdict"]["is_correct"])
    accuracy = round(correct_count / total, 4) if total else 0.0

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

    ooc_scores = [s for s in scores if s["category"] == "out_of_context"]
    hallucinated_count = sum(1 for s in ooc_scores if s["hallucination"]["hallucinated"])
    hallucination_rate = round(hallucinated_count / len(ooc_scores), 4) if ooc_scores else 0.0

    categories = sorted(set(s["category"] for s in scores))
    accuracy_by_category = {}
    for cat in categories:
        cat_scores = [s for s in scores if s["category"] == cat]
        cat_correct = sum(1 for s in cat_scores if s["judge_verdict"]["is_correct"])
        accuracy_by_category[cat] = round(cat_correct / len(cat_scores), 4) if cat_scores else 0.0

    latencies = [float(s.get("latency_ms", 0.0) or 0.0) for s in scores if not s.get("cached", False)]
    usage_dict = usage or {}
    avg_latency = float(
        usage_dict.get(
            "avg_latency_ms",
            round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        )
    )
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
    cached_calls = int(usage_dict.get("cached_calls", 0))

    inferred_provider = provider or (scores[0].get("provider", "") if scores else "")
    inferred_model = model or (scores[0].get("model", "") if scores else "")
    inferred_judge_provider = judge_provider or (scores[0].get("judge_provider", "") if scores else "")
    inferred_judge_model = judge_model or (scores[0].get("judge_model", "") if scores else "")

    return MetricsSummary(
        total_questions=total,
        accuracy=accuracy,
        avg_similarity_no_context=avg_sim_no_ctx,
        avg_similarity_with_context=avg_sim_with_ctx,
        hallucination_rate=hallucination_rate,
        total_out_of_context_questions=len(ooc_scores),
        accuracy_by_category=accuracy_by_category,
        run_id=run_id or (f"{inferred_provider}/{inferred_model}" if inferred_model else ""),
        provider=inferred_provider,
        model=inferred_model,
        judge_provider=inferred_judge_provider,
        judge_model=inferred_judge_model,
        avg_latency_ms=avg_latency,
        p95_latency_ms=p95_latency,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_tokens=total_tokens,
        total_cost_usd=total_cost,
        cached_calls=cached_calls,
    )


def compute_comparison_metrics(multi_scores_payload: dict) -> ComparisonMetrics:
    """Compute per-model metrics across all candidates in a multi-model scoring run."""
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
        )
        models.append(summary)

    return ComparisonMetrics(
        test=bool(multi_scores_payload.get("test", False)),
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
        comparison = compute_comparison_metrics(multi_payload)
    else:
        scores = load_scores(test=test, data_dir=data_dir)
        single = compute_metrics(scores)
        comparison = ComparisonMetrics(
            test=test,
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
