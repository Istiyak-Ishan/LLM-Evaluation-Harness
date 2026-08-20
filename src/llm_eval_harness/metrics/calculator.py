import json
from pathlib import Path

from pydantic import BaseModel

SCORES_PATH = Path("data/processed/scores.json")


class MetricsSummary(BaseModel):
    total_questions: int
    accuracy: float  # % of questions judged correct
    avg_similarity_no_context: float
    avg_similarity_with_context: float
    hallucination_rate: float  # % of out_of_context questions that hallucinated
    total_out_of_context_questions: int
    accuracy_by_category: dict[str, float]


def load_scores(test: bool = False) -> list[dict]:
    path = Path("data/processed/scores_test.json" if test else "data/processed/scores.json")
    return json.loads(path.read_text(encoding="utf-8"))


def compute_metrics(scores: list[dict]) -> MetricsSummary:
    total = len(scores)

    correct_count = sum(1 for s in scores if s["judge_verdict"]["is_correct"])
    accuracy = round(correct_count / total, 4) if total else 0.0

    avg_sim_no_ctx = round(sum(s["semantic_similarity_no_context"] for s in scores) / total, 4) if total else 0.0
    avg_sim_with_ctx = round(sum(s["semantic_similarity_with_context"] for s in scores) / total, 4) if total else 0.0

    ooc_scores = [s for s in scores if s["category"] == "out_of_context"]
    hallucinated_count = sum(1 for s in ooc_scores if s["hallucination"]["hallucinated"])
    hallucination_rate = round(hallucinated_count / len(ooc_scores), 4) if ooc_scores else 0.0

    categories = sorted(set(s["category"] for s in scores))
    accuracy_by_category = {}
    for cat in categories:
        cat_scores = [s for s in scores if s["category"] == cat]
        cat_correct = sum(1 for s in cat_scores if s["judge_verdict"]["is_correct"])
        accuracy_by_category[cat] = round(cat_correct / len(cat_scores), 4) if cat_scores else 0.0

    return MetricsSummary(
        total_questions=total,
        accuracy=accuracy,
        avg_similarity_no_context=avg_sim_no_ctx,
        avg_similarity_with_context=avg_sim_with_ctx,
        hallucination_rate=hallucination_rate,
        total_out_of_context_questions=len(ooc_scores),
        accuracy_by_category=accuracy_by_category,
    )


METRICS_OUTPUT_PATH = Path("reports/metrics_summary.json")


if __name__ == "__main__":
    scores = load_scores()
    metrics = compute_metrics(scores)

    METRICS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUTPUT_PATH.write_text(metrics.model_dump_json(indent=2), encoding="utf-8")

    print(metrics.model_dump_json(indent=2))
    print(f"\nSaved to {METRICS_OUTPUT_PATH}")