import json
from datetime import datetime
from pathlib import Path

from llm_eval_harness.config.logging_config import logger


def _render_multi_model_report(comparison: dict) -> str:
    models = comparison.get("models", [])
    judge_provider = comparison.get("judge_provider") or "unknown"
    judge_model = comparison.get("judge_model") or "unknown"
    judge_tokens = int(comparison.get("judge_total_tokens", 0) or 0)
    judge_cost = float(comparison.get("judge_cost_usd", 0.0) or 0.0)
    total_questions = models[0]["total_questions"] if models else 0

    comparison_rows = "\n".join(
        (
            f"| {m.get('run_id') or m.get('model') or 'default'} "
            f"| {m.get('provider') or 'unknown'} "
            f"| {m['accuracy'] * 100:.1f}% "
            f"| {m['hallucination_rate'] * 100:.1f}% "
            f"| {m['avg_similarity_no_context']:.3f} -> {m['avg_similarity_with_context']:.3f} "
            f"| {m.get('avg_latency_ms', 0.0):.1f} ms "
            f"| {m.get('total_tokens', 0):,} "
            f"| ${m.get('total_cost_usd', 0.0):.6f} |"
        )
        for m in models
    )

    all_categories = sorted(
        {cat for m in models for cat in m.get("accuracy_by_category", {}).keys()}
    )
    header_models = " | ".join(m.get("run_id") or m.get("model") or "model" for m in models)
    sep_models = " | ".join("---" for _ in models)

    category_matrix_rows = []
    for cat in all_categories:
        vals = " | ".join(
            f"{m.get('accuracy_by_category', {}).get(cat, 0.0) * 100:.1f}%"
            for m in models
        )
        category_matrix_rows.append(f"| {cat.replace('_', ' ').title()} | {vals} |")
    category_matrix = "\n".join(category_matrix_rows)

    best_acc = max(models, key=lambda m: m["accuracy"]) if models else None
    lowest_halluc = min(models, key=lambda m: m["hallucination_rate"]) if models else None
    fastest = min(models, key=lambda m: m.get("avg_latency_ms", 0.0)) if models else None

    findings = []
    if best_acc:
        findings.append(
            f"- **Top accuracy:** `{best_acc.get('run_id') or best_acc.get('model')}` "
            f"achieved **{best_acc['accuracy'] * 100:.1f}%** accuracy."
        )
    if lowest_halluc:
        findings.append(
            f"- **Lowest hallucination rate:** `{lowest_halluc.get('run_id') or lowest_halluc.get('model')}` "
            f"at **{lowest_halluc['hallucination_rate'] * 100:.1f}%** across "
            f"{lowest_halluc['total_out_of_context_questions']} out-of-context checks."
        )
    if fastest and len(models) > 1:
        findings.append(
            f"- **Fastest average latency:** `{fastest.get('run_id') or fastest.get('model')}` "
            f"at **{fastest.get('avg_latency_ms', 0.0):.1f} ms**."
        )
    for m in models:
        findings.append(
            f"- `{m.get('run_id') or m.get('model')}` similarity shifted from "
            f"**{m['avg_similarity_no_context']:.3f}** (no context) to "
            f"**{m['avg_similarity_with_context']:.3f}** (with context); "
            f"cache hits: {m.get('cached_calls', 0)}."
        )
    findings_text = "\n".join(findings)

    return f"""# LLM Evaluation Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}
**Judge Model:** `{judge_provider}/{judge_model}` (tokens: {judge_tokens:,}, est. cost: ${judge_cost:.6f})
**Candidate Models Evaluated:** {len(models)}
**Questions Evaluated per Model:** {total_questions}

## Model Comparison Summary

| Candidate | Provider | Accuracy | Hallucination | Sim (No -> With Ctx) | Avg Latency | Tokens | Est. Cost |
|---|---|---|---|---|---|---|---|
{comparison_rows}

## Accuracy by Category

| Category | {header_models} |
| --- | {sep_models} |
{category_matrix}

## Key Findings

{findings_text}
"""


def _render_single_legacy_report(metrics: dict) -> str:
    category_rows = "\n".join(
        f"| {category.replace('_', ' ').title()} | {accuracy * 100:.1f}% |"
        for category, accuracy in metrics["accuracy_by_category"].items()
    )
    model_name = metrics.get("model") or "gemini-flash-lite-latest"
    provider_name = metrics.get("provider") or "gemini"
    judge_label = (
        f"{metrics['judge_provider']}/{metrics['judge_model']}"
        if metrics.get("judge_model")
        else f"{provider_name}/{model_name}"
    )

    return f"""# LLM Evaluation Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}
**Candidate:** `{provider_name}/{model_name}`
**Judge:** `{judge_label}`
**Total questions evaluated:** {metrics['total_questions']}

## Summary

| Metric | Value |
|---|---|
| Overall Accuracy | {metrics['accuracy'] * 100:.1f}% |
| Avg. Semantic Similarity (No Context) | {metrics['avg_similarity_no_context']:.3f} |
| Avg. Semantic Similarity (With Context) | {metrics['avg_similarity_with_context']:.3f} |
| Hallucination Rate | {metrics['hallucination_rate'] * 100:.1f}% |
| Out-of-Context Questions Tested | {metrics['total_out_of_context_questions']} |
| Avg. Latency | {metrics.get('avg_latency_ms', 0.0):.1f} ms |
| Total Tokens | {metrics.get('total_tokens', 0):,} |
| Estimated Cost | ${metrics.get('total_cost_usd', 0.0):.6f} |

## Accuracy by Category

| Category | Accuracy |
|---|---|
{category_rows}

## Key Findings

- Providing context improved average semantic similarity from **{metrics['avg_similarity_no_context']:.3f}** to **{metrics['avg_similarity_with_context']:.3f}**, confirming that grounding answers in context meaningfully improves response quality.
- The model showed a **{metrics['hallucination_rate'] * 100:.1f}%** hallucination rate on out-of-context trick questions.
- Review per-category accuracy above to identify the weakest reasoning areas.
"""


def generate_report(
    test: bool = False,
    *,
    reports_dir: str | Path = "reports",
) -> Path:
    reports_path = Path(reports_dir)
    comparison_path = reports_path / (
        "comparison_metrics_test.json" if test else "comparison_metrics.json"
    )
    metrics_path = reports_path / (
        "metrics_summary_test.json" if test else "metrics_summary.json"
    )
    report_output_path = reports_path / (
        "evaluation_report_test.md" if test else "evaluation_report.md"
    )

    if comparison_path.exists():
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        if len(comparison.get("models", [])) >= 1:
            report = _render_multi_model_report(comparison)
        else:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            report = _render_single_legacy_report(metrics)
    else:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        report = _render_single_legacy_report(metrics)

    report_output_path.parent.mkdir(parents=True, exist_ok=True)
    report_output_path.write_text(report, encoding="utf-8")
    logger.info(f"Report saved to {report_output_path}")
    return report_output_path


if __name__ == "__main__":
    generate_report()
