import json
from datetime import UTC, datetime
from pathlib import Path

from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.reporting.html_report import render_html_report


def _fmt_ci(ci: dict | None, *, as_pct: bool = True) -> str:
    if not ci:
        return "n/a"
    scale = 100.0 if as_pct else 1.0
    suffix = "%" if as_pct else ""
    mean = ci["mean"] * scale
    lo = ci["lower"] * scale
    hi = ci["upper"] * scale
    fmt = ".1f" if as_pct else ".3f"
    return f"{mean:{fmt}}{suffix} [{lo:{fmt}}, {hi:{fmt}}]"


def _render_slice_table(models: list[dict], slice_field: str, title: str) -> str:
    keys = sorted({k for m in models for k in (m.get(slice_field) or {})})
    if not keys:
        return ""
    header_models = " | ".join(m.get("run_id") or m.get("model") or "model" for m in models)
    sep_models = " | ".join("---" for _ in models)
    rows = []
    for key in keys:
        cells = []
        for m in models:
            sl = (m.get(slice_field) or {}).get(key)
            if sl:
                cells.append(
                    f"{sl['accuracy'] * 100:.1f}% acc / {sl['avg_grounding']:.2f} grd (n={sl['count']})"
                )
            else:
                cells.append("—")
        rows.append(f"| {key} | {' | '.join(cells)} |")
    return f"""## {title}

| Slice | {header_models} |
| --- | {sep_models} |
{chr(10).join(rows)}
"""


def _render_multi_model_report(comparison: dict) -> str:
    models = comparison.get("models", [])
    judge_provider = comparison.get("judge_provider") or "unknown"
    judge_model = comparison.get("judge_model") or "unknown"
    judge_tokens = int(comparison.get("judge_total_tokens", 0) or 0)
    judge_cost = float(comparison.get("judge_cost_usd", 0.0) or 0.0)
    total_questions = models[0]["total_questions"] if models else 0
    dataset_label = comparison.get("dataset_path") or "default"
    n_boot = comparison.get("bootstrap_resamples", 1000)

    comparison_rows = "\n".join(
        (
            f"| {m.get('run_id') or m.get('model') or 'default'} "
            f"| {m.get('provider') or 'unknown'} "
            f"| {_fmt_ci(m.get('confidence_intervals', {}).get('accuracy'))} "
            f"| {_fmt_ci(m.get('confidence_intervals', {}).get('grounding'), as_pct=False)} "
            f"| {_fmt_ci(m.get('confidence_intervals', {}).get('hallucination_rate'))} "
            f"| {_fmt_ci(m.get('confidence_intervals', {}).get('abstention_accuracy'))} "
            f"| {m.get('p50_latency_ms', 0.0):.1f} / {m.get('p95_latency_ms', 0.0):.1f} ms "
            f"| {m.get('total_tokens', 0):,} "
            f"| ${m.get('total_cost_usd', 0.0):.6f} |"
        )
        for m in models
    )

    abstention_rows = "\n".join(
        (
            f"| {m.get('run_id') or m.get('model') or 'default'} "
            f"| {m.get('total_answerable_questions', 0)} "
            f"| {m.get('total_unanswerable_questions', 0)} "
            f"| {m.get('correct_refusal_rate', 0.0) * 100:.1f}% ({m.get('correct_refusal_count', 0)}) "
            f"| {m.get('false_refusal_rate', 0.0) * 100:.1f}% ({m.get('false_refusal_count', 0)}) "
            f"| {m.get('hallucination_rate', 0.0) * 100:.1f}% ({m.get('hallucinated_unanswerable_count', 0)}) "
            f"| {m.get('balanced_abstention_accuracy', 0.0) * 100:.1f}% |"
        )
        for m in models
    )

    cat_table = _render_slice_table(models, "metrics_by_category", "Breakdown by Category")
    lang_table = _render_slice_table(models, "metrics_by_language", "Breakdown by Language")
    diff_table = _render_slice_table(models, "metrics_by_difficulty", "Breakdown by Difficulty")

    best_acc = max(models, key=lambda m: m["accuracy"]) if models else None
    lowest_halluc = min(models, key=lambda m: m["hallucination_rate"]) if models else None

    findings = []
    if best_acc:
        findings.append(
            f"- **Top accuracy:** `{best_acc.get('run_id') or best_acc.get('model')}` "
            f"achieved **{_fmt_ci(best_acc.get('confidence_intervals', {}).get('accuracy'))}**."
        )
    if lowest_halluc:
        findings.append(
            f"- **Lowest unanswerable hallucination rate:** "
            f"`{lowest_halluc.get('run_id') or lowest_halluc.get('model')}` "
            f"at **{lowest_halluc['hallucination_rate'] * 100:.1f}%** "
            f"(correct refusal rate: **{lowest_halluc.get('correct_refusal_rate', 0.0) * 100:.1f}%**, "
            f"false refusal rate: **{lowest_halluc.get('false_refusal_rate', 0.0) * 100:.1f}%**)."
        )
    for m in models:
        findings.append(
            f"- `{m.get('run_id') or m.get('model')}` semantic similarity: "
            f"**{m['avg_similarity_no_context']:.3f}** (no ctx) -> "
            f"**{m['avg_similarity_with_context']:.3f}** (with ctx); "
            f"latency p50/p95: **{m.get('p50_latency_ms', 0.0):.1f}/{m.get('p95_latency_ms', 0.0):.1f} ms**."
        )

    return f"""# LLM Evaluation Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M")}
**Dataset:** `{dataset_label}` ({total_questions} questions per model)
**Judge Model:** `{judge_provider}/{judge_model}` (tokens: {judge_tokens:,}, est. cost: ${judge_cost:.6f})
**Bootstrap CIs:** 95% CI ({n_boot} resamples, seed={comparison.get("bootstrap_seed", 42)})

## Model Comparison Summary

| Candidate | Provider | Accuracy (95% CI) | Grounding (95% CI) | Hallucination (95% CI) | Abstention Acc (95% CI) | Latency p50/p95 | Tokens | Est. Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
{comparison_rows}

## Abstention & Unanswerable Breakdown

| Candidate | Answerable | Unanswerable | Correct Refusal Rate | False Refusal Rate | Hallucinated (Unans.) | Balanced Abstention |
| --- | --- | --- | --- | --- | --- | --- |
{abstention_rows}

{cat_table}
{lang_table}
{diff_table}
## Key Findings

{chr(10).join(findings)}
"""


def _render_single_legacy_report(metrics: dict) -> str:
    wrapped = {
        "test": False,
        "dataset_path": "default",
        "bootstrap_resamples": 1000,
        "bootstrap_seed": 42,
        "judge_provider": metrics.get("judge_provider") or metrics.get("provider") or "gemini",
        "judge_model": metrics.get("judge_model")
        or metrics.get("model")
        or "gemini-flash-lite-latest",
        "judge_total_tokens": 0,
        "judge_cost_usd": 0.0,
        "models": [metrics],
    }
    return _render_multi_model_report(wrapped)


def generate_report(
    test: bool = False,
    *,
    reports_dir: str | Path = "reports",
    data_dir: str | Path = "data",
    html_report: bool = False,
) -> Path:
    reports_path = Path(reports_dir)
    processed_path = Path(data_dir) / "processed"
    comparison_path = reports_path / (
        "comparison_metrics_test.json" if test else "comparison_metrics.json"
    )
    metrics_path = reports_path / ("metrics_summary_test.json" if test else "metrics_summary.json")
    multi_scores_path = processed_path / ("multi_scores_test.json" if test else "multi_scores.json")

    md_output_path = reports_path / (
        "evaluation_report_test.md" if test else "evaluation_report.md"
    )
    json_output_path = reports_path / (
        "evaluation_report_test.json" if test else "evaluation_report.json"
    )

    if comparison_path.exists():
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        if len(comparison.get("models", [])) >= 1:
            report_md = _render_multi_model_report(comparison)
        else:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            comparison = {"models": [metrics]}
            report_md = _render_single_legacy_report(metrics)
    else:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        comparison = {"models": [metrics]}
        report_md = _render_single_legacy_report(metrics)

    item_evaluations: dict[str, list[dict]] = {}
    if multi_scores_path.exists():
        scores_payload = json.loads(multi_scores_path.read_text(encoding="utf-8"))
        for cand in scores_payload.get("candidates", []):
            key = cand.get("run_id") or cand.get("model") or "default"
            item_evaluations[key] = cand.get("scores", [])

    full_json_report = {
        "generated_at": datetime.now(UTC).isoformat(),
        **comparison,
        "item_evaluations": item_evaluations,
    }

    md_output_path.parent.mkdir(parents=True, exist_ok=True)
    md_output_path.write_text(report_md, encoding="utf-8")
    json_output_path.write_text(
        json.dumps(full_json_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(f"Reports saved to {md_output_path} and {json_output_path}")
    if html_report:
        html_output_path = render_html_report(json_output_path)
        logger.info(f"Self-contained HTML report saved to {html_output_path}")
    return md_output_path


if __name__ == "__main__":
    generate_report()
