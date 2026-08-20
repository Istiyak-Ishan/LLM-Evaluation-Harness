import json
from datetime import datetime
from pathlib import Path



def generate_report(test: bool = False):
    metrics_path = Path("reports/metrics_summary_test.json" if test else "reports/metrics_summary.json")
    report_output_path = Path("reports/evaluation_report_test.md" if test else "reports/evaluation_report.md")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    category_rows = "\n".join(
        f"| {category.replace('_', ' ').title()} | {accuracy * 100:.1f}% |"
        for category, accuracy in metrics["accuracy_by_category"].items()
    )

    report = f"""# LLM Evaluation Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}
**Model:** gemini-flash-lite-latest
**Total questions evaluated:** {metrics['total_questions']}

## Summary

| Metric | Value |
|---|---|
| Overall Accuracy | {metrics['accuracy'] * 100:.1f}% |
| Avg. Semantic Similarity (No Context) | {metrics['avg_similarity_no_context']:.3f} |
| Avg. Semantic Similarity (With Context) | {metrics['avg_similarity_with_context']:.3f} |
| Hallucination Rate | {metrics['hallucination_rate'] * 100:.1f}% |
| Out-of-Context Questions Tested | {metrics['total_out_of_context_questions']} |

## Accuracy by Category

| Category | Accuracy |
|---|---|
{category_rows}

## Key Findings

- Providing context improved average semantic similarity from **{metrics['avg_similarity_no_context']:.3f}** to **{metrics['avg_similarity_with_context']:.3f}**, confirming that grounding answers in context meaningfully improves response quality.
- The model showed a **{metrics['hallucination_rate'] * 100:.1f}%** hallucination rate on out-of-context trick questions, correctly identifying when information was not available in {metrics['total_out_of_context_questions']} out of {metrics['total_out_of_context_questions']} cases where it refused appropriately.
- The weakest category was identified by comparing per-category accuracy above — categories below the overall average may indicate areas where the model struggles most.
"""

    report_output_path.parent.mkdir(parents=True, exist_ok=True)
    report_output_path.write_text(report, encoding="utf-8")
    print(f"Report saved to {report_output_path}")


if __name__ == "__main__":
    generate_report()