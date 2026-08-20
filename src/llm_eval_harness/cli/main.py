import asyncio

import typer

from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.query_engine import batch_runner
from llm_eval_harness.scoring.scoring_runner import run_scoring
from llm_eval_harness.reporting.report_generator import generate_report
from llm_eval_harness.metrics.calculator import load_scores, compute_metrics, METRICS_OUTPUT_PATH

app = typer.Typer(help="LLM Evaluation Harness — query, score, and report on LLM answer quality.")


@app.command()
def query(test: bool = typer.Option(False, "--test", help="Run on only 5 QA pairs instead of 50.")):
    """Step 1: Query the LLM (with and without context) for all QA pairs."""
    import sys
    sys.argv = ["batch_runner"] + (["--test"] if test else [])
    asyncio.run(batch_runner.main())


@app.command()
def score(test: bool = typer.Option(False, "--test", help="Score only the test batch (5 pairs) instead of the full 50.")):
    """Step 2: Score all saved query results (similarity, judge, hallucination check)."""
    asyncio.run(run_scoring(test=test))


@app.command()
def metrics(test: bool = typer.Option(False, "--test", help="Compute metrics from the test scores instead of the full 50.")):
    """Step 3: Compute overall accuracy/hallucination metrics from scores."""
    from pathlib import Path
    scores = load_scores(test=test)
    result = compute_metrics(scores)
    output_path = Path("reports/metrics_summary_test.json" if test else "reports/metrics_summary.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    logger.info(f"Metrics saved to {output_path}")


@app.command()
def report(test: bool = typer.Option(False, "--test", help="Generate report from test metrics instead of the full 50.")):
    """Step 4: Generate the final Markdown evaluation report."""
    generate_report(test=test)


@app.command()
def run_all(test: bool = typer.Option(False, "--test", help="Run on only 5 QA pairs instead of 50.")):
    """Run the full pipeline end-to-end: query -> score -> metrics -> report."""
    logger.info("=== STEP 1/4: Querying LLM ===")
    query(test=test)

    logger.info("=== STEP 2/4: Scoring results ===")
    score(test=test)

    logger.info("=== STEP 3/4: Computing metrics ===")
    metrics(test=test)

    logger.info("=== STEP 4/4: Generating report ===")
    report(test=test)

    logger.info("Pipeline complete. See reports/evaluation_report.md")


if __name__ == "__main__":
    app()