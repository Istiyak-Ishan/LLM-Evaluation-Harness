import asyncio
from pathlib import Path

import typer

from llm_eval_harness.config.harness_config import (
    HarnessConfig,
    apply_cli_overrides,
    load_harness_config,
)
from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.config.settings import settings
from llm_eval_harness.data.generate_dataset import generate_dataset
from llm_eval_harness.data.loader import load_qa_dataset
from llm_eval_harness.metrics.calculator import run_metrics
from llm_eval_harness.providers.registry import ProviderRegistry
from llm_eval_harness.query_engine.batch_runner import run_multi_batch
from llm_eval_harness.reporting.report_generator import generate_report
from llm_eval_harness.scoring.scoring_runner import run_scoring

app = typer.Typer(
    help="LLM Evaluation Harness — multi-provider async evaluation, scoring, and reporting."
)


def _resolve_config(
    *,
    config_path: Path | None,
    provider: str | None,
    model: str | None,
    judge_provider: str | None,
    judge_model: str | None,
    use_cache: bool | None,
    max_concurrency: int | None,
) -> HarnessConfig:
    cfg = load_harness_config(config_path)
    return apply_cli_overrides(
        cfg,
        provider=provider,
        model=model,
        judge_provider=judge_provider,
        judge_model=judge_model,
        use_cache=use_cache,
        max_concurrency=max_concurrency,
    )


def _load_or_init_dataset(test: bool) -> list:
    dataset_path = Path(settings.qa_dataset_path)
    if not dataset_path.exists():
        logger.info(
            f"QA dataset not found at {dataset_path}; generating built-in 50-pair benchmark dataset."
        )
        generate_dataset()
    qa_pairs = load_qa_dataset()
    if test:
        qa_pairs = qa_pairs[:5]
        logger.info(f"TEST MODE: running on {len(qa_pairs)} QA pairs")
    else:
        logger.info(f"FULL RUN: running on {len(qa_pairs)} QA pairs")
    return qa_pairs


@app.command()
def providers() -> None:
    """List all registered LLM provider backends."""
    for name in ProviderRegistry.list_providers():
        typer.echo(name)


@app.command()
def query(
    test: bool = typer.Option(False, "--test", help="Run on only 5 QA pairs instead of 50."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    provider: str | None = typer.Option(None, "--provider", "-p", help="Override candidate provider."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override candidate model."),
    use_cache: bool | None = typer.Option(
        None,
        "--use-cache/--no-cache",
        help="Enable or disable disk-backed response cache.",
    ),
    max_concurrency: int | None = typer.Option(
        None, "--max-concurrency", min=1, help="Max concurrent async LLM requests."
    ),
) -> None:
    """Step 1: Query configured candidate model(s) (with and without context) for all QA pairs."""
    cfg = _resolve_config(
        config_path=config,
        provider=provider,
        model=model,
        judge_provider=None,
        judge_model=None,
        use_cache=use_cache,
        max_concurrency=max_concurrency,
    )
    qa_pairs = _load_or_init_dataset(test)
    asyncio.run(run_multi_batch(qa_pairs, cfg, test=test))


@app.command()
def score(
    test: bool = typer.Option(False, "--test", help="Score only the test batch (5 pairs) instead of the full 50."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    provider: str | None = typer.Option(None, "--provider", "-p", help="Override candidate provider."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override candidate model."),
    judge_provider: str | None = typer.Option(None, "--judge-provider", help="Override judge provider."),
    judge_model: str | None = typer.Option(None, "--judge-model", help="Override judge model."),
    use_cache: bool | None = typer.Option(
        None,
        "--use-cache/--no-cache",
        help="Enable or disable disk-backed response cache.",
    ),
    max_concurrency: int | None = typer.Option(
        None, "--max-concurrency", min=1, help="Max concurrent async judge requests."
    ),
) -> None:
    """Step 2: Score saved query results (similarity, judge, hallucination check)."""
    cfg = _resolve_config(
        config_path=config,
        provider=provider,
        model=model,
        judge_provider=judge_provider,
        judge_model=judge_model,
        use_cache=use_cache,
        max_concurrency=max_concurrency,
    )
    asyncio.run(run_scoring(test=test, config=cfg))


@app.command()
def metrics(
    test: bool = typer.Option(False, "--test", help="Compute metrics from the test scores instead of the full 50."),
) -> None:
    """Step 3: Compute accuracy, hallucination, latency, and cost metrics from scores."""
    comparison = run_metrics(test=test)
    logger.info(
        f"Metrics computed for {len(comparison.models)} model(s) -> reports/"
    )


@app.command()
def report(
    test: bool = typer.Option(False, "--test", help="Generate report from test metrics instead of the full 50."),
) -> None:
    """Step 4: Generate the final Markdown evaluation report."""
    output = generate_report(test=test)
    typer.echo(f"Report saved to {output}")


@app.command()
def run_all(
    test: bool = typer.Option(False, "--test", help="Run on only 5 QA pairs instead of 50."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    provider: str | None = typer.Option(None, "--provider", "-p", help="Override candidate provider."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override candidate model."),
    judge_provider: str | None = typer.Option(None, "--judge-provider", help="Override judge provider."),
    judge_model: str | None = typer.Option(None, "--judge-model", help="Override judge model."),
    use_cache: bool | None = typer.Option(
        None,
        "--use-cache/--no-cache",
        help="Enable or disable disk-backed response cache.",
    ),
    max_concurrency: int | None = typer.Option(
        None, "--max-concurrency", min=1, help="Max concurrent async LLM requests."
    ),
) -> None:
    """Run the full pipeline end-to-end: query -> score -> metrics -> report."""
    cfg = _resolve_config(
        config_path=config,
        provider=provider,
        model=model,
        judge_provider=judge_provider,
        judge_model=judge_model,
        use_cache=use_cache,
        max_concurrency=max_concurrency,
    )

    logger.info("=== STEP 1/4: Querying LLM(s) ===")
    qa_pairs = _load_or_init_dataset(test)
    asyncio.run(run_multi_batch(qa_pairs, cfg, test=test))

    logger.info("=== STEP 2/4: Scoring results ===")
    asyncio.run(run_scoring(test=test, config=cfg))

    logger.info("=== STEP 3/4: Computing metrics ===")
    run_metrics(test=test)

    logger.info("=== STEP 4/4: Generating report ===")
    output = generate_report(test=test)
    logger.info(f"Pipeline complete. See {output}")


if __name__ == "__main__":
    app()
