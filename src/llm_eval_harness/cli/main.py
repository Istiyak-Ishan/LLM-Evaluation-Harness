import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from llm_eval_harness.config.exceptions import DatasetError
from llm_eval_harness.config.harness_config import (
    HarnessConfig,
    apply_cli_overrides,
    load_harness_config,
)
from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.config.settings import settings
from llm_eval_harness.data.generate_dataset import generate_dataset
from llm_eval_harness.data.loader import load_qa_dataset, validate_qa_dataset
from llm_eval_harness.metrics.calculator import run_metrics
from llm_eval_harness.providers.registry import ProviderRegistry
from llm_eval_harness.query_engine.batch_runner import run_multi_batch
from llm_eval_harness.reporting.html_report import render_html_report
from llm_eval_harness.reporting.report_generator import generate_report
from llm_eval_harness.scoring.scoring_runner import run_scoring

app = typer.Typer(
    help="LLM Evaluation Harness — multi-provider async evaluation, scoring, and reporting."
)
console = Console()

TestOpt = Annotated[
    bool,
    typer.Option("--test", help="Run on only 5 QA pairs instead of full dataset."),
]
DatasetOpt = Annotated[
    Path | None,
    typer.Option("--dataset", "-d", help="Path to QA dataset (.json or .jsonl)."),
]
ConfigOpt = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Path to YAML config file."),
]
ProviderOpt = Annotated[
    str | None,
    typer.Option("--provider", "-p", help="Override candidate provider."),
]
ModelOpt = Annotated[
    str | None,
    typer.Option("--model", "-m", help="Override candidate model."),
]
JudgeProviderOpt = Annotated[
    str | None,
    typer.Option("--judge-provider", help="Override judge provider."),
]
JudgeModelOpt = Annotated[
    str | None,
    typer.Option("--judge-model", help="Override judge model."),
]
CacheOpt = Annotated[
    bool | None,
    typer.Option("--use-cache/--no-cache", help="Enable or disable disk-backed response cache."),
]
ConcurrencyOpt = Annotated[
    int | None,
    typer.Option("--max-concurrency", min=1, help="Max concurrent async LLM requests."),
]
BootstrapResamplesOpt = Annotated[
    int | None,
    typer.Option(
        "--bootstrap-resamples",
        min=10,
        help="Number of bootstrap resamples for 95% CIs.",
    ),
]
BootstrapSeedOpt = Annotated[
    int | None,
    typer.Option("--bootstrap-seed", help="Random seed for bootstrap resampling."),
]
HtmlReportOpt = Annotated[
    bool,
    typer.Option("--html-report/--no-html-report", help="Generate self-contained HTML report."),
]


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


def _load_or_init_dataset(test: bool, dataset: Path | None = None) -> tuple[list, Path]:
    dataset_path = dataset or Path(settings.qa_dataset_path)
    if dataset is None and not dataset_path.exists():
        logger.info(
            f"QA dataset not found at {dataset_path}; generating built-in 50-pair benchmark dataset."
        )
        generate_dataset()
    qa_pairs = load_qa_dataset(dataset_path)
    if test:
        qa_pairs = qa_pairs[:5]
        logger.info(f"TEST MODE: running on {len(qa_pairs)} QA pairs")
    else:
        logger.info(f"FULL RUN: running on {len(qa_pairs)} QA pairs")
    return qa_pairs, dataset_path


@app.command()
def providers() -> None:
    """List all registered LLM provider backends."""
    for name in ProviderRegistry.list_providers():
        typer.echo(name)


@app.command("validate-data")
def validate_data(
    path: Annotated[
        Path | None,
        typer.Argument(
            help="Path to dataset (.json or .jsonl). Defaults to configured QA dataset."
        ),
    ] = None,
    strict_v2: Annotated[
        bool | None,
        typer.Option(
            "--v2/--v1",
            help="Force strict v2 required-fields validation or legacy v1 validation.",
        ),
    ] = None,
) -> None:
    """Validate dataset schema, check for duplicate IDs, and print slice counts."""
    target = path or Path(settings.qa_dataset_path)
    try:
        _, report = validate_qa_dataset(target, strict_v2=strict_v2)
    except DatasetError as exc:
        typer.secho(f"Validation FAILED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.secho(
        f"Validation PASSED: {report.total_items} items ({report.format}) at {report.path} | 0 duplicate IDs",
        fg=typer.colors.GREEN,
    )

    for title, mapping in (
        ("Answerability", report.by_answerable),
        ("Languages", report.by_language),
        ("Difficulties", report.by_difficulty),
        ("Categories", report.by_category),
    ):
        table = Table(title=title, show_header=True, header_style="bold cyan")
        table.add_column("Slice", style="white")
        table.add_column("Count", justify="right", style="green")
        for key, count in mapping.items():
            table.add_row(key, str(count))
        console.print(table)


@app.command()
def query(
    test: TestOpt = False,
    dataset: DatasetOpt = None,
    config: ConfigOpt = None,
    provider: ProviderOpt = None,
    model: ModelOpt = None,
    use_cache: CacheOpt = None,
    max_concurrency: ConcurrencyOpt = None,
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
    qa_pairs, dataset_path = _load_or_init_dataset(test, dataset)
    asyncio.run(run_multi_batch(qa_pairs, cfg, test=test, dataset_path=dataset_path))


@app.command()
def score(
    test: TestOpt = False,
    dataset: DatasetOpt = None,
    config: ConfigOpt = None,
    provider: ProviderOpt = None,
    model: ModelOpt = None,
    judge_provider: JudgeProviderOpt = None,
    judge_model: JudgeModelOpt = None,
    use_cache: CacheOpt = None,
    max_concurrency: ConcurrencyOpt = None,
) -> None:
    """Step 2: Score saved query results (similarity, structured judge, hallucination & abstention)."""
    cfg = _resolve_config(
        config_path=config,
        provider=provider,
        model=model,
        judge_provider=judge_provider,
        judge_model=judge_model,
        use_cache=use_cache,
        max_concurrency=max_concurrency,
    )
    asyncio.run(run_scoring(test=test, config=cfg, qa_dataset_path=dataset))


@app.command()
def metrics(
    test: TestOpt = False,
    config: ConfigOpt = None,
    bootstrap_resamples: BootstrapResamplesOpt = None,
    bootstrap_seed: BootstrapSeedOpt = None,
) -> None:
    """Step 3: Compute overall & per-slice metrics, 95% bootstrap CIs, latency percentiles, and cost."""
    cfg = load_harness_config(config)
    resamples = bootstrap_resamples or cfg.execution.bootstrap_resamples
    seed = bootstrap_seed if bootstrap_seed is not None else cfg.execution.bootstrap_seed
    comparison = run_metrics(
        test=test,
        bootstrap_resamples=resamples,
        bootstrap_seed=seed,
    )
    logger.info(f"Metrics computed for {len(comparison.models)} model(s) -> reports/")


@app.command()
def report(
    test: TestOpt = False,
    html_report: HtmlReportOpt = False,
) -> None:
    """Step 4: Generate Markdown, JSON, and optional HTML evaluation reports."""
    output = generate_report(test=test, html_report=html_report)
    typer.echo(f"Report saved to {output}")


@app.command("render-report")
def render_report(
    run_json: Annotated[
        Path,
        typer.Argument(help="Path to an evaluation_report.json file."),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output HTML path (defaults to <run>.html)."),
    ] = None,
) -> None:
    """Render a standalone, self-contained HTML report from a saved JSON run file."""
    if not run_json.exists():
        typer.secho(f"Run JSON not found: {run_json}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    out_path = render_html_report(run_json, output_path=output)
    typer.secho(f"HTML report saved to {out_path}", fg=typer.colors.GREEN)


@app.command()
def run_all(
    test: TestOpt = False,
    dataset: DatasetOpt = None,
    config: ConfigOpt = None,
    provider: ProviderOpt = None,
    model: ModelOpt = None,
    judge_provider: JudgeProviderOpt = None,
    judge_model: JudgeModelOpt = None,
    use_cache: CacheOpt = None,
    max_concurrency: ConcurrencyOpt = None,
    bootstrap_resamples: BootstrapResamplesOpt = None,
    bootstrap_seed: BootstrapSeedOpt = None,
    html_report: HtmlReportOpt = False,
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
    qa_pairs, dataset_path = _load_or_init_dataset(test, dataset)
    asyncio.run(run_multi_batch(qa_pairs, cfg, test=test, dataset_path=dataset_path))

    logger.info("=== STEP 2/4: Scoring results ===")
    asyncio.run(run_scoring(test=test, config=cfg, qa_dataset_path=dataset_path))

    logger.info("=== STEP 3/4: Computing metrics ===")
    run_metrics(
        test=test,
        bootstrap_resamples=bootstrap_resamples or cfg.execution.bootstrap_resamples,
        bootstrap_seed=bootstrap_seed
        if bootstrap_seed is not None
        else cfg.execution.bootstrap_seed,
    )

    logger.info("=== STEP 4/4: Generating report ===")
    output = generate_report(test=test, html_report=html_report)
    logger.info(f"Pipeline complete. See {output}")


if __name__ == "__main__":
    app()
