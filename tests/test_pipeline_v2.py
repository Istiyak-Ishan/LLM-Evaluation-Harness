import asyncio
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_eval_harness.cli.main import app
from llm_eval_harness.config.harness_config import load_harness_config
from llm_eval_harness.data.generate_dataset import RAW_DATA
from llm_eval_harness.data.schema import QADataset
from llm_eval_harness.metrics.calculator import run_metrics
from llm_eval_harness.providers.base import BaseLLMProvider, LLMResponse
from llm_eval_harness.query_engine.batch_runner import run_batch_for_provider, run_multi_batch
from llm_eval_harness.reporting.report_generator import generate_report
from llm_eval_harness.scoring.scoring_runner import run_scoring


class ConcurrencyTrackingProvider(BaseLLMProvider):
    provider_name = "tracker"

    def __init__(self, model: str = "tracker-1", **kwargs) -> None:
        super().__init__(model=model, **kwargs)
        self.active = 0
        self.max_seen = 0

    async def _send(self, prompt, system_prompt=None, *, temperature, max_tokens):
        self.active += 1
        self.max_seen = max(self.max_seen, self.active)
        await asyncio.sleep(0.02)
        self.active -= 1
        return LLMResponse(
            text="Not stated in the context.",
            model=self.model,
            provider=self.provider_name,
            prompt_tokens=5,
            completion_tokens=5,
        )


@pytest.mark.asyncio
async def test_bounded_concurrency_respects_semaphore(tmp_path):
    cfg = load_harness_config("configs/mock.yaml")
    cfg.execution.max_concurrency = 2
    provider = ConcurrencyTrackingProvider()
    qa_pairs = QADataset(qa_pairs=RAW_DATA[:6]).qa_pairs

    results, tracker = await run_batch_for_provider(provider, qa_pairs, cfg.execution, cache=None)
    assert len(results) == 6
    assert provider.max_seen <= 2
    assert tracker.total_calls == 12


@pytest.mark.asyncio
async def test_end_to_end_multi_model_pipeline_with_separate_judge(tmp_path):
    dataset_file = tmp_path / "qa_pairs.json"
    # Include both factual and out_of_context pairs to verify accuracy + hallucination diff
    subset = RAW_DATA[:3] + RAW_DATA[40:43]
    dataset_file.write_text(QADataset(qa_pairs=subset).model_dump_json(indent=2), encoding="utf-8")
    qa_pairs = QADataset(qa_pairs=subset).qa_pairs

    cfg = load_harness_config("configs/mock.yaml")
    cfg.execution.cache_dir = str(tmp_path / "cache")

    data_dir = tmp_path / "data"
    reports_dir = tmp_path / "reports"

    batch_payload = await run_multi_batch(qa_pairs, cfg, test=True, data_dir=data_dir)
    assert len(batch_payload["candidates"]) == 2

    scores_payload = await run_scoring(
        test=True,
        config=cfg,
        data_dir=data_dir,
        qa_dataset_path=dataset_file,
    )
    assert scores_payload["judge"]["model"] == "mock-judge-v1"
    assert len(scores_payload["candidates"]) == 2

    comparison = run_metrics(test=True, data_dir=data_dir, reports_dir=reports_dir)
    assert len(comparison.models) == 2
    faithful, hallucinator = comparison.models[0], comparison.models[1]
    assert faithful.hallucination_rate == 0.0
    assert hallucinator.hallucination_rate == 1.0
    assert faithful.accuracy > hallucinator.accuracy

    report_path = generate_report(test=True, reports_dir=reports_dir)
    report_text = report_path.read_text(encoding="utf-8")
    assert "Model Comparison Summary" in report_text
    assert "mock-faithful" in report_text
    assert "mock-hallucinator" in report_text
    assert "mock/mock-judge-v1" in report_text


def test_cli_providers_and_mock_run_all(tmp_path, monkeypatch):
    runner = CliRunner()
    res_providers = runner.invoke(app, ["providers"])
    assert res_providers.exit_code == 0
    for expected in ("anthropic", "gemini", "groq", "mock", "ollama", "openai", "openrouter"):
        assert expected in res_providers.stdout

    # Run CLI run-all in an isolated working directory with zero API keys
    monkeypatch.chdir(tmp_path)
    for key in (
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    mock_yaml = Path(__file__).resolve().parents[1] / "configs" / "mock.yaml"
    res = runner.invoke(app, ["run-all", "--test", "--config", str(mock_yaml)])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "reports" / "evaluation_report_test.md").exists()
    assert (tmp_path / "reports" / "comparison_metrics_test.json").exists()
    assert (tmp_path / ".cache" / "eval_cache" / "responses.db").exists()

    # Verify --provider mock --no-cache also runs cleanly without creating a cache DB
    no_cache_dir = tmp_path / "nocache"
    no_cache_dir.mkdir()
    monkeypatch.chdir(no_cache_dir)
    res_nc = runner.invoke(app, ["run-all", "--test", "--provider", "mock", "--no-cache"])
    assert res_nc.exit_code == 0, res_nc.output
    assert (no_cache_dir / "reports" / "evaluation_report_test.md").exists()
    assert not (no_cache_dir / ".cache" / "eval_cache" / "responses.db").exists()
