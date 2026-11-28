from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from typer.testing import CliRunner

from llm_eval_harness.cli.main import app
from llm_eval_harness.config.exceptions import ConfigError, ProviderAuthError, ProviderError
from llm_eval_harness.config.harness_config import (
    ExecutionConfig,
    ModelConfig,
    apply_cli_overrides,
    load_harness_config,
)
from llm_eval_harness.data.generate_dataset import RAW_DATA
from llm_eval_harness.data.schema import QADataset
from llm_eval_harness.llm_clients.gemini_client import GeminiClient
from llm_eval_harness.providers.http_client import resolve_api_key
from llm_eval_harness.providers.openai_compatible import OpenAICompatibleProvider
from llm_eval_harness.providers.pricing import estimate_cost_usd
from llm_eval_harness.query_engine.batch_runner import _AsyncRateLimiter, run_batch


def test_resolve_api_key_rejects_missing_and_placeholder(monkeypatch):
    monkeypatch.delenv("MISSING_TEST_KEY", raising=False)
    with pytest.raises(ProviderAuthError):
        resolve_api_key(None, "MISSING_TEST_KEY", "TestProvider")

    monkeypatch.setenv("PLACEHOLDER_KEY", "your_api_key_here")
    with pytest.raises(ProviderAuthError):
        resolve_api_key(None, "PLACEHOLDER_KEY", "TestProvider")

    assert resolve_api_key("real-secret", "MISSING_TEST_KEY", "TestProvider") == "real-secret"


@pytest.mark.asyncio
async def test_http_provider_timeout_connect_error_400_and_invalid_json():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    p_timeout = OpenAICompatibleProvider(
        model="gpt-4o-mini",
        api_key="k",
        max_retries=1,
        retry_base_delay=0.01,
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(ProviderError):
        await p_timeout.generate("hi")

    def bad_req_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad payload")

    p_400 = OpenAICompatibleProvider(
        model="gpt-4o-mini",
        api_key="k",
        max_retries=3,
        transport=httpx.MockTransport(bad_req_handler),
    )
    with pytest.raises(ProviderError):
        await p_400.generate("hi")

    def non_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>oops</html>")

    p_non_json = OpenAICompatibleProvider(
        model="gpt-4o-mini",
        api_key="k",
        max_retries=0,
        transport=httpx.MockTransport(non_json_handler),
    )
    with pytest.raises(ProviderError):
        await p_non_json.generate("hi")

    def empty_choices_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": [{"type": "text", "text": "block"}]}}]},
        )

    p_blocks = OpenAICompatibleProvider(
        model="gpt-4o-mini",
        api_key="k",
        transport=httpx.MockTransport(empty_choices_handler),
    )
    block_res = await p_blocks.generate("hi")
    assert block_res.text == "block"


def test_pricing_openrouter_prefix_and_unknown_model():
    prefixed = estimate_cost_usd("openrouter", "openai/gpt-4o-mini", 1_000_000, 0)
    assert prefixed == pytest.approx(0.15)
    versioned = estimate_cost_usd("openai", "gpt-4o-mini-2025-01", 1_000_000, 0)
    assert versioned == pytest.approx(0.15)
    assert estimate_cost_usd("openai", "unknown-model-xyz", 1000, 1000) == 0.0


def test_harness_config_edge_cases(tmp_path):
    with pytest.raises(ConfigError):
        load_harness_config(tmp_path / "does_not_exist.yaml")

    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    default_cfg = load_harness_config(empty_file)
    assert len(default_cfg.candidates) == 1

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("candidates: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_harness_config(bad_yaml)

    legacy_yaml = tmp_path / "legacy.yaml"
    legacy_yaml.write_text("provider: mock\nmodel: mock-legacy\n", encoding="utf-8")
    legacy_cfg = load_harness_config(legacy_yaml)
    assert legacy_cfg.candidates[0].provider == "mock"
    assert legacy_cfg.candidates[0].model == "mock-legacy"

    empty_cands = tmp_path / "empty_cands.yaml"
    empty_cands.write_text("candidates: []\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_harness_config(empty_cands)

    overridden = apply_cli_overrides(
        legacy_cfg,
        judge_provider="openai",
        judge_model="gpt-4o-mini",
    )
    assert overridden.judge is not None
    assert overridden.judge.provider == "openai"
    assert overridden.judge.model == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_legacy_gemini_client_and_single_run_batch(tmp_path):
    from llm_eval_harness.providers.base import LLMResponse

    client = GeminiClient(model="gemini-flash-lite-latest")
    client._provider.aquery = AsyncMock(  # type: ignore[method-assign]
        return_value=LLMResponse(text="Paris", model="gemini-flash-lite-latest", provider="gemini")
    )
    res = await client.aquery("Capital of France?")
    assert res.text == "Paris"

    limiter = _AsyncRateLimiter(requests_per_minute=6000.0)
    await limiter.wait()
    await limiter.wait()

    qa_pairs = QADataset(qa_pairs=RAW_DATA[:2]).qa_pairs
    cfg = ExecutionConfig(use_cache=True, cache_dir=str(tmp_path / "cache"))
    results, tracker = await run_batch(
        qa_pairs,
        model_config=ModelConfig(provider="mock", model="mock-v1"),
        execution=cfg,
    )
    assert len(results) == 2
    assert tracker.total_calls == 4


def test_cli_individual_subcommands_end_to_end(tmp_path, monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    v2_path = repo_root / "data" / "eval_v2.jsonl"
    mock_yaml = repo_root / "configs" / "mock.yaml"

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    assert (
        runner.invoke(
            app,
            ["query", "--test", "--dataset", str(v2_path), "--config", str(mock_yaml)],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            ["score", "--test", "--dataset", str(v2_path), "--config", str(mock_yaml)],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            ["metrics", "--test", "--config", str(mock_yaml), "--bootstrap-resamples", "50"],
        ).exit_code
        == 0
    )
    res_rep = runner.invoke(app, ["report", "--test"])
    assert res_rep.exit_code == 0
    assert (tmp_path / "reports" / "evaluation_report_test.md").exists()
    assert (tmp_path / "reports" / "evaluation_report_test.json").exists()
