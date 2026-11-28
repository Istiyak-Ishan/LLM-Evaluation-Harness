import json
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors as genai_errors

from llm_eval_harness.config.exceptions import ConfigError, LLMClientError, ProviderAuthError
from llm_eval_harness.config.harness_config import (
    ExecutionConfig,
    ModelConfig,
    apply_cli_overrides,
    load_harness_config,
)
from llm_eval_harness.providers import (
    AnthropicProvider,
    BaseLLMProvider,
    GeminiProvider,
    LLMResponse,
    MockProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderRegistry,
    estimate_cost_usd,
)


def test_llm_response_standard_fields_and_legacy_aliases():
    resp = LLMResponse(
        text="Paris",
        model="gpt-4o-mini",
        provider="openai",
        prompt_tokens=10,
        completion_tokens=2,
        latency_ms=42.5,
        estimated_cost_usd=0.0001,
        cached=False,
    )
    assert resp.input_tokens == 10
    assert resp.output_tokens == 2

    legacy = LLMResponse(text="Paris", model="gemini", input_tokens=7, output_tokens=3)
    assert legacy.prompt_tokens == 7
    assert legacy.completion_tokens == 3
    assert legacy.provider == "unknown"
    assert legacy.cached is False


def test_cost_estimation_and_overrides():
    cost = estimate_cost_usd("openai", "gpt-4o-mini", 1_000_000, 1_000_000)
    assert cost == pytest.approx(0.75)
    assert estimate_cost_usd("ollama", "llama3.2", 5000, 1000) == 0.0
    assert estimate_cost_usd("mock", "mock-default", 5000, 1000) == 0.0

    custom = estimate_cost_usd(
        "openai_compatible",
        "custom-model",
        500_000,
        250_000,
        input_rate_per_1m=2.0,
        output_rate_per_1m=4.0,
    )
    assert custom == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_openai_compatible_provider_success_and_groq_preset():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "llama-3.3-70b-versatile",
                "choices": [{"message": {"content": "330 meters"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(handler)
    provider = OpenAICompatibleProvider(
        model="llama-3.3-70b-versatile",
        provider_name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="test-groq-key",
        transport=transport,
    )
    res = await provider.generate("How tall?", system_prompt="Be concise.")
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["auth"] == "Bearer test-groq-key"
    assert captured["body"]["messages"][0]["role"] == "system"
    assert res.provider == "groq"
    assert res.text == "330 meters"
    assert res.prompt_tokens == 20
    assert res.completion_tokens == 5
    assert res.estimated_cost_usd > 0
    assert res.cached is False


@pytest.mark.asyncio
async def test_openai_compatible_retries_429_and_fails_fast_on_401():
    attempts = {"count": 0}

    def retry_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] < 3:
            return httpx.Response(429, headers={"Retry-After": "0.01"}, text="rate limit")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok after retry"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            },
        )

    provider = OpenAICompatibleProvider(
        model="gpt-4o-mini",
        api_key="test-key",
        max_retries=3,
        retry_base_delay=0.01,
        retry_max_delay=0.05,
        transport=httpx.MockTransport(retry_handler),
    )
    res = await provider.generate("hi")
    assert attempts["count"] == 3
    assert res.text == "ok after retry"

    auth_calls = {"count": 0}

    def auth_handler(request: httpx.Request) -> httpx.Response:
        auth_calls["count"] += 1
        return httpx.Response(401, text="invalid key")

    bad_provider = OpenAICompatibleProvider(
        model="gpt-4o-mini",
        api_key="bad-key",
        max_retries=4,
        transport=httpx.MockTransport(auth_handler),
    )
    with pytest.raises(ProviderAuthError):
        await bad_provider.generate("hi")
    assert auth_calls["count"] == 1


@pytest.mark.asyncio
async def test_anthropic_provider_messages_and_529_retry():
    attempts = {"count": 0}
    captured_headers: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        captured_headers.update(dict(request.headers))
        if attempts["count"] == 1:
            return httpx.Response(529, text="overloaded")
        return httpx.Response(
            200,
            json={
                "model": "claude-3-5-haiku-latest",
                "content": [{"type": "text", "text": "4 chambers"}],
                "usage": {"input_tokens": 15, "output_tokens": 4},
            },
        )

    provider = AnthropicProvider(
        model="claude-3-5-haiku-latest",
        api_key="anth-key",
        max_retries=2,
        retry_base_delay=0.01,
        transport=httpx.MockTransport(handler),
    )
    res = await provider.generate("Heart chambers?", system_prompt="Answer concisely.")
    assert attempts["count"] == 2
    assert captured_headers["x-api-key"] == "anth-key"
    assert captured_headers["anthropic-version"] == "2023-06-01"
    assert res.provider == "anthropic"
    assert res.text == "4 chambers"
    assert res.prompt_tokens == 15
    assert res.completion_tokens == 4
    assert res.estimated_cost_usd > 0


@pytest.mark.asyncio
async def test_ollama_provider_local_endpoint_zero_cost():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "message": {"role": "assistant", "content": "Paris"},
                "prompt_eval_count": 12,
                "eval_count": 2,
            },
        )

    provider = OllamaProvider(
        model="llama3.2",
        base_url="http://localhost:11434",
        transport=httpx.MockTransport(handler),
    )
    res = await provider.generate("Capital of France?")
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["stream"] is False
    assert res.provider == "ollama"
    assert res.text == "Paris"
    assert res.prompt_tokens == 12
    assert res.completion_tokens == 2
    assert res.estimated_cost_usd == 0.0


@pytest.mark.asyncio
async def test_gemini_provider_with_mocked_client_and_retries():
    calls = {"count": 0}

    class FakeModels:
        async def generate_content(self, model, contents, config):
            calls["count"] += 1
            if calls["count"] == 1:
                raise genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}})
            return SimpleNamespace(
                text="  1971  ",
                usage_metadata=SimpleNamespace(prompt_token_count=11, candidates_token_count=3),
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=FakeModels()))
    provider = GeminiProvider(
        model="gemini-flash-lite-latest",
        client=fake_client,
        max_retries=2,
        retry_base_delay=0.01,
    )
    res = await provider.aquery("Year?", context="Bangladesh gained independence in 1971.")
    assert calls["count"] == 2
    assert res.provider == "gemini"
    assert res.text == "1971"
    assert res.prompt_tokens == 11
    assert res.completion_tokens == 3


@pytest.mark.asyncio
async def test_mock_provider_modes_retries_and_timeout():
    faithful = MockProvider(
        model="mock-faithful", hallucination_mode="none", fail_first_n=1, retry_base_delay=0.01
    )
    refusal = await faithful.aquery(
        "What shoes was the runner wearing?",
        context="A runner completes a 10 km race in 50 minutes.",
    )
    assert faithful.call_count == 2
    assert "not stated in the context" in refusal.text.lower()

    hallucinator = MockProvider(model="mock-bad", hallucination_mode="always")
    fab = await hallucinator.aquery(
        "What shoes was the runner wearing?",
        context="A runner completes a 10 km race in 50 minutes.",
    )
    assert "not stated in the context" not in fab.text.lower()

    slow = MockProvider(
        model="mock-slow", latency_ms=200, timeout=0.03, max_retries=1, retry_base_delay=0.01
    )
    with pytest.raises(LLMClientError):
        await slow.generate("hello")


def test_registry_and_yaml_config_loading(tmp_path):
    cfg_file = tmp_path / "eval.yaml"
    cfg_file.write_text(
        """
execution:
  max_concurrency: 3
  timeout_seconds: 15
  use_cache: false
candidates:
  - name: groq-llama
    provider: groq
    model: llama-3.3-70b-versatile
  - name: local-qwen
    provider: ollama
    model: qwen2.5:7b
judge:
  provider: mock
  model: mock-judge
""",
        encoding="utf-8",
    )
    cfg = load_harness_config(cfg_file)
    assert cfg.execution.max_concurrency == 3
    assert cfg.execution.use_cache is False
    assert len(cfg.candidates) == 2

    groq_provider = ProviderRegistry.create(cfg.candidates[0], cfg.execution)
    assert isinstance(groq_provider, OpenAICompatibleProvider)
    assert groq_provider.provider_name == "groq"
    assert groq_provider.base_url == "https://api.groq.com/openai/v1"

    ollama_provider = ProviderRegistry.create(cfg.candidates[1], cfg.execution)
    assert isinstance(ollama_provider, OllamaProvider)

    overridden = apply_cli_overrides(cfg, provider="mock", use_cache=True, max_concurrency=8)
    assert len(overridden.candidates) == 1
    assert overridden.candidates[0].provider == "mock"
    assert overridden.execution.use_cache is True
    assert overridden.execution.max_concurrency == 8

    with pytest.raises(ConfigError):
        ProviderRegistry.create(ModelConfig(provider="does_not_exist", model="x"))


@pytest.mark.asyncio
async def test_custom_provider_registration():
    class CustomDummyProvider(BaseLLMProvider):
        provider_name = "custom_dummy"

        async def _send(self, prompt, system_prompt=None, *, temperature, max_tokens):
            return LLMResponse(text=f"echo:{prompt}", model=self.model, provider=self.provider_name)

    ProviderRegistry.register("custom_dummy", CustomDummyProvider)
    try:
        p = ProviderRegistry.create(
            ModelConfig(provider="custom_dummy", model="dummy-1"),
            ExecutionConfig(),
        )
        res = await p.generate("ping")
        assert res.text == "echo:ping"
        assert res.provider == "custom_dummy"
    finally:
        ProviderRegistry._registry.pop("custom_dummy", None)
