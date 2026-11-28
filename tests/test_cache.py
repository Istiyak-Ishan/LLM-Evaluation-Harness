import pytest

from llm_eval_harness.cache.disk_cache import DiskResponseCache
from llm_eval_harness.providers.base import BaseLLMProvider, LLMResponse
from llm_eval_harness.query_engine.batch_runner import generate_with_cache


class CountingProvider(BaseLLMProvider):
    provider_name = "counting"

    def __init__(self, model: str = "count-1", **kwargs) -> None:
        super().__init__(model=model, **kwargs)
        self.calls = 0

    async def _send(self, prompt, system_prompt=None, *, temperature, max_tokens):
        self.calls += 1
        return LLMResponse(
            text=f"answer-{self.calls}",
            model=self.model,
            provider=self.provider_name,
            prompt_tokens=10,
            completion_tokens=4,
            estimated_cost_usd=0.0005,
        )


def test_disk_cache_key_isolation(tmp_path):
    with DiskResponseCache(tmp_path / "cache") as cache:
        resp = LLMResponse(
            text="cached text",
            model="m1",
            provider="mock",
            prompt_tokens=10,
            completion_tokens=5,
            latency_ms=25.0,
            estimated_cost_usd=0.002,
        )
        cache.set(
            provider="mock",
            model="m1",
            prompt="hello",
            system_prompt="sys-a",
            temperature=0.0,
            response=resp,
        )

        hit = cache.get(
            provider="mock",
            model="m1",
            prompt="hello",
            system_prompt="sys-a",
            temperature=0.0,
        )
        assert hit is not None
        assert hit.text == "cached text"
        assert hit.cached is True
        assert hit.latency_ms == 0.0
        assert hit.estimated_cost_usd == 0.002

        # Different provider, model, system_prompt, or temperature must miss
        assert (
            cache.get(
                provider="openai",
                model="m1",
                prompt="hello",
                system_prompt="sys-a",
                temperature=0.0,
            )
            is None
        )
        assert (
            cache.get(
                provider="mock", model="m2", prompt="hello", system_prompt="sys-a", temperature=0.0
            )
            is None
        )
        assert (
            cache.get(
                provider="mock", model="m1", prompt="hello", system_prompt="sys-b", temperature=0.0
            )
            is None
        )
        assert (
            cache.get(
                provider="mock", model="m1", prompt="hello", system_prompt="sys-a", temperature=0.7
            )
            is None
        )
        assert cache.count() == 1

        cache.clear()
        assert cache.count() == 0


@pytest.mark.asyncio
async def test_generate_with_cache_hit_vs_bypass(tmp_path):
    provider = CountingProvider(model="count-1", temperature=0.0)
    with DiskResponseCache(tmp_path / "eval_cache") as cache:
        first = await generate_with_cache(provider, "Q1", system_prompt="S1", cache=cache)
        second = await generate_with_cache(provider, "Q1", system_prompt="S1", cache=cache)
        bypassed = await generate_with_cache(provider, "Q1", system_prompt="S1", cache=None)

    assert provider.calls == 2
    assert first.cached is False
    assert second.cached is True
    assert second.text == first.text
    assert bypassed.cached is False
    assert bypassed.text == "answer-2"
