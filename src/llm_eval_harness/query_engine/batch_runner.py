import argparse
import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path

from llm_eval_harness.cache.disk_cache import DiskResponseCache
from llm_eval_harness.config.harness_config import (
    ExecutionConfig,
    HarnessConfig,
    ModelConfig,
    load_harness_config,
)
from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.data.loader import load_qa_dataset
from llm_eval_harness.data.schema import QAPair
from llm_eval_harness.llm_clients.usage_tracker import UsageTracker
from llm_eval_harness.providers.base import (
    NO_CONTEXT_SYSTEM_PROMPT,
    WITH_CONTEXT_SYSTEM_PROMPT,
    BaseLLMProvider,
    LLMResponse,
)
from llm_eval_harness.providers.registry import ProviderRegistry


@dataclass
class QAResult:
    qa_pair: QAPair
    no_context_response: LLMResponse
    with_context_response: LLMResponse


class _AsyncRateLimiter:
    """Optional RPM pacing across concurrent tasks."""

    def __init__(self, requests_per_minute: float | None) -> None:
        self._min_interval = (60.0 / requests_per_minute) if requests_per_minute else 0.0
        self._lock = asyncio.Lock()
        self._last_call_at = 0.0

    async def wait(self) -> None:
        if self._min_interval <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call_at
            if self._last_call_at > 0 and elapsed < self._min_interval:
                await asyncio.sleep(self._min_interval - elapsed)
            self._last_call_at = time.monotonic()


async def generate_with_cache(
    provider: BaseLLMProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    semaphore: asyncio.Semaphore | None = None,
    cache: DiskResponseCache | None = None,
    rate_limiter: _AsyncRateLimiter | None = None,
) -> LLMResponse:
    """Execute a provider call with optional disk cache lookup, bounded concurrency, and RPM pacing."""
    if cache is not None:
        cached = cache.get(
            provider=provider.provider_name,
            model=provider.model,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=provider.temperature,
            max_tokens=provider.max_tokens,
        )
        if cached is not None:
            return cached

    async def _invoke() -> LLMResponse:
        if rate_limiter is not None:
            await rate_limiter.wait()
        return await provider.generate(prompt, system_prompt=system_prompt)

    if semaphore is not None:
        async with semaphore:
            response = await _invoke()
    else:
        response = await _invoke()

    if cache is not None:
        cache.set(
            provider=provider.provider_name,
            model=provider.model,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=provider.temperature,
            max_tokens=provider.max_tokens,
            response=response,
        )
    return response


async def _query_qa_pair(
    provider: BaseLLMProvider,
    qa: QAPair,
    *,
    semaphore: asyncio.Semaphore,
    cache: DiskResponseCache | None,
    rate_limiter: _AsyncRateLimiter,
) -> QAResult:
    no_ctx_prompt = qa.question
    with_ctx_prompt = f"Context:\n{qa.context}\n\nQuestion:\n{qa.question}"

    no_ctx, with_ctx = await asyncio.gather(
        generate_with_cache(
            provider,
            no_ctx_prompt,
            system_prompt=NO_CONTEXT_SYSTEM_PROMPT,
            semaphore=semaphore,
            cache=cache,
            rate_limiter=rate_limiter,
        ),
        generate_with_cache(
            provider,
            with_ctx_prompt,
            system_prompt=WITH_CONTEXT_SYSTEM_PROMPT,
            semaphore=semaphore,
            cache=cache,
            rate_limiter=rate_limiter,
        ),
    )
    return QAResult(
        qa_pair=qa,
        no_context_response=no_ctx,
        with_context_response=with_ctx,
    )


async def run_batch_for_provider(
    provider: BaseLLMProvider,
    qa_pairs: list[QAPair],
    execution: ExecutionConfig,
    *,
    cache: DiskResponseCache | None = None,
) -> tuple[list[QAResult], UsageTracker]:
    """Run all QA pairs for a single provider with bounded async concurrency."""
    tracker = UsageTracker()
    semaphore = asyncio.Semaphore(execution.max_concurrency)
    rate_limiter = _AsyncRateLimiter(execution.requests_per_minute)

    tasks = [
        _query_qa_pair(
            provider,
            qa,
            semaphore=semaphore,
            cache=cache,
            rate_limiter=rate_limiter,
        )
        for qa in qa_pairs
    ]
    raw_results = await asyncio.gather(*tasks)
    results = list(raw_results)

    for res in results:
        tracker.record(res.no_context_response)
        tracker.record(res.with_context_response)

    return results, tracker


async def run_batch(
    qa_pairs: list[QAPair],
    *,
    model_config: ModelConfig | None = None,
    execution: ExecutionConfig | None = None,
    provider: BaseLLMProvider | None = None,
    cache: DiskResponseCache | None = None,
) -> tuple[list[QAResult], UsageTracker]:
    """Run a single-model evaluation batch (preserved helper signature)."""
    exec_cfg = execution or ExecutionConfig()
    if provider is None:
        cfg = model_config or load_harness_config().candidates[0]
        provider = ProviderRegistry.create(cfg, execution=exec_cfg)

    own_cache = cache is None and exec_cfg.use_cache
    active_cache = DiskResponseCache(exec_cfg.cache_dir) if own_cache else cache
    try:
        return await run_batch_for_provider(
            provider,
            qa_pairs,
            exec_cfg,
            cache=active_cache,
        )
    finally:
        if own_cache and active_cache is not None:
            active_cache.close()


def _serialize_qa_results(results: list[QAResult]) -> list[dict]:
    return [
        {
            "qa_id": r.qa_pair.id,
            "question": r.qa_pair.question,
            "context": r.qa_pair.context,
            "reference_answer": r.qa_pair.reference_answer,
            "answerable": r.qa_pair.answerable,
            "language": r.qa_pair.language,
            "difficulty": r.qa_pair.difficulty,
            "category": r.qa_pair.category.value
            if hasattr(r.qa_pair.category, "value")
            else str(r.qa_pair.category),
            "no_context_response": r.no_context_response.model_dump(),
            "with_context_response": r.with_context_response.model_dump(),
        }
        for r in results
    ]


async def run_multi_batch(
    qa_pairs: list[QAPair],
    config: HarnessConfig,
    *,
    test: bool = False,
    data_dir: str | Path = "data",
    dataset_path: str | Path | None = None,
) -> dict:
    """Evaluate all configured candidate models and persist batch artifacts."""
    exec_cfg = config.execution
    cache = DiskResponseCache(exec_cfg.cache_dir) if exec_cfg.use_cache else None
    candidate_entries: list[dict] = []

    try:
        for idx, candidate in enumerate(config.candidates, start=1):
            provider = ProviderRegistry.create(candidate, execution=exec_cfg)
            logger.info(
                f"[{idx}/{len(config.candidates)}] Querying {candidate.run_id} "
                f"(concurrency={exec_cfg.max_concurrency}, cache={'on' if cache else 'off'})"
            )
            results, tracker = await run_batch_for_provider(
                provider,
                qa_pairs,
                exec_cfg,
                cache=cache,
            )
            tracker.log_summary(label=f"Query [{candidate.run_id}]")
            candidate_entries.append(
                {
                    "run_id": candidate.run_id,
                    "slug": candidate.slug,
                    "provider": candidate.provider,
                    "model": candidate.model,
                    "usage": tracker.summary(),
                    "results": _serialize_qa_results(results),
                }
            )
    finally:
        if cache is not None:
            cache.close()

    processed_dir = Path(data_dir) / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    multi_path = processed_dir / (
        "multi_batch_results_test.json" if test else "multi_batch_results.json"
    )
    payload = {
        "test": test,
        "dataset_path": str(dataset_path) if dataset_path else "",
        "candidates": candidate_entries,
    }
    multi_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Multi-model batch results saved to {multi_path}")

    # Preserve backward-compatible single-model output path
    legacy_path = processed_dir / ("batch_results_test.json" if test else "batch_results.json")
    if candidate_entries:
        legacy_path.write_text(
            json.dumps(candidate_entries[0]["results"], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info(f"Primary batch results saved to {legacy_path}")

    return payload


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run on only the first 5 QA pairs instead of the full 50.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML harness config.")
    parser.add_argument("--no-cache", action="store_true", help="Disable disk response cache.")
    return parser.parse_args()


async def main():
    args = parse_args()
    config = load_harness_config(args.config)
    if args.no_cache:
        config.execution.use_cache = False

    qa_pairs = load_qa_dataset()
    if args.test:
        qa_pairs = qa_pairs[:5]
        logger.info(f"TEST MODE: running on {len(qa_pairs)} QA pairs")
    else:
        logger.info(f"FULL RUN: running on {len(qa_pairs)} QA pairs")

    await run_multi_batch(qa_pairs, config, test=args.test)


if __name__ == "__main__":
    asyncio.run(main())
