import argparse
import asyncio
import json
from pathlib import Path
from dataclasses import dataclass

from llm_eval_harness.data.loader import load_qa_dataset
from llm_eval_harness.data.schema import QAPair
from llm_eval_harness.llm_clients.base import LLMResponse
from llm_eval_harness.llm_clients.gemini_client import GeminiClient
from llm_eval_harness.llm_clients.usage_tracker import UsageTracker
from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.query_engine.cache import load_cache, save_cache, get_cached, set_cached

MAX_CONCURRENT_REQUESTS = 1
MIN_SECONDS_BETWEEN_REQUESTS = 5  # 60s / 5 requests-per-minute, +buffer


@dataclass
class QAResult:
    qa_pair: QAPair
    no_context_response: LLMResponse
    with_context_response: LLMResponse

async def query_no_context(client: GeminiClient, qa: QAPair, cache: dict) -> LLMResponse:
    cached = get_cached(cache, qa.id, with_context=False)
    if cached is not None:
        logger.info(f"Cache HIT: {qa.id} (no context)")
        return LLMResponse(**cached)

    response = await client.aquery(qa.question)
    set_cached(cache, qa.id, with_context=False, response_dict=response.model_dump())
    await asyncio.sleep(MIN_SECONDS_BETWEEN_REQUESTS)
    return response


async def query_with_context(client: GeminiClient, qa: QAPair, cache: dict) -> LLMResponse:
    cached = get_cached(cache, qa.id, with_context=True)
    if cached is not None:
        logger.info(f"Cache HIT: {qa.id} (with context)")
        return LLMResponse(**cached)

    response = await client.aquery(qa.question, context=qa.context)
    set_cached(cache, qa.id, with_context=True, response_dict=response.model_dump())
    await asyncio.sleep(MIN_SECONDS_BETWEEN_REQUESTS)
    return response


async def _run_single(
    client: GeminiClient, qa: QAPair, semaphore: asyncio.Semaphore, cache: dict
) -> QAResult:
    async with semaphore:
        no_ctx = await query_no_context(client, qa, cache)
        with_ctx = await query_with_context(client, qa, cache)
        return QAResult(qa_pair=qa, no_context_response=no_ctx, with_context_response=with_ctx)


async def run_batch(qa_pairs: list[QAPair]) -> tuple[list[QAResult], UsageTracker]:
    client = GeminiClient()
    tracker = UsageTracker()
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    cache = load_cache()

    tasks = [_run_single(client, qa, semaphore, cache) for qa in qa_pairs]
    results: list[QAResult] = []

    for i, coro in enumerate(asyncio.as_completed(tasks), start=1):
        result = await coro
        tracker.record(result.no_context_response)
        tracker.record(result.with_context_response)
        results.append(result)
        save_cache(cache)
        logger.info(f"[{i}/{len(qa_pairs)}] Completed: {result.qa_pair.id}")

    return results, tracker


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run on only the first 5 QA pairs instead of the full 50.",
    )
    return parser.parse_args()


async def main():
    args = parse_args()
    qa_pairs = load_qa_dataset()
    if args.test:
        qa_pairs = qa_pairs[:5]
        logger.info(f"TEST MODE: running on {len(qa_pairs)} QA pairs")
    else:
        logger.info(f"FULL RUN: running on {len(qa_pairs)} QA pairs")

    results, tracker = await run_batch(qa_pairs)
    tracker.log_summary()
    logger.info(f"Batch complete: {len(results)} QA pairs processed")

    output_path = Path("data/processed/batch_results_test.json" if args.test else "data/processed/batch_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    serializable = [
        {
            "qa_id": r.qa_pair.id,
            "question": r.qa_pair.question,
            "context": r.qa_pair.context,
            "category": r.qa_pair.category,
            "no_context_response": r.no_context_response.model_dump(),
            "with_context_response": r.with_context_response.model_dump(),
        }
        for r in results
    ]
    output_path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())