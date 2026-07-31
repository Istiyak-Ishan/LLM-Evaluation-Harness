import asyncio
from dataclasses import dataclass

from llm_eval_harness.data.loader import load_qa_dataset
from llm_eval_harness.data.schema import QAPair
from llm_eval_harness.llm_clients.base import LLMResponse
from llm_eval_harness.llm_clients.gemini_client import GeminiClient
from llm_eval_harness.llm_clients.usage_tracker import UsageTracker
from llm_eval_harness.config.logging_config import logger

MAX_CONCURRENT_REQUESTS = 1
MIN_SECONDS_BETWEEN_REQUESTS = 5 # 60s / 5 requests-per-minute, +buffer


@dataclass
class QAResult:
    qa_pair: QAPair
    no_context_response: LLMResponse
    with_context_response: LLMResponse


async def _run_single(
    client: GeminiClient, qa: QAPair, semaphore: asyncio.Semaphore
) -> QAResult:
    async with semaphore:
        no_ctx = await client.aquery(qa.question)
        await asyncio.sleep(MIN_SECONDS_BETWEEN_REQUESTS)
        with_ctx = await client.aquery(qa.question, context=qa.context)
        await asyncio.sleep(MIN_SECONDS_BETWEEN_REQUESTS)
        return QAResult(qa_pair=qa, no_context_response=no_ctx, with_context_response=with_ctx)


async def run_batch(qa_pairs: list[QAPair]) -> tuple[list[QAResult], UsageTracker]:
    client = GeminiClient()
    tracker = UsageTracker()
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    tasks = [_run_single(client, qa, semaphore) for qa in qa_pairs]
    results: list[QAResult] = []

    for i, coro in enumerate(asyncio.as_completed(tasks), start=1):
        result = await coro
        tracker.record(result.no_context_response)
        tracker.record(result.with_context_response)
        results.append(result)
        logger.info(f"[{i}/{len(qa_pairs)}] Completed: {result.qa_pair.id}")

    return results, tracker


async def main():
    qa_pairs = load_qa_dataset()[:5]  # test with 5 first
    results, tracker = await run_batch(qa_pairs)
    tracker.log_summary()
    logger.info(f"Batch complete: {len(results)} QA pairs processed")


if __name__ == "__main__":
    asyncio.run(main())