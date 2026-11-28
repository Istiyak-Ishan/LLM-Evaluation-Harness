import asyncio
from typing import Any

from pydantic import BaseModel

from llm_eval_harness.cache.disk_cache import DiskResponseCache
from llm_eval_harness.data.schema import QAPair
from llm_eval_harness.providers.base import BaseLLMProvider, LLMResponse
from llm_eval_harness.query_engine.batch_runner import generate_with_cache


class JudgeVerdict(BaseModel):
    is_correct: bool
    reasoning: str


JUDGE_PROMPT_TEMPLATE = """You are grading an AI model's answer to a question.

Question: {question}
Ground truth answer: {ground_truth}
Model's actual answer: {model_answer}

Judge whether the model's answer is factually correct and matches the ground truth in meaning (it does not need to be word-for-word identical).

Respond in EXACTLY this format, nothing else:
VERDICT: CORRECT or INCORRECT
REASON: <one short sentence>
"""


def _parse_judge_response(raw_text: str) -> JudgeVerdict:
    lines = raw_text.strip().splitlines()
    verdict_line = next((l for l in lines if l.upper().startswith("VERDICT:")), "")
    reason_line = next((l for l in lines if l.upper().startswith("REASON:")), "")

    is_correct = "CORRECT" in verdict_line.upper() and "INCORRECT" not in verdict_line.upper()
    reasoning = reason_line.split(":", 1)[1].strip() if ":" in reason_line else raw_text.strip()

    return JudgeVerdict(is_correct=is_correct, reasoning=reasoning)


async def judge_answer_detailed(
    client: Any,
    qa: QAPair,
    model_answer: str,
    *,
    semaphore: asyncio.Semaphore | None = None,
    cache: DiskResponseCache | None = None,
    rate_limiter: Any | None = None,
) -> tuple[JudgeVerdict, LLMResponse | None]:
    """Grade an answer and return both the verdict and raw provider response if available."""
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=qa.question,
        ground_truth=qa.ground_truth,
        model_answer=model_answer,
    )
    if isinstance(client, BaseLLMProvider):
        response = await generate_with_cache(
            client,
            prompt,
            semaphore=semaphore,
            cache=cache,
            rate_limiter=rate_limiter,
        )
        return _parse_judge_response(response.text), response

    response = await client.aquery(prompt)
    llm_resp = response if isinstance(response, LLMResponse) else None
    return _parse_judge_response(response.text), llm_resp


async def judge_answer(
    client: Any,
    qa: QAPair,
    model_answer: str,
    *,
    semaphore: asyncio.Semaphore | None = None,
    cache: DiskResponseCache | None = None,
    rate_limiter: Any | None = None,
) -> JudgeVerdict:
    """Grade an answer using either a v2 BaseLLMProvider or a legacy client."""
    verdict, _ = await judge_answer_detailed(
        client,
        qa,
        model_answer,
        semaphore=semaphore,
        cache=cache,
        rate_limiter=rate_limiter,
    )
    return verdict
