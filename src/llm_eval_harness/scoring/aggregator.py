import asyncio
from typing import Any

from pydantic import BaseModel

from llm_eval_harness.cache.disk_cache import DiskResponseCache
from llm_eval_harness.data.schema import QAPair
from llm_eval_harness.providers.base import LLMResponse
from llm_eval_harness.scoring.hallucination_detector import (
    HallucinationResult,
    detect_hallucination,
)
from llm_eval_harness.scoring.llm_judge import JudgeVerdict, judge_answer_detailed
from llm_eval_harness.scoring.semantic_similarity import compute_similarity


class QAScore(BaseModel):
    qa_id: str
    category: str
    semantic_similarity_no_context: float
    semantic_similarity_with_context: float
    judge_verdict: JudgeVerdict
    hallucination: HallucinationResult
    provider: str = ""
    model: str = ""
    judge_provider: str = ""
    judge_model: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cached: bool = False


async def score_qa_result(
    client: Any,
    qa: QAPair,
    no_context_answer: str,
    with_context_answer: str,
    *,
    no_context_meta: dict[str, Any] | None = None,
    with_context_meta: dict[str, Any] | None = None,
    semaphore: asyncio.Semaphore | None = None,
    cache: DiskResponseCache | None = None,
    rate_limiter: Any | None = None,
    judge_usage_hook: list[LLMResponse] | None = None,
) -> QAScore:
    sim_no_ctx = compute_similarity(qa.ground_truth, no_context_answer)
    sim_with_ctx = compute_similarity(qa.ground_truth, with_context_answer)

    verdict, judge_response = await judge_answer_detailed(
        client,
        qa,
        with_context_answer,
        semaphore=semaphore,
        cache=cache,
        rate_limiter=rate_limiter,
    )
    if judge_usage_hook is not None and judge_response is not None:
        judge_usage_hook.append(judge_response)

    category_val = qa.category.value if hasattr(qa.category, "value") else str(qa.category)
    hallucination = detect_hallucination(category_val, with_context_answer)

    no_meta = no_context_meta or {}
    with_meta = with_context_meta or {}
    prompt_tokens = int(no_meta.get("prompt_tokens", no_meta.get("input_tokens", 0)) or 0) + int(
        with_meta.get("prompt_tokens", with_meta.get("input_tokens", 0)) or 0
    )
    completion_tokens = int(
        no_meta.get("completion_tokens", no_meta.get("output_tokens", 0)) or 0
    ) + int(with_meta.get("completion_tokens", with_meta.get("output_tokens", 0)) or 0)
    estimated_cost = float(no_meta.get("estimated_cost_usd", 0.0) or 0.0) + float(
        with_meta.get("estimated_cost_usd", 0.0) or 0.0
    )
    latency_ms = float(with_meta.get("latency_ms", 0.0) or 0.0)
    cached = bool(no_meta.get("cached", False) and with_meta.get("cached", False))

    return QAScore(
        qa_id=qa.id,
        category=category_val,
        semantic_similarity_no_context=sim_no_ctx,
        semantic_similarity_with_context=sim_with_ctx,
        judge_verdict=verdict,
        hallucination=hallucination,
        provider=str(with_meta.get("provider", "") or ""),
        model=str(with_meta.get("model", "") or ""),
        judge_provider=judge_response.provider if judge_response else getattr(client, "provider_name", ""),
        judge_model=judge_response.model if judge_response else getattr(client, "model", ""),
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        estimated_cost_usd=round(estimated_cost, 8),
        cached=cached,
    )
