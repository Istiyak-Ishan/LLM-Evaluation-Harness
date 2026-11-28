import asyncio
from typing import Any

from pydantic import BaseModel

from llm_eval_harness.cache.disk_cache import DiskResponseCache
from llm_eval_harness.data.schema import QAPair
from llm_eval_harness.providers.base import BaseLLMProvider, LLMResponse
from llm_eval_harness.scoring.hallucination_detector import (
    AbstentionOutcome,
    HallucinationResult,
    classify_abstention,
    detect_hallucination,
    detect_hallucination_with_llm,
)
from llm_eval_harness.scoring.llm_judge import JudgeVerdict, judge_answer_detailed
from llm_eval_harness.scoring.semantic_similarity import compute_similarity


class QAScore(BaseModel):
    qa_id: str
    category: str
    language: str = "en"
    difficulty: str = "medium"
    answerable: bool = True
    question: str = ""
    context: str = ""
    reference_answer: str = ""
    no_context_answer: str = ""
    model_answer: str = ""
    semantic_similarity_no_context: float
    semantic_similarity_with_context: float
    judge_verdict: JudgeVerdict
    hallucination: HallucinationResult
    abstention_outcome: AbstentionOutcome = AbstentionOutcome.ANSWERED
    provider: str = ""
    model: str = ""
    judge_provider: str = ""
    judge_model: str = ""
    latency_ms: float = 0.0
    no_context_latency_ms: float = 0.0
    with_context_latency_ms: float = 0.0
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
    ref = qa.reference_answer or qa.ground_truth
    sim_no_ctx = compute_similarity(ref, no_context_answer)
    sim_with_ctx = compute_similarity(ref, with_context_answer)

    if isinstance(client, BaseLLMProvider):
        (verdict, judge_response), (hallucination, audit_response) = await asyncio.gather(
            judge_answer_detailed(
                client,
                qa,
                with_context_answer,
                semaphore=semaphore,
                cache=cache,
                rate_limiter=rate_limiter,
            ),
            detect_hallucination_with_llm(
                client,
                qa,
                with_context_answer,
                semaphore=semaphore,
                cache=cache,
                rate_limiter=rate_limiter,
            ),
        )
        if judge_usage_hook is not None:
            if judge_response is not None:
                judge_usage_hook.append(judge_response)
            if audit_response is not None:
                judge_usage_hook.append(audit_response)
    else:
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
        hallucination = detect_hallucination(
            qa.category,
            with_context_answer,
            answerable=qa.answerable,
        )

    abstained = bool(verdict.abstained or hallucination.abstained)
    outcome = classify_abstention(qa.answerable, abstained)
    if hallucination.abstention_outcome != outcome:
        hallucination = hallucination.model_copy(update={"abstention_outcome": outcome})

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
    no_ctx_lat = float(no_meta.get("latency_ms", 0.0) or 0.0)
    with_ctx_lat = float(with_meta.get("latency_ms", 0.0) or 0.0)
    cached = bool(no_meta.get("cached", False) and with_meta.get("cached", False))

    return QAScore(
        qa_id=qa.id,
        category=qa.category,
        language=qa.language,
        difficulty=qa.difficulty,
        answerable=qa.answerable,
        question=qa.question,
        context=qa.context,
        reference_answer=ref,
        no_context_answer=no_context_answer,
        model_answer=with_context_answer,
        semantic_similarity_no_context=sim_no_ctx,
        semantic_similarity_with_context=sim_with_ctx,
        judge_verdict=verdict,
        hallucination=hallucination,
        abstention_outcome=outcome,
        provider=str(with_meta.get("provider", "") or ""),
        model=str(with_meta.get("model", "") or ""),
        judge_provider=judge_response.provider
        if judge_response
        else getattr(client, "provider_name", ""),
        judge_model=judge_response.model if judge_response else getattr(client, "model", ""),
        latency_ms=with_ctx_lat,
        no_context_latency_ms=no_ctx_lat,
        with_context_latency_ms=with_ctx_lat,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        estimated_cost_usd=round(estimated_cost, 8),
        cached=cached,
    )
