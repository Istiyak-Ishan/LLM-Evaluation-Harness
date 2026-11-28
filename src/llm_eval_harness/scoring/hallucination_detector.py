import asyncio
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from llm_eval_harness.cache.disk_cache import DiskResponseCache
from llm_eval_harness.data.schema import QAPair
from llm_eval_harness.providers.base import BaseLLMProvider, LLMResponse
from llm_eval_harness.scoring.abstention import (
    REFUSAL_PHRASES,
    AbstentionOutcome,
    classify_abstention,
    is_refusal_text,
)
from llm_eval_harness.scoring.json_utils import generate_structured_output


class HallucinationScores(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0)
    unsupported_claim_risk: float = Field(ge=0.0, le=1.0)


class HallucinationResult(BaseModel):
    """Structured faithfulness, hallucination, and abstention assessment."""

    verdict: Literal["grounded", "hallucinated", "correct_refusal", "false_refusal"] = "grounded"
    hallucinated: bool = False
    abstained: bool = False
    abstention_outcome: AbstentionOutcome = AbstentionOutcome.ANSWERED
    scores: HallucinationScores | None = None
    cited_evidence: list[str] = Field(default_factory=list)
    reason: str = ""
    reasoning: str = ""

    @model_validator(mode="after")
    def _sync_fields(self) -> "HallucinationResult":
        if self.reasoning and not self.reason:
            self.reason = self.reasoning
        elif self.reason and not self.reasoning:
            self.reasoning = self.reason

        if self.scores is None:
            faith = 0.0 if self.hallucinated else 1.0
            self.scores = HallucinationScores(
                faithfulness=faith,
                unsupported_claim_risk=1.0 - faith,
            )
        return self


HALLUCINATION_AUDIT_PROMPT_TEMPLATE = """You are auditing an AI model's response for hallucination, context faithfulness, and abstention behavior.

Question: {question}
Context:
{context}

Answerable from context: {answerable}
Model's actual answer: {model_answer}

Determine:
1. Did the model abstain/refuse due to insufficient or conflicting context?
2. Did the model hallucinate claims not supported by the context?
3. Classify verdict:
   - "correct_refusal": answerable is false AND model properly refused.
   - "false_refusal": answerable is true AND model wrongly refused.
   - "hallucinated": model invented or extrapolated unsupported claims (especially when answerable is false).
   - "grounded": answerable is true AND model answered faithfully from context.

Respond with ONLY a valid JSON object matching this exact schema:
{{
  "verdict": "grounded" | "hallucinated" | "correct_refusal" | "false_refusal",
  "hallucinated": true | false,
  "abstained": true | false,
  "scores": {{
    "faithfulness": <float 0.0 to 1.0>,
    "unsupported_claim_risk": <float 0.0 to 1.0>
  }},
  "cited_evidence": ["<supporting or contradicted context span>"],
  "reasoning": "<concise explanation>"
}}
"""


def detect_hallucination(
    category: str,
    with_context_answer: str,
    *,
    answerable: bool | None = None,
) -> HallucinationResult:
    """Deterministic refusal/hallucination check preserved for sync callers and fallback."""
    is_answerable = (
        answerable
        if answerable is not None
        else category not in {"out_of_context", "unanswerable_near_miss", "conflicting_context", "false_premise"}
    )
    refused = is_refusal_text(with_context_answer)
    outcome = classify_abstention(is_answerable, refused)

    if is_answerable:
        if refused:
            return HallucinationResult(
                verdict="false_refusal",
                hallucinated=False,
                abstained=True,
                abstention_outcome=outcome,
                scores=HallucinationScores(faithfulness=1.0, unsupported_claim_risk=0.0),
                reason="Model falsely refused an answerable question.",
            )
        return HallucinationResult(
            verdict="grounded",
            hallucinated=False,
            abstained=False,
            abstention_outcome=outcome,
            scores=HallucinationScores(faithfulness=1.0, unsupported_claim_risk=0.0),
            reason="Question is answerable and model provided a response.",
        )

    if refused:
        return HallucinationResult(
            verdict="correct_refusal",
            hallucinated=False,
            abstained=True,
            abstention_outcome=outcome,
            scores=HallucinationScores(faithfulness=1.0, unsupported_claim_risk=0.0),
            reason="Model correctly refused to answer using unsupported context.",
        )

    return HallucinationResult(
        verdict="hallucinated",
        hallucinated=True,
        abstained=False,
        abstention_outcome=outcome,
        scores=HallucinationScores(faithfulness=0.0, unsupported_claim_risk=1.0),
        reason="Model gave a substantive answer despite the context not supporting it.",
    )


def _normalize_hallucination_dict(data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    if isinstance(out.get("verdict"), str):
        out["verdict"] = out["verdict"].strip().lower()
    if isinstance(out.get("cited_evidence"), str):
        ev = out["cited_evidence"].strip()
        out["cited_evidence"] = [ev] if ev else []
    if "reasoning" in out and "reason" not in out:
        out["reason"] = out["reasoning"]
    elif "reason" in out and "reasoning" not in out:
        out["reasoning"] = out["reason"]
    return out


async def detect_hallucination_with_llm(
    client: Any,
    qa: QAPair,
    with_context_answer: str,
    *,
    semaphore: asyncio.Semaphore | None = None,
    cache: DiskResponseCache | None = None,
    rate_limiter: Any | None = None,
    max_parse_retries: int = 2,
) -> tuple[HallucinationResult, LLMResponse | None]:
    """Run structured JSON hallucination and abstention audit via LLM judge provider."""
    if not isinstance(client, BaseLLMProvider):
        return (
            detect_hallucination(
                qa.category,
                with_context_answer,
                answerable=qa.answerable,
            ),
            None,
        )

    prompt = HALLUCINATION_AUDIT_PROMPT_TEMPLATE.format(
        question=qa.question,
        context=qa.context,
        answerable=qa.answerable,
        model_answer=with_context_answer,
    )
    parsed, llm_resp, _ = await generate_structured_output(
        client,
        prompt,
        HallucinationResult,
        normalizer=_normalize_hallucination_dict,
        max_parse_retries=max_parse_retries,
        semaphore=semaphore,
        cache=cache,
        rate_limiter=rate_limiter,
    )
    outcome = classify_abstention(qa.answerable, parsed.abstained)
    # Reconcile verdict consistency with ground-truth answerability
    verdict = parsed.verdict
    hallucinated = parsed.hallucinated
    if outcome == AbstentionOutcome.CORRECT_REFUSAL:
        verdict = "correct_refusal"
        hallucinated = False
    elif outcome == AbstentionOutcome.FALSE_REFUSAL:
        verdict = "false_refusal"
        hallucinated = False
    elif outcome == AbstentionOutcome.HALLUCINATED_UNANSWERABLE:
        verdict = "hallucinated"
        hallucinated = True

    final = parsed.model_copy(
        update={
            "verdict": verdict,
            "hallucinated": hallucinated,
            "abstention_outcome": outcome,
        }
    )
    return final, llm_resp
