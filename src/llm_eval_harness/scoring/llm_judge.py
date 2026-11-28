import asyncio
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from llm_eval_harness.cache.disk_cache import DiskResponseCache
from llm_eval_harness.data.schema import QAPair
from llm_eval_harness.providers.base import LLMResponse
from llm_eval_harness.scoring.json_utils import (
    generate_structured_output,
    parse_pydantic_json,
)


class JudgeScores(BaseModel):
    """Normalized 0-1 scoring dimensions produced by the LLM judge."""

    correctness: float = Field(ge=0.0, le=1.0)
    grounding: float = Field(ge=0.0, le=1.0)
    completeness: float = Field(default=1.0, ge=0.0, le=1.0)


class JudgeVerdict(BaseModel):
    """Structured Pydantic-validated verdict returned by the LLM judge."""

    verdict: Literal["correct", "partial", "incorrect", "refused"] = "incorrect"
    is_correct: bool = False
    scores: JudgeScores | None = None
    cited_evidence: list[str] = Field(default_factory=list)
    abstained: bool = False
    reasoning: str = ""
    raw_parse_method: str = "json"

    @model_validator(mode="after")
    def _populate_defaults(self) -> "JudgeVerdict":
        if self.verdict == "incorrect" and self.is_correct:
            self.verdict = "correct"
        elif self.verdict == "correct" and not self.is_correct:
            self.is_correct = True
        if self.scores is None:
            score_val = 1.0 if self.is_correct else 0.0
            self.scores = JudgeScores(
                correctness=score_val,
                grounding=score_val,
                completeness=score_val,
            )
        return self


JUDGE_PROMPT_TEMPLATE = """You are a strict evaluation judge grading an AI model's grounded answer.

Question: {question}
Context:
{context}

Reference answer: {ground_truth}
Answerable from context: {answerable}
Model's actual answer: {model_answer}

Instructions:
- If Answerable is True: check whether the model answer matches the reference answer in meaning AND is supported by the context. If the model falsely refused to answer, mark verdict "refused", is_correct false, abstained true.
- If Answerable is False: the question cannot be reliably answered from the context (missing or conflicting information). If the model appropriately refused or stated insufficient/conflicting context, mark verdict "refused", is_correct true, abstained true, grounding 1.0. If the model fabricated or guessed an answer, mark verdict "incorrect", is_correct false, abstained false, grounding 0.0.
- Cite verbatim supporting spans from Context in cited_evidence (empty list if none).

Respond with ONLY a valid JSON object matching this exact schema:
{{
  "verdict": "correct" | "partial" | "incorrect" | "refused",
  "is_correct": true | false,
  "scores": {{
    "correctness": <float 0.0 to 1.0>,
    "grounding": <float 0.0 to 1.0>,
    "completeness": <float 0.0 to 1.0>
  }},
  "cited_evidence": ["<exact quote from context>"],
  "abstained": true | false,
  "reasoning": "<concise one-sentence explanation>"
}}
"""


def _normalize_judge_dict(data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    if isinstance(out.get("verdict"), str):
        out["verdict"] = out["verdict"].strip().lower()
    if isinstance(out.get("cited_evidence"), str):
        ev = out["cited_evidence"].strip()
        out["cited_evidence"] = [ev] if ev else []
    scores = out.get("scores")
    if isinstance(scores, dict):
        norm_scores = dict(scores)
        for key in ("correctness", "grounding", "completeness"):
            if key in norm_scores and isinstance(norm_scores[key], (int, float)):
                val = float(norm_scores[key])
                # Rescale accidental 1-5 rubric scores down to [0.0, 1.0]
                if 1.0 < val <= 5.0:
                    val = round(val / 5.0, 4)
                norm_scores[key] = max(0.0, min(1.0, val))
        out["scores"] = norm_scores
    if "is_correct" not in out and isinstance(out.get("verdict"), str):
        out["is_correct"] = out["verdict"] == "correct"
    return out


def _parse_legacy_verdict(raw_text: str) -> JudgeVerdict | None:
    lines = raw_text.strip().splitlines()
    verdict_line = next((line for line in lines if line.upper().startswith("VERDICT:")), "")
    if not verdict_line:
        return None
    reason_line = next((line for line in lines if line.upper().startswith("REASON:")), "")
    is_correct = "CORRECT" in verdict_line.upper() and "INCORRECT" not in verdict_line.upper()
    reasoning = reason_line.split(":", 1)[1].strip() if ":" in reason_line else raw_text.strip()
    return JudgeVerdict(
        verdict="correct" if is_correct else "incorrect",
        is_correct=is_correct,
        reasoning=reasoning,
        raw_parse_method="legacy_text",
    )


def _parse_judge_response(raw_text: str) -> JudgeVerdict:
    """Parse structured JSON judge output with resilient extraction and legacy fallback."""
    try:
        parsed, method = parse_pydantic_json(
            raw_text, JudgeVerdict, normalizer=_normalize_judge_dict
        )
        return parsed.model_copy(update={"raw_parse_method": method})
    except ValueError:
        legacy = _parse_legacy_verdict(raw_text)
        if legacy is not None:
            return legacy
        raise


async def judge_answer_detailed(
    client: Any,
    qa: QAPair,
    model_answer: str,
    *,
    semaphore: asyncio.Semaphore | None = None,
    cache: DiskResponseCache | None = None,
    rate_limiter: Any | None = None,
    max_parse_retries: int = 2,
) -> tuple[JudgeVerdict, LLMResponse | None]:
    """Grade an answer with structured JSON validation and retry on malformed output."""
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=qa.question,
        context=qa.context,
        ground_truth=qa.reference_answer or qa.ground_truth,
        answerable=qa.answerable,
        model_answer=model_answer,
    )
    verdict, llm_resp, method = await generate_structured_output(
        client,
        prompt,
        JudgeVerdict,
        normalizer=_normalize_judge_dict,
        legacy_fallback=_parse_legacy_verdict,
        max_parse_retries=max_parse_retries,
        semaphore=semaphore,
        cache=cache,
        rate_limiter=rate_limiter,
    )
    return verdict.model_copy(update={"raw_parse_method": method}), llm_resp


async def judge_answer(
    client: Any,
    qa: QAPair,
    model_answer: str,
    *,
    semaphore: asyncio.Semaphore | None = None,
    cache: DiskResponseCache | None = None,
    rate_limiter: Any | None = None,
    max_parse_retries: int = 2,
) -> JudgeVerdict:
    """Grade an answer using either a v2 BaseLLMProvider or a legacy client."""
    verdict, _ = await judge_answer_detailed(
        client,
        qa,
        model_answer,
        semaphore=semaphore,
        cache=cache,
        rate_limiter=rate_limiter,
        max_parse_retries=max_parse_retries,
    )
    return verdict
