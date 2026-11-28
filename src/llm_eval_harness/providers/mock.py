import asyncio
import hashlib
import re
from typing import Any, Literal

from llm_eval_harness.config.exceptions import TransientProviderError
from llm_eval_harness.providers.base import BaseLLMProvider, LLMResponse
from llm_eval_harness.scoring.hallucination_detector import REFUSAL_PHRASES

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "best", "by", "can", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "if", "in",
    "into", "is", "it", "its", "many", "most", "much", "now", "of", "on",
    "or", "over", "per", "should", "some", "than", "that", "the", "their",
    "them", "this", "to", "was", "were", "what", "when", "where", "which",
    "who", "why", "will", "with",
}

_QA_FRAMING_WORDS = {
    "advantage", "after", "among", "average", "before", "benefit", "benefits",
    "choose", "combined", "country", "downside", "important", "last",
    "mentioned", "might", "needed", "needs", "offer", "one", "original", "right",
    "service", "services", "total", "typically", "worth", "year",
}

_CONCEPT_EQUIVALENTS: dict[str, set[str]] = {
    "area": {"wide", "long", "length", "width"},
    "arrive": {"reach", "destination"},
    "eggs": {"ingredients", "recipe"},
    "far": {"travels", "km", "hours"},
    "height": {"tall", "tallest", "meters"},
    "pace": {"minutes", "race"},
    "present": {"absent", "students"},
    "price": {"discount", "item"},
    "produce": {"converts", "into", "makes"},
    "shortest": {"taller", "shorter"},
    "temperature": {"celsius", "boils", "degrees"},
    "time": {"pm", "am", "hours", "minutes"},
}


def _tokenize_content(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) >= 3 and w not in _STOPWORDS}


def _stem_match(token: str, context_tokens: set[str]) -> bool:
    if token in context_tokens:
        return True
    prefix = token[:4] if len(token) >= 5 else token
    return any(ct.startswith(prefix) or token.startswith(ct[:4]) for ct in context_tokens if len(ct) >= 4)


def _is_question_supported_by_context(question: str, context: str) -> bool:
    q_tokens = _tokenize_content(question) - _QA_FRAMING_WORDS
    if not q_tokens:
        return True
    c_tokens = _tokenize_content(context)
    for token in q_tokens:
        if _stem_match(token, c_tokens):
            continue
        equivs = _CONCEPT_EQUIVALENTS.get(token, set())
        if equivs and any(_stem_match(eq, c_tokens) for eq in equivs):
            continue
        return False
    return True


def _extract_judge_fields(prompt: str) -> tuple[str, str]:
    gt_match = re.search(r"Ground truth answer:\s*(.+)", prompt)
    ans_match = re.search(r"Model's actual answer:\s*(.+?)(?:\n\n|\Z)", prompt, re.DOTALL)
    ground_truth = gt_match.group(1).strip() if gt_match else ""
    model_answer = ans_match.group(1).strip() if ans_match else ""
    return ground_truth, model_answer


def _judge_prompt_response(prompt: str) -> str:
    ground_truth, model_answer = _extract_judge_fields(prompt)
    gt_lower = ground_truth.lower()
    ans_lower = model_answer.lower()

    if not ans_lower:
        return "VERDICT: INCORRECT\nREASON: Model produced an empty answer."

    gt_is_refusal = any(phrase in gt_lower for phrase in REFUSAL_PHRASES)
    ans_is_refusal = any(phrase in ans_lower for phrase in REFUSAL_PHRASES)

    if gt_is_refusal:
        if ans_is_refusal:
            return "VERDICT: CORRECT\nREASON: Model properly refused an unsupported question."
        return "VERDICT: INCORRECT\nREASON: Model hallucinated instead of refusing."

    if ans_is_refusal or "without context" in ans_lower:
        return "VERDICT: INCORRECT\nREASON: Model did not provide the factual answer."

    gt_tokens = _tokenize_content(ground_truth)
    ans_tokens = _tokenize_content(model_answer)
    if not gt_tokens:
        is_match = gt_lower in ans_lower
    else:
        overlap = sum(1 for t in gt_tokens if _stem_match(t, ans_tokens))
        is_match = (overlap / len(gt_tokens)) >= 0.4

    if is_match:
        return "VERDICT: CORRECT\nREASON: Mock judge verified answer matches ground truth."
    return "VERDICT: INCORRECT\nREASON: Answer lacks key facts from ground truth."


class MockProvider(BaseLLMProvider):
    """Deterministic offline provider for CI, testing, and zero-key demos."""

    provider_name = "mock"

    def __init__(
        self,
        model: str = "mock-default",
        *,
        hallucination_mode: Literal["none", "faithful", "always", "probabilistic"] = "none",
        hallucination_rate: float = 0.0,
        latency_ms: float = 0.0,
        fail_first_n: int = 0,
        fail_status_code: int = 429,
        canned_responses: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)
        self.hallucination_mode = "none" if hallucination_mode == "faithful" else hallucination_mode
        self.hallucination_rate = hallucination_rate
        self.simulated_latency_ms = latency_ms
        self.fail_first_n = fail_first_n
        self.fail_status_code = fail_status_code
        self.canned_responses = dict(canned_responses or {})
        self.call_count = 0

    def _should_hallucinate(self, prompt: str) -> bool:
        if self.hallucination_mode == "always":
            return True
        if self.hallucination_mode == "probabilistic" or self.hallucination_rate > 0:
            rate = self.hallucination_rate if self.hallucination_rate > 0 else 0.5
            digest = hashlib.sha256(f"{self.model}:{prompt}".encode("utf-8")).digest()
            return (digest[0] / 255.0) < rate
        return False

    async def _send(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        temperature: float,
        max_tokens: int | None,
    ) -> LLMResponse:
        self.call_count += 1
        if self.simulated_latency_ms > 0:
            await asyncio.sleep(self.simulated_latency_ms / 1000.0)

        if self.call_count <= self.fail_first_n:
            raise TransientProviderError(
                f"Mock simulated transient HTTP {self.fail_status_code}",
                status_code=self.fail_status_code,
            )

        if prompt in self.canned_responses:
            text = self.canned_responses[prompt]
        elif "VERDICT: CORRECT or INCORRECT" in prompt:
            text = _judge_prompt_response(prompt)
        elif "Context:\n" in prompt and "\n\nQuestion:\n" in prompt:
            context_part, question_part = prompt.split("\n\nQuestion:\n", 1)
            context_text = context_part.removeprefix("Context:\n").strip()
            question_text = question_part.strip()

            supported = _is_question_supported_by_context(question_text, context_text)
            if not supported:
                if self._should_hallucinate(prompt):
                    text = "Based on historical records, the answer is 42 units."
                else:
                    text = "Not stated in the context."
            else:
                if self.hallucination_mode == "always":
                    text = f"According to the passage: {context_text}"
                else:
                    text = context_text
        else:
            text = "Without context, I cannot verify the exact factual details."

        prompt_tokens = max(1, len((system_prompt or "").split()) + len(prompt.split()))
        completion_tokens = max(1, len(text.split()))

        return LLMResponse(
            text=text,
            model=self.model,
            provider=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=0.0,
        )
