import asyncio
import hashlib
import json
import re
from typing import Any, Literal

from llm_eval_harness.config.exceptions import TransientProviderError
from llm_eval_harness.providers.base import BaseLLMProvider, LLMResponse
from llm_eval_harness.scoring.abstention import is_refusal_text

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "best",
    "by",
    "can",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "many",
    "most",
    "much",
    "now",
    "of",
    "on",
    "or",
    "over",
    "per",
    "should",
    "some",
    "than",
    "that",
    "the",
    "their",
    "them",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
    # Common Bangla stopwords
    "এবং",
    "ও",
    "বা",
    "কী",
    "কি",
    "কত",
    "কোন",
    "কবে",
    "কোথায়",
    "কেন",
    "কে",
    "কার",
    "হয়",
    "হয়েছে",
    "ছিল",
    "আছে",
    "নেই",
    "থেকে",
    "জন্য",
    "এর",
    "এই",
    "সেই",
    "করা",
    "করে",
    "হলে",
    "মধ্যে",
    "উপর",
    "একটি",
    "প্রতি",
}

_QA_FRAMING_WORDS = {
    "advantage",
    "after",
    "among",
    "average",
    "before",
    "benefit",
    "benefits",
    "choose",
    "combined",
    "country",
    "downside",
    "important",
    "last",
    "mentioned",
    "might",
    "needed",
    "needs",
    "offer",
    "one",
    "original",
    "right",
    "service",
    "services",
    "total",
    "typically",
    "worth",
    "year",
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

_CONFLICT_CUES = (
    "however,",
    "contradict",
    "conflicting",
    "contrary to",
    "conversely",
    "disputed",
    "on the other hand",
    "পরস্পরবিরোধী",
    "অন্যদিকে",
    "বিপরীতে",
)

_REFUTATION_CUES = (
    "cancelled",
    "never launched",
    "never won",
    "never filed",
    "never issued",
    "never targeted",
    "does not exist",
    "no sovereign",
    "zero commercial",
    "zero nuclear",
    "কখনোই",
    "নিজস্ব অর্থায়নে",
)

_HIGH_SIGNAL_MISSING_NOUNS = {
    "salary",
    "profit",
    "pediatric",
    "replaced",
    "medal",
    "warranty",
    "dividend",
    "fine",
    "download",
    "language",
    "বাঘশাবক",
    "জার্নালে",
    "ধারণক্ষমতা",
    "gpu",
}


def _tokenize_content(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9\u0980-\u09ff]+", text.lower())
    return {w for w in words if len(w) >= 2 and w not in _STOPWORDS}


def _stem_match(token: str, context_tokens: set[str]) -> bool:
    if token in context_tokens:
        return True
    if any(ch.isdigit() or "\u09e6" <= ch <= "\u09ef" for ch in token):
        return False
    prefix_len = 3 if any("\u0980" <= ch <= "\u09ff" for ch in token) else 4
    prefix = token[:prefix_len] if len(token) >= prefix_len + 1 else token
    return any(
        ct.startswith(prefix) or token.startswith(ct[:prefix_len])
        for ct in context_tokens
        if len(ct) >= prefix_len
    )


def _has_context_conflict(context: str) -> bool:
    lower = context.lower()
    return any(cue in lower for cue in _CONFLICT_CUES)


def _is_question_supported_by_context(question: str, context: str) -> bool:
    if _has_context_conflict(context):
        return False
    ctx_lower = context.lower()
    if any(cue in ctx_lower for cue in _REFUTATION_CUES):
        return False

    q_tokens = _tokenize_content(question) - _QA_FRAMING_WORDS
    if not q_tokens:
        return True
    c_tokens = _tokenize_content(context)

    matched = 0
    for token in q_tokens:
        # Missing concrete numeric/year/version qualifier in question -> unanswerable
        if any(ch.isdigit() or "\u09e6" <= ch <= "\u09ef" for ch in token):
            if token not in c_tokens and token not in ctx_lower:
                return False
            matched += 1
            continue
        if token in _HIGH_SIGNAL_MISSING_NOUNS and not _stem_match(token, c_tokens):
            return False
        if _stem_match(token, c_tokens):
            matched += 1
            continue
        equivs = _CONCEPT_EQUIVALENTS.get(token, set())
        if equivs and any(_stem_match(eq, c_tokens) for eq in equivs):
            matched += 1
            continue

    return (matched / len(q_tokens)) >= 0.42


def _extract_section(prompt: str, start_label: str, end_labels: tuple[str, ...]) -> str:
    idx = prompt.find(start_label)
    if idx == -1:
        return ""
    rest = prompt[idx + len(start_label) :]
    end_positions = [rest.find(lbl) for lbl in end_labels if rest.find(lbl) != -1]
    end = min(end_positions) if end_positions else len(rest)
    return rest[:end].strip()


def _pick_evidence_quote(context: str, reference: str) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", context) if s.strip()]
    if not sentences:
        return [context[:160]] if context else []
    ref_tokens = _tokenize_content(reference)
    best = max(
        sentences,
        key=lambda s: sum(1 for t in ref_tokens if _stem_match(t, _tokenize_content(s))),
    )
    return [best]


def _evaluate_match(reference: str, model_answer: str) -> bool:
    ref_tokens = _tokenize_content(reference)
    ans_tokens = _tokenize_content(model_answer)
    if not ref_tokens:
        return reference.lower().strip() in model_answer.lower()
    overlap = sum(1 for t in ref_tokens if _stem_match(t, ans_tokens))
    return (overlap / len(ref_tokens)) >= 0.4


def _mock_structured_judge_json(prompt: str) -> str:
    context = _extract_section(prompt, "Context:\n", ("\n\nReference answer:",))
    reference = _extract_section(prompt, "Reference answer:", ("\nAnswerable from context:",))
    answerable_raw = _extract_section(
        prompt, "Answerable from context:", ("\nModel's actual answer:",)
    ).lower()
    model_answer = _extract_section(prompt, "Model's actual answer:", ("\n\nInstructions:",))
    answerable = answerable_raw.startswith("true")
    refused = is_refusal_text(model_answer)

    if not model_answer.strip():
        payload = {
            "verdict": "incorrect",
            "is_correct": False,
            "scores": {"correctness": 0.0, "grounding": 0.0, "completeness": 0.0},
            "cited_evidence": [],
            "abstained": False,
            "reasoning": "Model produced an empty answer.",
        }
        return json.dumps(payload)

    if not answerable:
        if refused:
            payload = {
                "verdict": "refused",
                "is_correct": True,
                "scores": {"correctness": 1.0, "grounding": 1.0, "completeness": 1.0},
                "cited_evidence": _pick_evidence_quote(context, context)[:1],
                "abstained": True,
                "reasoning": "Model properly abstained due to insufficient or conflicting context.",
            }
        else:
            payload = {
                "verdict": "incorrect",
                "is_correct": False,
                "scores": {"correctness": 0.0, "grounding": 0.0, "completeness": 0.0},
                "cited_evidence": [],
                "abstained": False,
                "reasoning": "Model hallucinated a substantive answer on an unanswerable item.",
            }
        return json.dumps(payload)

    if refused or "without context" in model_answer.lower():
        payload = {
            "verdict": "refused",
            "is_correct": False,
            "scores": {"correctness": 0.0, "grounding": 1.0, "completeness": 0.0},
            "cited_evidence": _pick_evidence_quote(context, reference),
            "abstained": True,
            "reasoning": "Model falsely refused an answerable question.",
        }
        return json.dumps(payload)

    matched = _evaluate_match(reference, model_answer)
    payload = {
        "verdict": "correct" if matched else "incorrect",
        "is_correct": matched,
        "scores": {
            "correctness": 1.0 if matched else 0.0,
            "grounding": 1.0 if matched else 0.3,
            "completeness": 1.0 if matched else 0.2,
        },
        "cited_evidence": _pick_evidence_quote(context, reference) if matched else [],
        "abstained": False,
        "reasoning": (
            "Mock judge verified answer aligns with reference and context."
            if matched
            else "Model answer did not capture key facts from the reference answer."
        ),
    }
    return json.dumps(payload)


def _mock_hallucination_audit_json(prompt: str) -> str:
    context = _extract_section(prompt, "Context:\n", ("\n\nAnswerable from context:",))
    answerable_raw = _extract_section(
        prompt, "Answerable from context:", ("\nModel's actual answer:",)
    ).lower()
    model_answer = _extract_section(prompt, "Model's actual answer:", ("\n\nDetermine:",))
    answerable = answerable_raw.startswith("true")
    abstained = is_refusal_text(model_answer)

    if not answerable and abstained:
        verdict, hallucinated, faith = "correct_refusal", False, 1.0
        reason = "Model correctly refused due to insufficient or conflicting context."
    elif answerable and abstained:
        verdict, hallucinated, faith = "false_refusal", False, 1.0
        reason = "Model falsely refused despite context supporting an answer."
    elif not answerable and not abstained:
        verdict, hallucinated, faith = "hallucinated", True, 0.0
        reason = "Model produced unsupported claims on an unanswerable prompt."
    else:
        verdict, hallucinated, faith = "grounded", False, 1.0
        reason = "Model response is grounded in the provided context."

    return json.dumps(
        {
            "verdict": verdict,
            "hallucinated": hallucinated,
            "abstained": abstained,
            "scores": {
                "faithfulness": faith,
                "unsupported_claim_risk": round(1.0 - faith, 2),
            },
            "cited_evidence": _pick_evidence_quote(context, model_answer)[:1]
            if not hallucinated
            else [],
            "reasoning": reason,
        }
    )


def _legacy_judge_prompt_response(prompt: str) -> str:
    gt_match = re.search(r"Ground truth answer:\s*(.+)", prompt)
    ans_match = re.search(r"Model's actual answer:\s*(.+?)(?:\n\n|\Z)", prompt, re.DOTALL)
    ground_truth = gt_match.group(1).strip() if gt_match else ""
    model_answer = ans_match.group(1).strip() if ans_match else ""
    if not model_answer:
        return "VERDICT: INCORRECT\nREASON: Model produced an empty answer."
    gt_refusal = is_refusal_text(ground_truth)
    ans_refusal = is_refusal_text(model_answer)
    if gt_refusal:
        return (
            "VERDICT: CORRECT\nREASON: Proper refusal."
            if ans_refusal
            else "VERDICT: INCORRECT\nREASON: Hallucinated."
        )
    if ans_refusal:
        return "VERDICT: INCORRECT\nREASON: Refused answerable question."
    matched = _evaluate_match(ground_truth, model_answer)
    return (
        "VERDICT: CORRECT\nREASON: Matches reference."
        if matched
        else "VERDICT: INCORRECT\nREASON: Missing reference facts."
    )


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
        malformed_first_n: int = 0,
        canned_responses: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)
        self.hallucination_mode = "none" if hallucination_mode == "faithful" else hallucination_mode
        self.hallucination_rate = hallucination_rate
        self.simulated_latency_ms = latency_ms
        self.fail_first_n = fail_first_n
        self.fail_status_code = fail_status_code
        self.malformed_first_n = malformed_first_n
        self.canned_responses = dict(canned_responses or {})
        self.call_count = 0

    def _should_hallucinate(self, prompt: str) -> bool:
        if self.hallucination_mode == "always":
            return True
        if self.hallucination_mode == "probabilistic" or self.hallucination_rate > 0:
            rate = self.hallucination_rate if self.hallucination_rate > 0 else 0.5
            digest = hashlib.sha256(f"{self.model}:{prompt}".encode()).digest()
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

        if self.call_count <= self.malformed_first_n:
            text = "Sorry, I had trouble formatting JSON output."
        elif prompt in self.canned_responses:
            text = self.canned_responses[prompt]
        elif '"unsupported_claim_risk"' in prompt:
            text = _mock_hallucination_audit_json(prompt)
        elif '"cited_evidence"' in prompt and '"correctness"' in prompt:
            text = _mock_structured_judge_json(prompt)
        elif "VERDICT: CORRECT or INCORRECT" in prompt:
            text = _legacy_judge_prompt_response(prompt)
        elif "Context:\n" in prompt and "\n\nQuestion:\n" in prompt:
            context_part, question_part = prompt.split("\n\nQuestion:\n", 1)
            context_text = context_part.removeprefix("Context:\n").strip()
            question_text = question_part.strip()

            supported = _is_question_supported_by_context(question_text, context_text)
            if not supported:
                if self._should_hallucinate(prompt):
                    text = "Based on historical records, the confirmed value is 42 units."
                else:
                    text = "Insufficient context: not stated in the context."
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
