from pydantic import BaseModel

from llm_eval_harness.llm_clients.gemini_client import GeminiClient
from llm_eval_harness.data.schema import QAPair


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


async def judge_answer(
    client: GeminiClient, qa: QAPair, model_answer: str
) -> JudgeVerdict:
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=qa.question,
        ground_truth=qa.ground_truth,
        model_answer=model_answer,
    )
    response = await client.aquery(prompt)
    return _parse_judge_response(response.text)