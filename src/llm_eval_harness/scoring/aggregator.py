from pydantic import BaseModel

from llm_eval_harness.data.schema import QAPair
from llm_eval_harness.llm_clients.gemini_client import GeminiClient
from llm_eval_harness.scoring.llm_judge import judge_answer, JudgeVerdict
from llm_eval_harness.scoring.hallucination_detector import detect_hallucination, HallucinationResult
from llm_eval_harness.scoring.semantic_similarity import compute_similarity


class QAScore(BaseModel):
    qa_id: str
    category: str
    semantic_similarity_no_context: float
    semantic_similarity_with_context: float
    judge_verdict: JudgeVerdict
    hallucination: HallucinationResult


async def score_qa_result(
    client: GeminiClient,
    qa: QAPair,
    no_context_answer: str,
    with_context_answer: str,
) -> QAScore:
    sim_no_ctx = compute_similarity(qa.ground_truth, no_context_answer)
    sim_with_ctx = compute_similarity(qa.ground_truth, with_context_answer)

    verdict = await judge_answer(client, qa, with_context_answer)
    hallucination = detect_hallucination(qa.category, with_context_answer)

    return QAScore(
        qa_id=qa.id,
        category=qa.category,
        semantic_similarity_no_context=sim_no_ctx,
        semantic_similarity_with_context=sim_with_ctx,
        judge_verdict=verdict,
        hallucination=hallucination,
    )