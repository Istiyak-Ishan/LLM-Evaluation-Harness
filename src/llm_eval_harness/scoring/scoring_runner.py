import asyncio
import json
from pathlib import Path

from llm_eval_harness.llm_clients.gemini_client import GeminiClient
from llm_eval_harness.data.loader import load_qa_dataset
from llm_eval_harness.scoring.aggregator import score_qa_result
from llm_eval_harness.config.logging_config import logger

MIN_SECONDS_BETWEEN_JUDGE_CALLS = 5  # same throttle as batch_runner, judge also calls Gemini

BATCH_RESULTS_PATH = Path("data/processed/batch_results.json")
SCORES_OUTPUT_PATH = Path("data/processed/scores.json")


async def run_scoring():
    qa_pairs = {qa.id: qa for qa in load_qa_dataset()}

    with open(BATCH_RESULTS_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)

    client = GeminiClient()
    scores = []

    for i, r in enumerate(results, start=1):
        qa = qa_pairs[r["qa_id"]]
        no_ctx_answer = r["no_context_response"]["text"]
        with_ctx_answer = r["with_context_response"]["text"]

        score = await score_qa_result(client, qa, no_ctx_answer, with_ctx_answer)
        scores.append(score.model_dump())

        logger.info(f"[{i}/{len(results)}] Scored: {score.qa_id}")

        if i < len(results):
            await asyncio.sleep(MIN_SECONDS_BETWEEN_JUDGE_CALLS)

    SCORES_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORES_OUTPUT_PATH.write_text(json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Scores saved to {SCORES_OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(run_scoring())