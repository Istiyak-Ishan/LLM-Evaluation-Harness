import asyncio
import json
from pathlib import Path

from llm_eval_harness.llm_clients.gemini_client import GeminiClient
from llm_eval_harness.data.loader import load_qa_dataset
from llm_eval_harness.scoring.aggregator import score_qa_result
from llm_eval_harness.config.logging_config import logger

MIN_SECONDS_BETWEEN_JUDGE_CALLS = 5  # same throttle as batch_runner, judge also calls Gemini




async def run_scoring(test: bool = False):
    qa_pairs = {qa.id: qa for qa in load_qa_dataset()}

    batch_results_path = Path("data/processed/batch_results_test.json" if test else "data/processed/batch_results.json")
    scores_output_path = Path("data/processed/scores_test.json" if test else "data/processed/scores.json")

    with open(batch_results_path, "r", encoding="utf-8") as f:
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

    scores_output_path.parent.mkdir(parents=True, exist_ok=True)
    scores_output_path.write_text(json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Scores saved to {scores_output_path}")


if __name__ == "__main__":
    asyncio.run(run_scoring())