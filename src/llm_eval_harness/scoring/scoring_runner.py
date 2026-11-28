import asyncio
import json
from pathlib import Path

from llm_eval_harness.cache.disk_cache import DiskResponseCache
from llm_eval_harness.config.exceptions import DatasetError
from llm_eval_harness.config.harness_config import HarnessConfig, load_harness_config
from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.data.loader import load_qa_dataset
from llm_eval_harness.llm_clients.usage_tracker import UsageTracker
from llm_eval_harness.providers.base import LLMResponse
from llm_eval_harness.providers.registry import ProviderRegistry
from llm_eval_harness.query_engine.batch_runner import _AsyncRateLimiter
from llm_eval_harness.scoring.aggregator import score_qa_result


async def _score_candidate_results(
    candidate_entry: dict,
    qa_pairs: dict,
    judge_provider,
    *,
    semaphore: asyncio.Semaphore,
    cache: DiskResponseCache | None,
    rate_limiter: _AsyncRateLimiter,
    judge_responses: list[LLMResponse],
) -> list[dict]:
    async def _score_one(row: dict) -> dict:
        qa = qa_pairs[row["qa_id"]]
        no_meta = row["no_context_response"]
        with_meta = row["with_context_response"]
        score = await score_qa_result(
            judge_provider,
            qa,
            no_meta["text"],
            with_meta["text"],
            no_context_meta=no_meta,
            with_context_meta=with_meta,
            semaphore=semaphore,
            cache=cache,
            rate_limiter=rate_limiter,
            judge_usage_hook=judge_responses,
        )
        return score.model_dump()

    tasks = [_score_one(row) for row in candidate_entry["results"]]
    return list(await asyncio.gather(*tasks))


async def run_scoring(
    test: bool = False,
    *,
    config: HarnessConfig | None = None,
    data_dir: str | Path = "data",
    qa_dataset_path: str | Path | None = None,
) -> dict:
    """Score single- or multi-model batch results using the configured judge provider."""
    cfg = config or load_harness_config()
    exec_cfg = cfg.execution
    judge_cfg = cfg.resolved_judge()
    judge_provider = ProviderRegistry.create(judge_cfg, execution=exec_cfg)

    candidate_ids = {f"{c.provider}/{c.model}" for c in cfg.candidates}
    if f"{judge_cfg.provider}/{judge_cfg.model}" in candidate_ids and judge_cfg.provider != "mock":
        logger.warning(
            f"Judge model ({judge_cfg.run_id}) matches a candidate model — "
            "consider configuring a separate judge in configs/ to avoid self-preference bias."
        )
    else:
        logger.info(f"Scoring with judge: {judge_cfg.run_id}")

    processed_dir = Path(data_dir) / "processed"
    multi_batch_path = processed_dir / (
        "multi_batch_results_test.json" if test else "multi_batch_results.json"
    )
    legacy_batch_path = processed_dir / (
        "batch_results_test.json" if test else "batch_results.json"
    )

    recorded_dataset_path = ""
    if multi_batch_path.exists():
        multi_payload = json.loads(multi_batch_path.read_text(encoding="utf-8"))
        candidate_entries = multi_payload.get("candidates", [])
        recorded_dataset_path = str(multi_payload.get("dataset_path", "") or "")
    elif legacy_batch_path.exists():
        legacy_rows = json.loads(legacy_batch_path.read_text(encoding="utf-8"))
        first_cand = cfg.candidates[0]
        candidate_entries = [
            {
                "run_id": first_cand.run_id,
                "slug": first_cand.slug,
                "provider": first_cand.provider,
                "model": first_cand.model,
                "usage": {},
                "results": legacy_rows,
            }
        ]
    else:
        raise DatasetError(
            f"Batch results not found at {multi_batch_path} or {legacy_batch_path}. Run 'query' first."
        )

    effective_dataset_path = qa_dataset_path or (recorded_dataset_path or None)
    qa_pairs = {
        qa.id: qa
        for qa in load_qa_dataset(str(effective_dataset_path) if effective_dataset_path else None)
    }

    cache = DiskResponseCache(exec_cfg.cache_dir) if exec_cfg.use_cache else None
    semaphore = asyncio.Semaphore(exec_cfg.max_concurrency)
    rate_limiter = _AsyncRateLimiter(exec_cfg.requests_per_minute)
    judge_tracker = UsageTracker()
    scored_candidates: list[dict] = []

    try:
        for idx, entry in enumerate(candidate_entries, start=1):
            judge_responses: list[LLMResponse] = []
            scores = await _score_candidate_results(
                entry,
                qa_pairs,
                judge_provider,
                semaphore=semaphore,
                cache=cache,
                rate_limiter=rate_limiter,
                judge_responses=judge_responses,
            )
            for jr in judge_responses:
                judge_tracker.record(jr)

            logger.info(
                f"[{idx}/{len(candidate_entries)}] Scored {entry['run_id']} ({len(scores)} QA pairs)"
            )
            scored_candidates.append(
                {
                    "run_id": entry["run_id"],
                    "slug": entry["slug"],
                    "provider": entry["provider"],
                    "model": entry["model"],
                    "usage": entry.get("usage", {}),
                    "scores": scores,
                }
            )
    finally:
        if cache is not None:
            cache.close()

    judge_tracker.log_summary(label=f"Judge [{judge_cfg.run_id}]")

    multi_scores_path = processed_dir / (
        "multi_scores_test.json" if test else "multi_scores.json"
    )
    multi_scores_payload = {
        "test": test,
        "dataset_path": str(effective_dataset_path or ""),
        "judge": {
            "provider": judge_cfg.provider,
            "model": judge_cfg.model,
            "run_id": judge_cfg.run_id,
            "usage": judge_tracker.summary(),
        },
        "candidates": scored_candidates,
    }
    multi_scores_path.parent.mkdir(parents=True, exist_ok=True)
    multi_scores_path.write_text(
        json.dumps(multi_scores_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(f"Multi-model scores saved to {multi_scores_path}")

    # Preserve backward-compatible single-model scores output path
    legacy_scores_path = processed_dir / ("scores_test.json" if test else "scores.json")
    if scored_candidates:
        legacy_scores_path.write_text(
            json.dumps(scored_candidates[0]["scores"], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info(f"Primary scores saved to {legacy_scores_path}")

    return multi_scores_payload


if __name__ == "__main__":
    asyncio.run(run_scoring())
