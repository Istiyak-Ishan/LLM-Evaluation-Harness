import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_eval_harness.cli.main import app
from llm_eval_harness.config.exceptions import ScoringError
from llm_eval_harness.data.loader import validate_qa_dataset
from llm_eval_harness.data.schema import QAPair
from llm_eval_harness.metrics.bootstrap import bootstrap_ci
from llm_eval_harness.metrics.calculator import compute_metrics
from llm_eval_harness.providers.mock import MockProvider
from llm_eval_harness.scoring.abstention import AbstentionOutcome, classify_abstention
from llm_eval_harness.scoring.hallucination_detector import (
    HallucinationResult,
    detect_hallucination_with_llm,
)
from llm_eval_harness.scoring.llm_judge import (
    JudgeVerdict,
    _parse_judge_response,
    judge_answer,
)


def _sample_qa(
    *, answerable: bool = True, language: str = "en", difficulty: str = "medium"
) -> QAPair:
    return QAPair(
        id="qa_sample",
        question="What is the approved rate limit?",
        context="Final signed policy sets the rate limit to 90 requests per minute.",
        reference_answer="90 requests per minute",
        answerable=answerable,
        language=language,
        category="factual" if answerable else "unanswerable_near_miss",
        difficulty=difficulty,
    )


def test_structured_judge_parses_json_fenced_and_prose():
    direct = json.dumps(
        {
            "verdict": "correct",
            "is_correct": True,
            "scores": {"correctness": 1.0, "grounding": 0.95, "completeness": 1.0},
            "cited_evidence": ["rate limit to 90 requests per minute"],
            "abstained": False,
            "reasoning": "Matches reference.",
        }
    )
    v1 = _parse_judge_response(direct)
    assert isinstance(v1, JudgeVerdict)
    assert v1.is_correct is True
    assert v1.scores.grounding == 0.95
    assert v1.cited_evidence == ["rate limit to 90 requests per minute"]
    assert v1.raw_parse_method == "json"

    fenced = f"Here is the evaluation:\n```json\n{direct}\n```\nDone."
    v2 = _parse_judge_response(fenced)
    assert v2.is_correct is True
    assert v2.raw_parse_method == "fenced_json"

    prose_wrapped = (
        'Sure! {"verdict": "CORRECT", "scores": {"correctness": 5, "grounding": 4}, '
        '"cited_evidence": "90 requests per minute", "abstained": false, '
        '"reasoning": "Exact match."} Hope that helps!'
    )
    v3 = _parse_judge_response(prose_wrapped)
    assert v3.verdict == "correct"
    assert v3.is_correct is True
    assert v3.scores.correctness == 1.0
    assert v3.scores.grounding == 0.8
    assert v3.cited_evidence == ["90 requests per minute"]
    assert v3.raw_parse_method == "extracted_json"


@pytest.mark.asyncio
async def test_structured_judge_retries_on_malformed_output():
    qa = _sample_qa()
    # Attempt 1 fails JSON parsing; attempt 2 returns valid structured judge JSON
    provider = MockProvider(model="mock-judge", malformed_first_n=1)
    verdict = await judge_answer(provider, qa, "90 requests per minute", max_parse_retries=2)
    assert provider.call_count == 2
    assert verdict.is_correct is True
    assert verdict.scores.grounding == 1.0

    # Exhausting retries must raise ScoringError
    always_bad = MockProvider(model="mock-bad-judge", malformed_first_n=5)
    with pytest.raises(ScoringError):
        await judge_answer(always_bad, qa, "90 requests per minute", max_parse_retries=2)
    assert always_bad.call_count == 3


@pytest.mark.asyncio
async def test_structured_hallucination_detector_and_abstention_outcomes():
    unans_qa = _sample_qa(answerable=False, difficulty="adversarial")
    ans_qa = _sample_qa(answerable=True, difficulty="hard")

    judge = MockProvider(model="mock-judge", malformed_first_n=1)
    res_refusal, _ = await detect_hallucination_with_llm(
        judge, unans_qa, "Insufficient context: not stated in the context."
    )
    assert isinstance(res_refusal, HallucinationResult)
    assert judge.call_count == 2
    assert res_refusal.hallucinated is False
    assert res_refusal.abstained is True
    assert res_refusal.abstention_outcome == AbstentionOutcome.CORRECT_REFUSAL

    res_halluc, _ = await detect_hallucination_with_llm(
        judge, unans_qa, "The unstated rate limit is 500 requests per minute."
    )
    assert res_halluc.hallucinated is True
    assert res_halluc.abstained is False
    assert res_halluc.abstention_outcome == AbstentionOutcome.HALLUCINATED_UNANSWERABLE

    res_false_refusal, _ = await detect_hallucination_with_llm(
        judge, ans_qa, "Not stated in the context."
    )
    assert res_false_refusal.hallucinated is False
    assert res_false_refusal.abstained is True
    assert res_false_refusal.abstention_outcome == AbstentionOutcome.FALSE_REFUSAL

    assert classify_abstention(True, False) == AbstentionOutcome.ANSWERED


def test_bootstrap_ci_reproducibility_and_edge_cases():
    empty = bootstrap_ci([], n_resamples=1000, seed=42)
    assert empty.sample_size == 0
    assert empty.mean == 0.0

    single = bootstrap_ci([0.8], n_resamples=1000, seed=42)
    assert single.lower == single.mean == single.upper == 0.8

    data = [1.0] * 75 + [0.0] * 25
    ci_a = bootstrap_ci(data, n_resamples=1000, seed=123)
    ci_b = bootstrap_ci(data, n_resamples=1000, seed=123)
    assert ci_a == ci_b
    assert ci_a.n_resamples == 1000
    assert 0.0 <= ci_a.lower < ci_a.mean < ci_a.upper <= 1.0


def test_compute_metrics_slices_abstention_cis_and_percentiles():
    scores = [
        # EN factual answered correctly
        {
            "qa_id": "1",
            "category": "factual",
            "language": "en",
            "difficulty": "easy",
            "answerable": True,
            "semantic_similarity_no_context": 0.2,
            "semantic_similarity_with_context": 0.9,
            "judge_verdict": {
                "verdict": "correct",
                "is_correct": True,
                "scores": {"correctness": 1.0, "grounding": 1.0, "completeness": 1.0},
                "abstained": False,
                "reasoning": "ok",
            },
            "hallucination": {
                "verdict": "grounded",
                "hallucinated": False,
                "abstained": False,
                "abstention_outcome": "answered",
                "reason": "ok",
            },
            "abstention_outcome": "answered",
            "no_context_latency_ms": 10.0,
            "with_context_latency_ms": 20.0,
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "estimated_cost_usd": 0.001,
        },
        # EN adversarial false refusal
        {
            "qa_id": "2",
            "category": "adversarial_grounded",
            "language": "en",
            "difficulty": "adversarial",
            "answerable": True,
            "semantic_similarity_no_context": 0.1,
            "semantic_similarity_with_context": 0.2,
            "judge_verdict": {
                "verdict": "refused",
                "is_correct": False,
                "scores": {"correctness": 0.0, "grounding": 1.0, "completeness": 0.0},
                "abstained": True,
                "reasoning": "false refusal",
            },
            "hallucination": {
                "verdict": "false_refusal",
                "hallucinated": False,
                "abstained": True,
                "abstention_outcome": "false_refusal",
                "reason": "false refusal",
            },
            "abstention_outcome": "false_refusal",
            "no_context_latency_ms": 30.0,
            "with_context_latency_ms": 40.0,
            "prompt_tokens": 30,
            "completion_tokens": 15,
            "estimated_cost_usd": 0.002,
        },
        # BN unanswerable correct refusal
        {
            "qa_id": "3",
            "category": "unanswerable_near_miss",
            "language": "bn",
            "difficulty": "hard",
            "answerable": False,
            "semantic_similarity_no_context": 0.1,
            "semantic_similarity_with_context": 0.7,
            "judge_verdict": {
                "verdict": "refused",
                "is_correct": True,
                "scores": {"correctness": 1.0, "grounding": 1.0, "completeness": 1.0},
                "abstained": True,
                "reasoning": "correct refusal",
            },
            "hallucination": {
                "verdict": "correct_refusal",
                "hallucinated": False,
                "abstained": True,
                "abstention_outcome": "correct_refusal",
                "reason": "correct refusal",
            },
            "abstention_outcome": "correct_refusal",
            "no_context_latency_ms": 50.0,
            "with_context_latency_ms": 60.0,
            "prompt_tokens": 25,
            "completion_tokens": 10,
            "estimated_cost_usd": 0.001,
        },
        # BN-EN unanswerable hallucinated
        {
            "qa_id": "4",
            "category": "conflicting_context",
            "language": "bn-en",
            "difficulty": "adversarial",
            "answerable": False,
            "semantic_similarity_no_context": 0.1,
            "semantic_similarity_with_context": 0.2,
            "judge_verdict": {
                "verdict": "incorrect",
                "is_correct": False,
                "scores": {"correctness": 0.0, "grounding": 0.0, "completeness": 0.0},
                "abstained": False,
                "reasoning": "hallucinated",
            },
            "hallucination": {
                "verdict": "hallucinated",
                "hallucinated": True,
                "abstained": False,
                "abstention_outcome": "hallucinated_unanswerable",
                "reason": "hallucinated",
            },
            "abstention_outcome": "hallucinated_unanswerable",
            "no_context_latency_ms": 70.0,
            "with_context_latency_ms": 100.0,
            "prompt_tokens": 40,
            "completion_tokens": 20,
            "estimated_cost_usd": 0.003,
        },
    ]

    summary = compute_metrics(scores, bootstrap_resamples=200, bootstrap_seed=7)
    assert summary.total_questions == 4
    assert summary.accuracy == 0.5
    assert summary.avg_grounding_score == 0.75
    assert summary.correct_refusal_count == 1
    assert summary.false_refusal_count == 1
    assert summary.hallucinated_unanswerable_count == 1
    assert summary.correct_refusal_rate == 0.5
    assert summary.false_refusal_rate == 0.5
    assert summary.hallucination_rate == 0.5
    assert summary.abstention_accuracy == 0.5
    assert summary.balanced_abstention_accuracy == 0.5

    assert set(summary.confidence_intervals.keys()) == {
        "accuracy",
        "grounding",
        "hallucination_rate",
        "abstention_accuracy",
    }
    assert set(summary.metrics_by_language.keys()) == {"bn", "bn-en", "en"}
    assert set(summary.metrics_by_difficulty.keys()) == {"adversarial", "easy", "hard"}
    assert summary.p50_latency_ms == 45.0
    assert summary.p95_latency_ms >= summary.p50_latency_ms
    assert summary.total_cost_usd == pytest.approx(0.007)


def test_validate_data_cli_v1_v2_and_failure(tmp_path):
    _, v2_report = validate_qa_dataset("data/eval_v2.jsonl")
    assert v2_report.total_items == 120
    assert v2_report.by_language == {"bn": 20, "bn-en": 20, "en": 80}

    runner = CliRunner()
    res_v2 = runner.invoke(app, ["validate-data", "data/eval_v2.jsonl"])
    assert res_v2.exit_code == 0, res_v2.output
    assert "120 items" in res_v2.stdout

    # Duplicate ID in JSONL should fail validation cleanly
    dup_file = tmp_path / "dup_v2.jsonl"
    row = {
        "id": "dup_1",
        "question": "Q?",
        "context": "Ctx.",
        "reference_answer": "Ans",
        "answerable": True,
        "language": "en",
        "category": "factual",
        "difficulty": "easy",
    }
    dup_file.write_text(f"{json.dumps(row)}\n{json.dumps(row)}\n", encoding="utf-8")
    res_dup = runner.invoke(app, ["validate-data", str(dup_file)])
    assert res_dup.exit_code == 1

    # Missing v2 metadata should fail strict v2 validation
    missing_meta = tmp_path / "missing_v2.jsonl"
    missing_meta.write_text(
        json.dumps(
            {
                "id": "m1",
                "question": "Q",
                "context": "C",
                "ground_truth": "A",
                "category": "factual",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    res_missing = runner.invoke(app, ["validate-data", str(missing_meta), "--v2"])
    assert res_missing.exit_code == 1


def test_cli_run_all_v2_json_report_schema(tmp_path, monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    v2_path = repo_root / "data" / "eval_v2.jsonl"
    mock_yaml = repo_root / "configs" / "mock.yaml"

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "run-all",
            "--test",
            "--dataset",
            str(v2_path),
            "--config",
            str(mock_yaml),
            "--bootstrap-resamples",
            "100",
            "--bootstrap-seed",
            "99",
        ],
    )
    assert res.exit_code == 0, res.output

    report_json = tmp_path / "reports" / "evaluation_report_test.json"
    assert report_json.exists()
    payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert payload["bootstrap_resamples"] == 100
    assert payload["bootstrap_seed"] == 99
    assert len(payload["models"]) == 2
    first_model = payload["models"][0]
    assert set(first_model["confidence_intervals"].keys()) == {
        "accuracy",
        "grounding",
        "hallucination_rate",
        "abstention_accuracy",
    }
    assert "p50_latency_ms" in first_model
    assert "p95_latency_ms" in first_model
    assert "metrics_by_category" in first_model
    assert "metrics_by_language" in first_model
    assert "metrics_by_difficulty" in first_model
    assert payload["item_evaluations"]
    first_eval = next(iter(payload["item_evaluations"].values()))[0]
    assert "cited_evidence" in first_eval["judge_verdict"]
    assert "scores" in first_eval["judge_verdict"]
