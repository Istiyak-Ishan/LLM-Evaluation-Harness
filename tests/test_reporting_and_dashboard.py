import json
from pathlib import Path

from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from llm_eval_harness.cli.main import app
from llm_eval_harness.reporting.html_report import (
    render_html_report,
    render_html_report_from_data,
)


def _sample_payload_with_xss() -> dict:
    return {
        "generated_at": "2026-11-28T14:40:00+00:00",
        "test": True,
        "is_sample": True,
        "sample_note": "Sample benchmark for tests",
        "dataset_path": "data/eval_v2.jsonl<script>alert('ds')</script>",
        "bootstrap_resamples": 1000,
        "bootstrap_seed": 42,
        "judge_provider": "mock",
        "judge_model": "mock-judge-v1",
        "models": [
            {
                "run_id": "model-a",
                "provider": "mock",
                "model": "mock-a",
                "total_questions": 2,
                "accuracy": 0.5,
                "avg_grounding_score": 0.75,
                "hallucination_rate": 0.5,
                "abstention_accuracy": 0.5,
                "balanced_abstention_accuracy": 0.5,
                "correct_refusal_rate": 0.0,
                "false_refusal_rate": 0.0,
                "correct_refusal_count": 0,
                "false_refusal_count": 0,
                "hallucinated_unanswerable_count": 1,
                "total_answerable_questions": 1,
                "total_unanswerable_questions": 1,
                "avg_latency_ms": 5.0,
                "p50_latency_ms": 4.0,
                "p95_latency_ms": 9.0,
                "total_tokens": 120,
                "total_cost_usd": 0.0012,
                "confidence_intervals": {
                    "accuracy": {"mean": 0.5, "lower": 0.0, "upper": 1.0},
                    "grounding": {"mean": 0.75, "lower": 0.5, "upper": 1.0},
                    "hallucination_rate": {"mean": 0.5, "lower": 0.0, "upper": 1.0},
                    "abstention_accuracy": {"mean": 0.5, "lower": 0.0, "upper": 1.0},
                },
                "metrics_by_language": {
                    "en": {
                        "count": 1,
                        "accuracy": 1.0,
                        "avg_grounding": 1.0,
                        "hallucination_rate": 0.0,
                    },
                    "bn": {
                        "count": 1,
                        "accuracy": 0.0,
                        "avg_grounding": 0.5,
                        "hallucination_rate": 1.0,
                    },
                },
                "metrics_by_category": {
                    "factual": {
                        "count": 2,
                        "accuracy": 0.5,
                        "avg_grounding": 0.75,
                        "hallucination_rate": 0.5,
                    }
                },
                "metrics_by_difficulty": {
                    "easy": {
                        "count": 2,
                        "accuracy": 0.5,
                        "avg_grounding": 0.75,
                        "hallucination_rate": 0.5,
                    }
                },
            }
        ],
        "item_evaluations": {
            "model-a": [
                {
                    "qa_id": "qa_xss_1",
                    "language": "en",
                    "category": "factual",
                    "difficulty": "easy",
                    "answerable": True,
                    "question": "What is <script>alert('xss')</script>?",
                    "context": "Safe context with <b>tags</b>.",
                    "reference_answer": "Safe reference & answer",
                    "model_answer": "Answer </script><script>alert(1)</script>",
                    "abstention_outcome": "answered",
                    "semantic_similarity_with_context": 0.9,
                    "judge_verdict": {
                        "verdict": "correct",
                        "is_correct": True,
                        "scores": {"correctness": 1.0, "grounding": 1.0},
                        "reasoning": "Verified <img onerror=alert(1)>",
                        "cited_evidence": ["Safe context"],
                    },
                    "hallucination": {"hallucinated": False, "abstention_outcome": "answered"},
                }
            ]
        },
    }


def test_html_report_generation_contains_metrics_and_escapes_html(tmp_path):
    payload = _sample_payload_with_xss()
    html_text = render_html_report_from_data(payload)

    assert html_text.startswith("<!DOCTYPE html>")
    assert "SAMPLE OUTPUT:" in html_text
    assert "50.0%" in html_text
    assert "0.750" in html_text
    assert "4.0 / 9.0 ms" in html_text
    assert "$0.001200" in html_text
    assert "Failure &amp; Case Inspector" in html_text
    assert "metrics_by_language" not in html_text
    assert "bn" in html_text

    # Raw XSS tags must never appear unescaped in HTML or embedded JSON
    assert "<script>alert(" not in html_text
    assert "</script><script>" not in html_text
    assert "\\u003cscript\\u003ealert" in html_text

    json_file = tmp_path / "run.json"
    json_file.write_text(json.dumps(payload), encoding="utf-8")
    out_html = render_html_report(json_file)
    assert out_html == tmp_path / "run.html"
    assert out_html.exists()
    assert out_html.read_text(encoding="utf-8") == html_text


def test_cli_render_report_and_run_all_html_flag(tmp_path, monkeypatch):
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
            "--no-cache",
            "--html-report",
        ],
    )
    assert res.exit_code == 0, res.output
    json_path = tmp_path / "reports" / "evaluation_report_test.json"
    html_path = tmp_path / "reports" / "evaluation_report_test.html"
    assert json_path.exists()
    assert html_path.exists()
    assert "Model Comparison Charts" in html_path.read_text(encoding="utf-8")

    custom_html = tmp_path / "custom.html"
    res_render = runner.invoke(app, ["render-report", str(json_path), "--output", str(custom_html)])
    assert res_render.exit_code == 0, res_render.output
    assert custom_html.exists()

    res_missing = runner.invoke(app, ["render-report", str(tmp_path / "nope.json")])
    assert res_missing.exit_code == 1


def test_streamlit_dashboard_boots_cleanly():
    repo_root = Path(__file__).resolve().parents[1]
    dashboard_path = repo_root / "app" / "dashboard.py"
    sample_path = repo_root / "reports" / "sample_benchmark_v2.json"
    assert sample_path.exists(), "Committed sample_benchmark_v2.json must exist"

    at = AppTest.from_file(str(dashboard_path)).run(timeout=30)
    assert not at.exception
    assert len(at.title) == 1
    assert "Benchmark Dashboard" in at.title[0].value
    assert len(at.dataframe) >= 2
