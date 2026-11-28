from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIVE_PATH = REPO_ROOT / "reports" / "benchmark_v2_live.json"
DEFAULT_SAMPLE_PATH = REPO_ROOT / "reports" / "sample_benchmark_v2.json"

st.set_page_config(
    page_title="LLM Evaluation Harness v2.0",
    page_icon="📊",
    layout="wide",
)


def _fmt_ci(ci: dict[str, Any] | None, *, as_pct: bool = True) -> str:
    if not ci:
        return "n/a"
    scale = 100.0 if as_pct else 1.0
    suffix = "%" if as_pct else ""
    fmt = ".1f" if as_pct else ".3f"
    mean = float(ci.get("mean", 0.0)) * scale
    lo = float(ci.get("lower", 0.0)) * scale
    hi = float(ci.get("upper", 0.0)) * scale
    return f"{mean:{fmt}}{suffix} [{lo:{fmt}}, {hi:{fmt}}]"


def _load_report(uploaded_file: Any) -> tuple[dict[str, Any] | None, str]:
    if uploaded_file is not None:
        return json.loads(uploaded_file.getvalue().decode("utf-8")), uploaded_file.name
    if DEFAULT_LIVE_PATH.exists():
        return json.loads(DEFAULT_LIVE_PATH.read_text(encoding="utf-8")), str(
            DEFAULT_LIVE_PATH.name
        )
    if DEFAULT_SAMPLE_PATH.exists():
        return json.loads(DEFAULT_SAMPLE_PATH.read_text(encoding="utf-8")), str(
            DEFAULT_SAMPLE_PATH.name
        )
    return None, ""


def _build_slice_df(models: list[dict[str, Any]], field: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model in models:
        run_id = model.get("run_id") or model.get("model") or "model"
        for slice_name, metrics in sorted((model.get(field) or {}).items()):
            rows.append(
                {
                    "Model": run_id,
                    "Slice": slice_name,
                    "Count": int(metrics.get("count", 0)),
                    "Accuracy": round(float(metrics.get("accuracy", 0.0)) * 100.0, 1),
                    "Grounding": round(float(metrics.get("avg_grounding", 0.0)), 3),
                    "Hallucination %": round(
                        float(metrics.get("hallucination_rate", 0.0)) * 100.0, 1
                    ),
                    "Abstention Acc %": round(
                        float(metrics.get("abstention_accuracy", 0.0)) * 100.0, 1
                    ),
                }
            )
    return pd.DataFrame(rows)


def _classify_flip(item_a: dict[str, Any], item_b: dict[str, Any]) -> str:
    a_ok = bool((item_a.get("judge_verdict") or {}).get("is_correct")) and not bool(
        (item_a.get("hallucination") or {}).get("hallucinated")
    )
    b_ok = bool((item_b.get("judge_verdict") or {}).get("is_correct")) and not bool(
        (item_b.get("hallucination") or {}).get("hallucinated")
    )
    if a_ok and not b_ok:
        return "A_WINS"
    if b_ok and not a_ok:
        return "B_WINS"
    if a_ok and b_ok:
        return "BOTH_PASS"
    return "BOTH_FAIL"


def main() -> None:
    st.title("LLM Evaluation Harness v2.0 — Benchmark Dashboard")

    with st.sidebar:
        st.header("Run Input")
        uploaded = st.file_uploader("Upload evaluation_report.json", type=["json"])
        st.caption(
            "Defaults to `reports/benchmark_v2_live.json` (or `sample_benchmark_v2.json` fallback)."
        )

    report_data, source_label = _load_report(uploaded)
    if report_data is None:
        st.error(
            "No benchmark report found in `reports/`. Upload an `evaluation_report.json` file."
        )
        return

    if report_data.get("is_sample") or source_label == "sample_benchmark_v2.json":
        st.info(
            report_data.get("sample_note")
            or "Viewing committed sample benchmark output (generated offline with MockProvider)."
        )

    models: list[dict[str, Any]] = report_data.get("models") or []
    item_evaluations: dict[str, list[dict[str, Any]]] = report_data.get("item_evaluations") or {}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", Path(str(report_data.get("dataset_path") or "default")).name)
    c2.metric(
        "Judge Model",
        f"{report_data.get('judge_provider', 'n/a')}/{report_data.get('judge_model', 'n/a')}",
    )
    c3.metric("Candidates", len(models))
    c4.metric(
        "Bootstrap 95% CI",
        f"{report_data.get('bootstrap_resamples', 1000)} resamples (seed={report_data.get('bootstrap_seed', 42)})",
    )

    st.subheader("Model Comparison Summary")
    summary_rows = []
    for m in models:
        cis = m.get("confidence_intervals") or {}
        summary_rows.append(
            {
                "Candidate": m.get("run_id") or m.get("model"),
                "Provider": m.get("provider"),
                "Accuracy (95% CI)": _fmt_ci(cis.get("accuracy"), as_pct=True),
                "Grounding (95% CI)": _fmt_ci(cis.get("grounding"), as_pct=False),
                "Hallucination (95% CI)": _fmt_ci(cis.get("hallucination_rate"), as_pct=True),
                "Abstention Acc (95% CI)": _fmt_ci(cis.get("abstention_accuracy"), as_pct=True),
                "Balanced Abstention %": round(
                    float(m.get("balanced_abstention_accuracy", 0.0)) * 100.0, 1
                ),
                "p50 / p95 Latency (ms)": f"{float(m.get('p50_latency_ms', 0.0)):.1f} / {float(m.get('p95_latency_ms', 0.0)):.1f}",
                "Total Tokens": int(m.get("total_tokens", 0)),
                "Est. Cost ($)": round(float(m.get("total_cost_usd", 0.0)), 6),
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    if models:
        chart_df = pd.DataFrame(
            {
                "Model": [m.get("run_id") or m.get("model") for m in models],
                "Accuracy %": [round(float(m.get("accuracy", 0.0)) * 100.0, 1) for m in models],
                "Grounding %": [
                    round(float(m.get("avg_grounding_score", 0.0)) * 100.0, 1) for m in models
                ],
                "Hallucination %": [
                    round(float(m.get("hallucination_rate", 0.0)) * 100.0, 1) for m in models
                ],
                "Abstention Acc %": [
                    round(float(m.get("abstention_accuracy", 0.0)) * 100.0, 1) for m in models
                ],
            }
        ).set_index("Model")
        st.bar_chart(chart_df)

    st.subheader("Per-Slice Breakdown")
    slice_choice = st.radio(
        "Slice Dimension",
        options=["metrics_by_language", "metrics_by_category", "metrics_by_difficulty"],
        format_func=lambda x: x.replace("metrics_by_", "").title(),
        horizontal=True,
    )
    slice_df = _build_slice_df(models, slice_choice)
    if not slice_df.empty:
        st.dataframe(slice_df, use_container_width=True, hide_index=True)

    st.subheader("Side-by-Side Diff View (Model A vs. Model B)")
    model_names = list(item_evaluations.keys())
    if len(model_names) < 2:
        st.info("Upload or run at least two candidate models to compare diffs side by side.")
        return

    sel_a, sel_b, sel_filter = st.columns(3)
    model_a = sel_a.selectbox("Model A", options=model_names, index=0)
    model_b = sel_b.selectbox("Model B", options=model_names, index=1)
    diff_filter = sel_filter.selectbox(
        "Filter Items",
        options=[
            "Flips Only (Outcome Differs)",
            "Model A Wins / Model B Failed",
            "Model B Wins / Model A Failed",
            "All Items",
            "Both Failed",
        ],
    )

    items_a = {item["qa_id"]: item for item in item_evaluations.get(model_a, [])}
    items_b = {item["qa_id"]: item for item in item_evaluations.get(model_b, [])}
    shared_ids = [qa_id for qa_id in items_a if qa_id in items_b]

    classified = [
        (qa_id, items_a[qa_id], items_b[qa_id], _classify_flip(items_a[qa_id], items_b[qa_id]))
        for qa_id in shared_ids
    ]
    a_wins = sum(1 for _, _, _, status in classified if status == "A_WINS")
    b_wins = sum(1 for _, _, _, status in classified if status == "B_WINS")
    both_fail = sum(1 for _, _, _, status in classified if status == "BOTH_FAIL")
    flips_total = a_wins + b_wins

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Flips", flips_total)
    m2.metric(f"{model_a} Wins", a_wins)
    m3.metric(f"{model_b} Wins", b_wins)
    m4.metric("Both Failed", both_fail)

    lang_values = sorted({items_a[q].get("language", "en") for q in shared_ids})
    lang_filter = st.multiselect("Filter by Language", options=lang_values, default=lang_values)

    for qa_id, row_a, row_b, status in classified:
        if row_a.get("language", "en") not in lang_filter:
            continue
        if diff_filter == "Flips Only (Outcome Differs)" and status not in {"A_WINS", "B_WINS"}:
            continue
        if diff_filter == "Model A Wins / Model B Failed" and status != "A_WINS":
            continue
        if diff_filter == "Model B Wins / Model A Failed" and status != "B_WINS":
            continue
        if diff_filter == "Both Failed" and status != "BOTH_FAIL":
            continue

        tag = {
            "A_WINS": f"FLIP: {model_a} OK vs {model_b} FAIL",
            "B_WINS": f"FLIP: {model_b} OK vs {model_a} FAIL",
            "BOTH_PASS": "BOTH PASS",
            "BOTH_FAIL": "BOTH FAIL",
        }[status]

        label = f"[{qa_id}] ({row_a.get('language', 'en')} / {row_a.get('category', '')}) — {tag}"
        with st.expander(label, expanded=status in {"A_WINS", "B_WINS"}):
            st.markdown(f"**Question:** {row_a.get('question', '')}")
            st.markdown(f"**Context:** {row_a.get('context', '')}")
            st.markdown(f"**Reference Answer:** {row_a.get('reference_answer', '')}")
            col_a, col_b = st.columns(2)
            for col, name, row in ((col_a, model_a, row_a), (col_b, model_b, row_b)):
                jv = row.get("judge_verdict") or {}
                hl = row.get("hallucination") or {}
                scores = jv.get("scores") or {}
                col.markdown(f"#### {name}")
                col.write(
                    f"Verdict: `{jv.get('verdict', 'n/a')}` | "
                    f"Outcome: `{row.get('abstention_outcome', 'n/a')}` | "
                    f"Grounding: `{float(scores.get('grounding', 0.0)):.2f}` | "
                    f"Hallucinated: `{bool(hl.get('hallucinated', False))}`"
                )
                col.markdown(f"**Model Answer:** {row.get('model_answer', '')}")
                col.markdown(f"**Judge Reasoning:** {jv.get('reasoning', '')}")


if __name__ == "__main__":
    main()
