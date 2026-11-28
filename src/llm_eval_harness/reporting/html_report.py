import html
import json
from pathlib import Path
from typing import Any


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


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


def _safe_embed_json(data: Any) -> str:
    raw = json.dumps(data, ensure_ascii=False)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _render_kpi_cards(models: list[dict[str, Any]]) -> str:
    sections = []
    for model in models:
        run_id = _esc(model.get("run_id") or model.get("model") or "default")
        provider_model = _esc(f"{model.get('provider', 'unknown')}/{model.get('model', 'unknown')}")
        cis = model.get("confidence_intervals") or {}
        acc_ci = _fmt_ci(cis.get("accuracy"), as_pct=True)
        grd_ci = _fmt_ci(cis.get("grounding"), as_pct=False)
        hal_ci = _fmt_ci(cis.get("hallucination_rate"), as_pct=True)
        abs_ci = _fmt_ci(cis.get("abstention_accuracy"), as_pct=True)
        p50 = float(model.get("p50_latency_ms", 0.0))
        p95 = float(model.get("p95_latency_ms", 0.0))
        cost = float(model.get("total_cost_usd", 0.0))
        tokens = int(model.get("total_tokens", 0))

        sections.append(
            f"""
            <div class="model-kpi-block">
              <div class="model-header">
                <h3>{run_id}</h3>
                <span class="badge">{provider_model}</span>
              </div>
              <div class="kpi-grid">
                <div class="kpi-card">
                  <div class="kpi-label">Accuracy (95% CI)</div>
                  <div class="kpi-value">{_esc(_fmt_pct(float(model.get("accuracy", 0.0))))}</div>
                  <div class="kpi-sub">{_esc(acc_ci)}</div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">Grounding (95% CI)</div>
                  <div class="kpi-value">{float(model.get("avg_grounding_score", 0.0)):.3f}</div>
                  <div class="kpi-sub">{_esc(grd_ci)}</div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">Hallucination Rate (95% CI)</div>
                  <div class="kpi-value warn">{_esc(_fmt_pct(float(model.get("hallucination_rate", 0.0))))}</div>
                  <div class="kpi-sub">{_esc(hal_ci)}</div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">Abstention Accuracy (95% CI)</div>
                  <div class="kpi-value">{_esc(_fmt_pct(float(model.get("abstention_accuracy", 0.0))))}</div>
                  <div class="kpi-sub">{_esc(abs_ci)}</div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">Latency p50 / p95</div>
                  <div class="kpi-value">{p50:.1f} / {p95:.1f} ms</div>
                  <div class="kpi-sub">avg {float(model.get("avg_latency_ms", 0.0)):.1f} ms</div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">Estimated Cost</div>
                  <div class="kpi-value">${cost:.6f}</div>
                  <div class="kpi-sub">{tokens:,} tokens</div>
                </div>
              </div>
            </div>
            """
        )
    return "\n".join(sections)


def _render_comparison_charts(models: list[dict[str, Any]]) -> str:
    palette = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706"]
    metrics = [
        ("Accuracy", lambda m: float(m.get("accuracy", 0.0)) * 100.0, "%"),
        ("Grounding", lambda m: float(m.get("avg_grounding_score", 0.0)) * 100.0, "%"),
        ("Abstention Acc", lambda m: float(m.get("abstention_accuracy", 0.0)) * 100.0, "%"),
        (
            "Correct Refusal",
            lambda m: float(m.get("correct_refusal_rate", 0.0)) * 100.0,
            "%",
        ),
        (
            "Hallucination (Unans.)",
            lambda m: float(m.get("hallucination_rate", 0.0)) * 100.0,
            "%",
        ),
    ]

    legend = "".join(
        f'<span class="legend-item"><span class="swatch" style="background:{palette[i % len(palette)]}"></span>'
        f"{_esc(m.get('run_id') or m.get('model') or f'model-{i}')}</span>"
        for i, m in enumerate(models)
    )

    groups_html = []
    for label, extractor, unit in metrics:
        bars = []
        for idx, m in enumerate(models):
            val = max(0.0, min(100.0, extractor(m)))
            color = palette[idx % len(palette)]
            name = _esc(m.get("run_id") or m.get("model") or f"model-{idx}")
            bars.append(
                f'<div class="bar-row" title="{name}: {val:.1f}{unit}">'
                f'<span class="bar-name">{name}</span>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{val:.1f}%;background:{color}"></div></div>'
                f'<span class="bar-num">{val:.1f}{unit}</span>'
                f"</div>"
            )
        groups_html.append(
            f'<div class="chart-group"><div class="chart-group-title">{_esc(label)}</div>{"".join(bars)}</div>'
        )

    lang_keys = sorted({k for m in models for k in (m.get("metrics_by_language") or {})})
    lang_groups = []
    for lang in lang_keys:
        bars = []
        for idx, m in enumerate(models):
            sl = (m.get("metrics_by_language") or {}).get(lang)
            val = float(sl.get("accuracy", 0.0)) * 100.0 if sl else 0.0
            color = palette[idx % len(palette)]
            name = _esc(m.get("run_id") or m.get("model") or f"model-{idx}")
            bars.append(
                f'<div class="bar-row">'
                f'<span class="bar-name">{name}</span>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{val:.1f}%;background:{color}"></div></div>'
                f'<span class="bar-num">{val:.1f}%</span>'
                f"</div>"
            )
        lang_groups.append(
            f'<div class="chart-group"><div class="chart-group-title">Language: {_esc(lang)}</div>{"".join(bars)}</div>'
        )

    return f"""
    <div class="card">
      <div class="section-head">
        <h2>Model Comparison Charts</h2>
        <div class="legend">{legend}</div>
      </div>
      <div class="charts-grid">
        {"".join(groups_html)}
        {"".join(lang_groups)}
      </div>
    </div>
    """


def _render_slice_tables(models: list[dict[str, Any]]) -> str:
    def _build_table(title: str, field: str) -> str:
        keys = sorted({k for m in models for k in (m.get(field) or {})})
        if not keys:
            return ""
        head_cols = "".join(
            f"<th>{_esc(m.get('run_id') or m.get('model') or 'model')}</th>" for m in models
        )
        rows = []
        for key in keys:
            cells = []
            for m in models:
                sl = (m.get(field) or {}).get(key)
                if sl:
                    cells.append(
                        f"<td><strong>{float(sl['accuracy']) * 100:.1f}%</strong> acc · "
                        f"{float(sl['avg_grounding']):.2f} grd · "
                        f"{float(sl['hallucination_rate']) * 100:.1f}% hal "
                        f"<span class='muted'>(n={int(sl['count'])})</span></td>"
                    )
                else:
                    cells.append("<td>—</td>")
            rows.append(f"<tr><td><code>{_esc(key)}</code></td>{''.join(cells)}</tr>")
        return f"""
        <div class="slice-block">
          <h3>{_esc(title)}</h3>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Slice</th>{head_cols}</tr></thead>
              <tbody>{"".join(rows)}</tbody>
            </table>
          </div>
        </div>
        """

    # Answerable vs Adversarial summary table
    abstention_rows = []
    for m in models:
        run_id = _esc(m.get("run_id") or m.get("model") or "model")
        abstention_rows.append(
            f"<tr>"
            f"<td><strong>{run_id}</strong></td>"
            f"<td>{int(m.get('total_answerable_questions', 0))}</td>"
            f"<td>{int(m.get('total_unanswerable_questions', 0))}</td>"
            f"<td>{float(m.get('correct_refusal_rate', 0.0)) * 100:.1f}% ({int(m.get('correct_refusal_count', 0))})</td>"
            f"<td>{float(m.get('false_refusal_rate', 0.0)) * 100:.1f}% ({int(m.get('false_refusal_count', 0))})</td>"
            f"<td>{float(m.get('hallucination_rate', 0.0)) * 100:.1f}% ({int(m.get('hallucinated_unanswerable_count', 0))})</td>"
            f"<td>{float(m.get('balanced_abstention_accuracy', 0.0)) * 100:.1f}%</td>"
            f"</tr>"
        )

    abstention_html = f"""
    <div class="slice-block">
      <h3>Answerable vs. Adversarial / Unanswerable Breakdown</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Candidate</th><th>Answerable</th><th>Unanswerable</th>
              <th>Correct Refusal</th><th>False Refusal</th>
              <th>Hallucinated (Unans.)</th><th>Balanced Abstention</th>
            </tr>
          </thead>
          <tbody>{"".join(abstention_rows)}</tbody>
        </table>
      </div>
    </div>
    """

    return f"""
    <div class="card">
      <h2>Per-Slice Breakdowns</h2>
      {abstention_html}
      {_build_table("By Language (en / bn / bn-en)", "metrics_by_language")}
      {_build_table("By Difficulty", "metrics_by_difficulty")}
      {_build_table("By Category", "metrics_by_category")}
    </div>
    """


def _flatten_cases(item_evaluations: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for model_name, items in item_evaluations.items():
        for item in items:
            jv = item.get("judge_verdict") or {}
            hl = item.get("hallucination") or {}
            scores = jv.get("scores") or {}
            cases.append(
                {
                    "model_run": model_name,
                    "qa_id": item.get("qa_id", ""),
                    "language": item.get("language", "en"),
                    "category": item.get("category", ""),
                    "difficulty": item.get("difficulty", ""),
                    "answerable": bool(item.get("answerable", True)),
                    "verdict": jv.get("verdict", "unknown"),
                    "is_correct": bool(jv.get("is_correct", False)),
                    "hallucinated": bool(hl.get("hallucinated", False)),
                    "abstention_outcome": item.get(
                        "abstention_outcome", hl.get("abstention_outcome", "")
                    ),
                    "grounding": float(scores.get("grounding", 0.0)),
                    "correctness": float(scores.get("correctness", 0.0)),
                    "sim_with_ctx": float(item.get("semantic_similarity_with_context", 0.0)),
                    "question": item.get("question", ""),
                    "context": item.get("context", ""),
                    "reference_answer": item.get("reference_answer", ""),
                    "model_answer": item.get("model_answer", ""),
                    "judge_reasoning": jv.get("reasoning", ""),
                    "cited_evidence": jv.get("cited_evidence") or [],
                }
            )
    return cases


def render_html_report_from_data(report_data: dict[str, Any], *, title: str | None = None) -> str:
    """Render a self-contained static HTML evaluation report from report JSON data."""
    models = report_data.get("models") or []
    item_evals = report_data.get("item_evaluations") or {}
    cases = _flatten_cases(item_evals)

    page_title = _esc(title or "LLM Evaluation Harness — Benchmark Report")
    dataset_path = _esc(report_data.get("dataset_path") or "default")
    judge_label = _esc(
        f"{report_data.get('judge_provider', 'unknown')}/{report_data.get('judge_model', 'unknown')}"
    )
    generated_at = _esc(report_data.get("generated_at") or "")
    n_resamples = int(report_data.get("bootstrap_resamples", 1000))
    seed = int(report_data.get("bootstrap_seed", 42))

    sample_banner = ""
    if report_data.get("is_sample"):
        note = _esc(
            report_data.get("sample_note")
            or "Sample benchmark output generated offline via MockProvider for demonstration."
        )
        sample_banner = f'<div class="sample-banner"><strong>SAMPLE OUTPUT:</strong> {note}</div>'

    model_options = "".join(
        f'<option value="{_esc(m)}">{_esc(m)}</option>'
        for m in sorted({c["model_run"] for c in cases})
    )
    lang_options = "".join(
        f'<option value="{_esc(lang)}">{_esc(lang)}</option>'
        for lang in sorted({c["language"] for c in cases})
    )
    cat_options = "".join(
        f'<option value="{_esc(cat)}">{_esc(cat)}</option>'
        for cat in sorted({c["category"] for c in cases})
    )

    embedded_cases_json = _safe_embed_json(cases)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{page_title}</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --text: #0f172a;
    --muted: #64748b;
    --border: #e2e8f0;
    --accent: #2563eb;
    --ok: #059669;
    --warn: #dc2626;
    --amber: #d97706;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; padding: 24px 20px 64px; }}
  header {{ margin-bottom: 20px; }}
  h1 {{ margin: 0 0 8px; font-size: 1.75rem; }}
  h2 {{ margin: 0 0 14px; font-size: 1.2rem; }}
  h3 {{ margin: 0 0 10px; font-size: 1rem; }}
  .meta-strip {{
    display: flex; flex-wrap: wrap; gap: 12px; font-size: 0.875rem; color: var(--muted);
  }}
  .meta-pill {{
    background: var(--card); border: 1px solid var(--border); border-radius: 999px;
    padding: 4px 12px;
  }}
  .sample-banner {{
    background: #eff6ff; border: 1px solid #bfdbfe; color: #1e40af;
    border-radius: 10px; padding: 10px 14px; margin-bottom: 16px; font-size: 0.9rem;
  }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px 20px; margin-bottom: 20px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
  }}
  .model-kpi-block {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 20px; margin-bottom: 16px;
  }}
  .model-header {{ display: flex; align-items: center; gap: 10px; margin-bottom: 12px; }}
  .badge {{
    background: #f1f5f9; border: 1px solid var(--border); border-radius: 6px;
    padding: 2px 8px; font-size: 0.8rem; font-family: ui-monospace, monospace; color: var(--muted);
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px;
  }}
  .kpi-card {{
    background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 12px;
  }}
  .kpi-label {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }}
  .kpi-value {{ font-size: 1.35rem; font-weight: 700; margin: 4px 0 2px; }}
  .kpi-value.warn {{ color: var(--warn); }}
  .kpi-sub {{ font-size: 0.78rem; color: var(--muted); font-family: ui-monospace, monospace; }}
  .section-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 0.85rem; }}
  .legend-item {{ display: inline-flex; align-items: center; gap: 6px; }}
  .swatch {{ width: 12px; height: 12px; border-radius: 3px; display: inline-block; }}
  .charts-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }}
  .chart-group {{ background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 12px; }}
  .chart-group-title {{ font-weight: 600; font-size: 0.9rem; margin-bottom: 8px; }}
  .bar-row {{ display: grid; grid-template-columns: 120px 1fr 56px; align-items: center; gap: 8px; margin: 6px 0; font-size: 0.8rem; }}
  .bar-name {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .bar-track {{ height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .bar-num {{ text-align: right; font-family: ui-monospace, monospace; }}
  .slice-block {{ margin-top: 16px; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
  th {{ background: #f8fafc; font-weight: 600; color: #334155; }}
  .muted {{ color: var(--muted); }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; align-items: center; }}
  .filters select, .filters input {{
    padding: 6px 10px; border: 1px solid var(--border); border-radius: 8px; background: #fff; font-size: 0.86rem;
  }}
  .filters input {{ min-width: 220px; flex: 1; }}
  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 600;
  }}
  .pill-ok {{ background: #dcfce7; color: #166534; }}
  .pill-bad {{ background: #fee2e2; color: #991b1b; }}
  .pill-ref {{ background: #fef3c7; color: #92400e; }}
  .case-row {{ cursor: pointer; }}
  .case-row:hover {{ background: #f8fafc; }}
  .detail-row {{ background: #f8fafc; }}
  .detail-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; padding: 8px 4px; }}
  .detail-box {{ background: #fff; border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 0.84rem; }}
  .detail-title {{ font-size: 0.75rem; font-weight: 700; text-transform: uppercase; color: var(--muted); margin-bottom: 4px; }}
  pre {{ margin: 0; white-space: pre-wrap; font-family: inherit; }}
</style>
</head>
<body>
<div class="container">
  <header>
    {sample_banner}
    <h1>{page_title}</h1>
    <div class="meta-strip">
      <span class="meta-pill"><strong>Dataset:</strong> <code>{dataset_path}</code></span>
      <span class="meta-pill"><strong>Judge:</strong> <code>{judge_label}</code></span>
      <span class="meta-pill"><strong>Bootstrap:</strong> 95% CI ({n_resamples} resamples, seed={seed})</span>
      <span class="meta-pill"><strong>Generated:</strong> {generated_at}</span>
    </div>
  </header>

  <section>
    {_render_kpi_cards(models)}
  </section>

  {_render_comparison_charts(models)}
  {_render_slice_tables(models)}

  <section class="card">
    <div class="section-head">
      <h2>Failure &amp; Case Inspector</h2>
      <span id="case-count" class="muted"></span>
    </div>
    <div class="filters">
      <select id="filter-model"><option value="">All Models</option>{model_options}</select>
      <select id="filter-lang"><option value="">All Languages</option>{lang_options}</select>
      <select id="filter-cat"><option value="">All Categories</option>{cat_options}</select>
      <select id="filter-verdict">
        <option value="">All Outcomes</option>
        <option value="failures">Failures Only (Incorrect / Hallucinated / False Refusal)</option>
        <option value="correct">Verdict: correct</option>
        <option value="incorrect">Verdict: incorrect</option>
        <option value="refused">Verdict: refused</option>
        <option value="hallucinated_unanswerable">Outcome: hallucinated_unanswerable</option>
        <option value="false_refusal">Outcome: false_refusal</option>
        <option value="correct_refusal">Outcome: correct_refusal</option>
      </select>
      <input id="filter-search" type="search" placeholder="Search ID, question, answer, reasoning..." />
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>ID</th><th>Model</th><th>Lang</th><th>Category</th>
            <th>Verdict</th><th>Outcome</th><th>Grounding</th><th>Question</th>
          </tr>
        </thead>
        <tbody id="case-tbody"></tbody>
      </table>
    </div>
  </section>
</div>

<script id="eval-data" type="application/json">{embedded_cases_json}</script>
<script>
(function () {{
  const dataEl = document.getElementById("eval-data");
  const allCases = JSON.parse(dataEl.textContent || "[]");
  const tbody = document.getElementById("case-tbody");
  const countEl = document.getElementById("case-count");
  const fModel = document.getElementById("filter-model");
  const fLang = document.getElementById("filter-lang");
  const fCat = document.getElementById("filter-cat");
  const fVerdict = document.getElementById("filter-verdict");
  const fSearch = document.getElementById("filter-search");

  function pillClass(c) {{
    if (c.hallucinated || !c.is_correct) return "pill pill-bad";
    if (c.abstention_outcome === "correct_refusal") return "pill pill-ref";
    return "pill pill-ok";
  }}

  function addBox(parent, title, text) {{
    const box = document.createElement("div");
    box.className = "detail-box";
    const h = document.createElement("div");
    h.className = "detail-title";
    h.textContent = title;
    const pre = document.createElement("pre");
    pre.textContent = text || "—";
    box.appendChild(h);
    box.appendChild(pre);
    parent.appendChild(box);
  }}

  function render() {{
    const m = fModel.value;
    const l = fLang.value;
    const cat = fCat.value;
    const v = fVerdict.value;
    const q = fSearch.value.trim().toLowerCase();

    const filtered = allCases.filter((c) => {{
      if (m && c.model_run !== m) return false;
      if (l && c.language !== l) return false;
      if (cat && c.category !== cat) return false;
      if (v === "failures" && c.is_correct && !c.hallucinated) return false;
      else if (v && v !== "failures" && c.verdict !== v && c.abstention_outcome !== v) return false;
      if (q) {{
        const hay = (c.qa_id + " " + c.question + " " + c.model_answer + " " + c.judge_reasoning).toLowerCase();
        if (!hay.includes(q)) return false;
      }}
      return true;
    }});

    countEl.textContent = "Showing " + filtered.length + " of " + allCases.length + " cases (click row to expand)";
    tbody.innerHTML = "";

    filtered.forEach((c) => {{
      const tr = document.createElement("tr");
      tr.className = "case-row";

      const cells = [
        c.qa_id,
        c.model_run,
        c.language,
        c.category,
        null,
        c.abstention_outcome,
        Number(c.grounding || 0).toFixed(2),
        c.question.length > 90 ? c.question.slice(0, 90) + "..." : c.question
      ];

      cells.forEach((val, idx) => {{
        const td = document.createElement("td");
        if (idx === 4) {{
          const span = document.createElement("span");
          span.className = pillClass(c);
          span.textContent = c.verdict + (c.is_correct ? " (OK)" : " (FAIL)");
          td.appendChild(span);
        }} else {{
          td.textContent = val;
        }}
        tr.appendChild(td);
      }});

      const detailTr = document.createElement("tr");
      detailTr.className = "detail-row";
      detailTr.style.display = "none";
      const detailTd = document.createElement("td");
      detailTd.colSpan = 8;
      const grid = document.createElement("div");
      grid.className = "detail-grid";
      addBox(grid, "Question", c.question);
      addBox(grid, "Context", c.context);
      addBox(grid, "Reference Answer", c.reference_answer);
      addBox(grid, "Model Answer", c.model_answer);
      addBox(
        grid,
        "Judge Reasoning & Evidence",
        (c.judge_reasoning || "") + (c.cited_evidence && c.cited_evidence.length ? "\\n\\nCited Evidence:\\n- " + c.cited_evidence.join("\\n- ") : "")
      );
      detailTd.appendChild(grid);
      detailTr.appendChild(detailTd);

      tr.addEventListener("click", () => {{
        detailTr.style.display = detailTr.style.display === "none" ? "table-row" : "none";
      }});

      tbody.appendChild(tr);
      tbody.appendChild(detailTr);
    }});
  }}

  [fModel, fLang, fCat, fVerdict].forEach((el) => el.addEventListener("change", render));
  fSearch.addEventListener("input", render);
  render();
}})();
</script>
</body>
</html>
"""


def render_html_report(
    json_path: str | Path,
    output_path: str | Path | None = None,
    *,
    title: str | None = None,
) -> Path:
    """Load an evaluation_report.json file and render a self-contained HTML report."""
    source = Path(json_path)
    report_data = json.loads(source.read_text(encoding="utf-8"))
    target = Path(output_path) if output_path else source.with_suffix(".html")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        render_html_report_from_data(report_data, title=title),
        encoding="utf-8",
    )
    return target
