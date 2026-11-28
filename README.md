# LLM Evaluation Harness v2.0.0

[![CI](https://github.com/Istiyak-Ishan/LLM-Evaluation-Harness/actions/workflows/ci.yml/badge.svg)](https://github.com/Istiyak-Ishan/LLM-Evaluation-Harness/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A multi-provider async evaluation harness for benchmarking LLM **grounding**, **faithfulness**, **abstention calibration**, **latency**, and **cost** across English, Bangla (`bn`), Bangla-English code-switched (`bn-en`), and adversarial unanswerable/conflicting-context slices.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Datasets (EN + BN + Adversarial)"] --> B["Async Multi-Provider Engine (Retries + Disk Cache)"]
    B --> C["Evaluators (Similarity + Structured Judge + Abstention + Bootstrap 95% CI)"]
    C --> D["HTML & Streamlit Reports"]
```

- **Datasets (`data/`):** Preserves the original 50-pair English v1 dataset (`data/raw/qa_pairs.json`) alongside the versioned 120-pair `data/eval_v2.jsonl` benchmark (`40` grounded English, `40` adversarial unanswerable / conflicting-context / false-premise / distractor-grounded, and `40` Bangla & Bangla-English code-switched pairs).
- **Async Multi-Provider Engine (`providers/` + `cache/`):** Unified `BaseLLMProvider` interface for **Google Gemini**, **OpenAI / Groq / OpenRouter** (`OpenAICompatibleProvider`), **Anthropic**, local **Ollama**, and offline **`MockProvider`** with bounded `asyncio.Semaphore` concurrency, request timeouts, exponential backoff with full jitter on `429`/`5xx`/`529`, token cost tracking, and SQLite disk caching under `.cache/eval_cache/`.
- **Evaluators (`scoring/` + `metrics/`):** Pydantic-validated JSON LLM-as-judge and hallucination audits (`scores`, `verdict`, `cited_evidence`, `reasoning`) with repair retries on malformed JSON, independent judge configuration to prevent self-preference bias, abstention classification (`correct_refusal`, `false_refusal`, `hallucinated_unanswerable`), per-slice breakdowns, `p50`/`p95` latency percentiles, and deterministic 1,000-resample 95% bootstrap confidence intervals.
- **Reporting & Explorer (`reporting/` + `app/`):** Generates Markdown, self-contained JSON, standalone interactive HTML (`--html-report` / `llm-eval render-report`), and a Streamlit diff dashboard (`app/dashboard.py`).

---

## 60-Second Zero-Key Quickstart (`MockProvider`)

Verify the full pipeline offline with zero API keys:

```bash
git clone https://github.com/Istiyak-Ishan/LLM-Evaluation-Harness.git
cd LLM-Evaluation-Harness
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 1. Validate the 120-item v2 dataset schema & slice distribution
llm-eval validate-data data/eval_v2.jsonl

# 2. Run multi-model offline evaluation + generate self-contained HTML report
llm-eval run-all --dataset data/eval_v2.jsonl --config configs/mock.yaml --no-cache --html-report

# 3. Explore results interactively in Streamlit (or open reports/evaluation_report.html)
streamlit run app/dashboard.py
```

---

## Live Multi-Provider Run Guide

1. Copy `.env.example` to `.env` and populate only the provider keys you plan to evaluate:

```bash
cp .env.example .env
```

Supported environment variables:

| Provider | Backend Class | Default Base URL / Endpoint | Required Env Var |
|---|---|---|---|
| Google Gemini | `GeminiProvider` | `google-genai` SDK | `GEMINI_API_KEY` |
| OpenAI | `OpenAICompatibleProvider` | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| Groq | `OpenAICompatibleProvider` | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` |
| OpenRouter | `OpenAICompatibleProvider` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| Anthropic | `AnthropicProvider` | `https://api.anthropic.com` | `ANTHROPIC_API_KEY` |
| Local Ollama | `OllamaProvider` | `http://localhost:11434` | None (`OLLAMA_BASE_URL`) |
| Offline Mock | `MockProvider` | In-process | None |

2. Configure candidate models and a separate judge model in `configs/config.yaml` (or pass CLI overrides):

```bash
# Run configured candidates & judge from configs/config.yaml with disk cache + HTML output
llm-eval run-all --dataset data/eval_v2.jsonl --config configs/config.yaml --html-report

# Quick 5-item smoke check against a specific provider/model
llm-eval run-all --test --provider openai --model gpt-4o-mini --judge-provider anthropic --judge-model claude-3-5-haiku-latest

# Render a standalone HTML report from any saved run JSON
llm-eval render-report reports/evaluation_report.json --output reports/run.html
```

---

## Benchmark Results

### 1. Reproducible Offline Smoke Run (`MockProvider` on `data/eval_v2.jsonl`)

> **Note:** The figures below come from the committed offline smoke output ([`reports/sample_benchmark_v2.json`](reports/sample_benchmark_v2.json) / [`reports/sample_benchmark_v2.html`](reports/sample_benchmark_v2.html)) generated using `MockProvider` (`120` items, judge `mock/mock-judge-v1`, `1,000` bootstrap resamples, `seed=42`). They verify end-to-end pipeline, abstention, and CI mechanics—not real LLM capabilities.

| Candidate | Accuracy (95% CI) | Grounding (95% CI) | Hallucination Rate (95% CI) | Abstention Acc (95% CI) | Balanced Abstention | Latency p50 / p95 | Est. Cost |
|---|---|---|---|---|---|---|---|
| `mock-faithful` (`mock-faithful-v1`) | 65.8% `[57.5, 73.3]` | 0.892 `[0.839, 0.940]` | 18.2% `[6.8, 29.5]` | 71.7% `[63.3, 79.2]` | 73.8% | 0.1 / 0.2 ms | $0.000000 |
| `mock-hallucinator` (`mock-hallucinator-v1`) | 35.8% `[27.5, 45.0]` | 0.441 `[0.360, 0.518]` | 100.0% `[100.0, 100.0]` | 63.3% `[55.0, 70.8]` | 50.0% | 0.1 / 0.5 ms | $0.000000 |

### 2. Live Multi-Provider Benchmark (`data/eval_v2.jsonl`)

> **Verified Live Run:** Executed with [`configs/benchmark_v2_live.yaml`](configs/benchmark_v2_live.yaml) across `120` QA pairs (`en`, `bn`, `bn-en`, and adversarial/unanswerable stress tests), scored by an independent local judge (`ollama/qwen2.5-coder:7b`, `437,996` judge tokens, `0` JSON fallback errors) with `1,000` bootstrap resamples (`seed=42`). Saved outputs: [`reports/benchmark_v2_live.json`](reports/benchmark_v2_live.json) & [`reports/benchmark_v2_live.html`](reports/benchmark_v2_live.html).

| Candidate | Provider / Model | Accuracy (95% CI) | Grounding (95% CI) | Hallucination Rate (95% CI) | Abstention Acc (95% CI) | Balanced Abstention | Latency p50 / p95 | Est. / Cached Cost |
|---|---|---|---|---|---|---|---|---|
| `gemini-flash-lite` | `gemini` (`gemini-flash-lite-latest`) | **95.8%** `[91.7, 99.2]` | 0.875 `[0.817, 0.933]` | 65.9% `[52.3, 79.6]` | 75.8% `[68.3, 82.5]` | 78.7% | 0.0 / 0.0 ms (cached) | `$0.000000` (`$0.003386` cached) |
| `groq-gpt-oss-20b` | `groq` (`openai/gpt-oss-20b`) | 95.0% `[90.0, 98.3]` | **0.992** `[0.975, 1.000]` | 65.9% `[52.3, 79.6]` | 75.8% `[68.3, 82.5]` | **90.7%** | 0.0 / 0.0 ms (cached) | `$0.000000` (240 cached) |
| `ollama-qwen2.5-3b` | `ollama` (`qwen2.5:3b` local) | 93.3% `[89.2, 97.5]` | 0.900 `[0.850, 0.950]` | 65.9% `[52.3, 79.6]` | 75.0% `[67.5, 81.7]` | 79.4% | 716.7 / 2401.1 ms | `$0.000000` (local GPU) |

**Per-Slice Accuracy & Refusal Breakdown:**

| Candidate | `en` (80) | `bn` (20) | `bn-en` (20) | `adversarial` (38) | Correct Refusal Rate | False Refusal Rate | Tokens (In / Out) |
|---|---|---|---|---|---|---|---|
| `gemini-flash-lite` | 95.0% | **100.0%** | 95.0% | **97.4%** | **86.4%** | 29.0% | 15,612 / 7,385 |
| `groq-gpt-oss-20b` | 95.0% | 95.0% | 95.0% | 92.1% | 84.1% | **2.6%** | 33,048 / 67,953 |
| `ollama-qwen2.5-3b` | 92.5% | 95.0% | 95.0% | 89.5% | 77.3% | 18.4% | 24,247 / 10,279 |

---

## Streamlit Community Cloud Deployment

`app/dashboard.py` loads [`reports/benchmark_v2_live.json`](reports/benchmark_v2_live.json) by default (falling back to [`reports/sample_benchmark_v2.json`](reports/sample_benchmark_v2.json), zero API keys required) and lets visitors upload any custom `evaluation_report.json` to inspect slices and Model A vs. Model B flips.

1. Push this repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/), click **New app**, and select this repository and branch.
3. Set **Main file path** to `app/dashboard.py`.
4. Streamlit Cloud automatically installs `app/requirements.txt` (`streamlit`, `pandas`), keeping deployment lightweight with zero heavy ML packages or secrets needed.

---

## Docker & Developer Workflow

### Docker Compose (`eval` & `dashboard` profiles)

```bash
# Build image
docker build -t llm-eval-harness:2.0.0 .

# Run zero-key v2 evaluation via the eval profile
docker compose --profile eval run --rm eval

# Serve the interactive Streamlit dashboard at http://localhost:8501
docker compose --profile dashboard up dashboard
```

### Makefile & Quality Checks

On Linux/macOS/Git Bash (`Makefile` targets) or directly inside `.venv`:

```bash
make install      # pip install -e ".[dev]"
make lint         # ruff check . && ruff format --check .
make typecheck    # mypy src
make test         # pytest --cov=llm_eval_harness --cov-report=term-missing (>=80% gate)
make eval-mock    # full v2 offline benchmark + HTML report
make dashboard    # launch Streamlit explorer on port 8501
make docker-build # build production container image
```

---

## Project Structure

```text
├── .github/workflows/ci.yml            # Python 3.11 & 3.12 CI (ruff, mypy, pytest, smoke run)
├── app/
│   ├── dashboard.py                    # Streamlit comparison & side-by-side flip diff explorer
│   └── requirements.txt                # Lightweight Streamlit Cloud dependencies
├── configs/
│   ├── benchmark_v2_live.yaml          # Live 3-provider v2 benchmark (Gemini + Groq + Ollama)
│   ├── config.yaml                     # Default multi-provider & judge configuration
│   └── mock.yaml                       # Zero-key offline multi-model comparison config
├── data/
│   ├── eval_v2.jsonl                   # 120-pair v2 benchmark (EN + BN + BN-EN + Adversarial)
│   └── raw/                            # v1 50-pair dataset target (via generate_dataset.py)
├── reports/
│   ├── benchmark_v2_live.json          # Verified live 3-provider v2 benchmark output
│   ├── benchmark_v2_live.html          # Standalone HTML report for the live benchmark
│   ├── sample_benchmark_v2.json        # Committed sample v2 run output
│   └── sample_benchmark_v2.html        # Committed standalone HTML report
├── src/llm_eval_harness/
│   ├── cache/                          # SQLite disk cache keyed by (provider, model, hash, temp)
│   ├── cli/                            # Typer CLI (validate-data, query, score, metrics, report, render-report, run-all)
│   ├── config/                         # Pydantic settings, YAML config loader, typed exceptions
│   ├── data/                           # v1/v2 dataset schemas, loader, validator, v1 generator
│   ├── llm_clients/                    # UsageTracker + backward-compatible GeminiClient shim
│   ├── metrics/                        # Bootstrap 95% CIs, slice metrics, latency percentiles
│   ├── providers/                      # BaseLLMProvider, Gemini, OpenAICompatible, Anthropic, Ollama, Mock, Registry, Pricing
│   ├── query_engine/                   # Bounded-concurrency async batch runner
│   ├── reporting/                      # Markdown/JSON generator & self-contained HTML report renderer
│   └── scoring/                        # Semantic similarity, structured JSON judge, hallucination & abstention audit
├── tests/                              # Offline pytest suite (>=80% coverage enforced)
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── CHANGELOG.md
├── CONTRIBUTING.md
└── pyproject.toml
```
