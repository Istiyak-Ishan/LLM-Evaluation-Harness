# Changelog

All notable changes to **LLM Evaluation Harness** are documented in this file.

## [2.0.0] - 2026-11-28

### Added
- **Multi-Provider Async Engine (`src/llm_eval_harness/providers/`):**
  - `BaseLLMProvider` interface returning standardized `LLMResponse` (`text`, `model`, `provider`, `prompt_tokens`, `completion_tokens`, `latency_ms`, `estimated_cost_usd`, `cached`).
  - Backends for `GeminiProvider`, `OpenAICompatibleProvider` (OpenAI, Groq, OpenRouter, custom endpoints), `AnthropicProvider`, `OllamaProvider`, and offline `MockProvider`.
  - YAML-driven `ProviderRegistry` supporting multi-candidate comparison runs and independent judge configuration to prevent self-preference bias.
- **Reliability & Disk Cache (`src/llm_eval_harness/cache/`):**
  - Bounded async concurrency (`asyncio.Semaphore`), request timeouts, exponential backoff with jitter on transient 429/5xx/529 errors, and token cost tracking.
  - SQLite disk-backed response cache under `.cache/eval_cache/` keyed by `(provider, model, prompt_hash, temperature)` with `--use-cache` / `--no-cache` CLI flags.
- **Structured Judge, Abstention Metrics, & Statistical Rigor:**
  - Pydantic-validated JSON judge and hallucination outputs (`scores`, `verdict`, `cited_evidence`, `reasoning`) with resilient JSON extraction fallback and automatic repair retries on malformed output.
  - Abstention breakdown distinguishing `correct_refusal`, `false_refusal`, and `hallucinated_unanswerable` alongside `balanced_abstention_accuracy`.
  - Deterministic bootstrap resampling (`bootstrap_resamples=1000`, `bootstrap_seed=42`) computing 95% confidence intervals for `accuracy`, `grounding`, `hallucination_rate`, and `abstention_accuracy`.
  - Per-slice metrics by `category`, `language`, and `difficulty`, plus `p50`/`p95` latency percentiles and cost totals.
- **v2 Multilingual & Adversarial Benchmark (`data/eval_v2.jsonl`):**
  - 120 curated QA pairs spanning grounded English QA (40), adversarial/unanswerable/conflicting-context/false-premise stress tests (40), and Bangla (`bn`, 20) + Bangla-English code-switched (`bn-en`, 20) grounded QA.
  - `llm-eval validate-data` CLI command verifying schema, duplicate IDs, and slice counts.
- **Reporting, Dashboard, CI, & Containers:**
  - Self-contained HTML report generator (`--html-report` and `llm-eval render-report <run.json>`) with KPI cards, comparison charts, slice tables, and an interactive Failure & Case Inspector.
  - Deployable Streamlit dashboard (`app/dashboard.py`) with Model A vs. Model B side-by-side flip diff view, loading live multi-provider results (`reports/benchmark_v2_live.*`, `configs/benchmark_v2_live.yaml`) with fallback to committed `reports/sample_benchmark_v2.*` artifacts.
  - GitHub Actions CI (`.github/workflows/ci.yml`), Ruff + Mypy enforcement, `--cov-fail-under=80` offline test suite, `Dockerfile`, `docker-compose.yml`, and `Makefile`.

## [0.1.0] - Initial v1 Baseline
- Single-provider Gemini pipeline (`query`, `score`, `metrics`, `report`, `run-all`) over 50 English QA pairs (`data/raw/qa_pairs.json`).
