# Contributing to LLM Evaluation Harness

Contributions are welcome! Follow these guidelines to keep the codebase clean, typed, and verifiable offline.

## Local Setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Quality Checks

Run all checks locally before opening a pull request:

```bash
ruff check .
ruff format --check .
mypy src
pytest --cov=llm_eval_harness --cov-report=term-missing
```

## Adding a New Provider

1. Subclass `BaseLLMProvider` in `src/llm_eval_harness/providers/` and implement `_send(...)`.
2. Register the provider in `src/llm_eval_harness/providers/registry.py`.
3. Add model pricing (if applicable) in `src/llm_eval_harness/providers/pricing.py`.
4. Add offline unit tests using `httpx.MockTransport` or mocked SDK clients (never make live network calls in `pytest`).

## Adding Benchmark Items

- Append new JSONL items to `data/eval_v2.jsonl` with all required fields: `id`, `question`, `context`, `reference_answer`, `answerable`, `language` (`en`, `bn`, `bn-en`), `category`, and `difficulty`.
- Validate before committing:

```bash
llm-eval validate-data data/eval_v2.jsonl
```
