# LLM Evaluation Harness

A Python pipeline that evaluates LLM answer quality across two dimensions: **grounding** (does context improve answers?) and **faithfulness** (does the model hallucinate when it shouldn't?). Built end-to-end — dataset generation, async batch querying, multi-method scoring, and automated reporting — using Google's Gemini API.

## Key Results

Evaluated on 50 hand-crafted QA pairs across 5 categories (factual, reasoning, numerical, open-ended, out-of-context):

| Metric | Result |
|---|---|
| Overall Accuracy | 84% |
| Hallucination Rate | 0% |
| Avg. Similarity (No Context → With Context) | 0.34 → 0.63 |
| Weakest Category | Numerical (40% accuracy) |

**Key finding:** the model reliably refuses to answer when context doesn't support it (0% hallucination on 10 trick questions), but struggles specifically with numerical reasoning even when given supporting context — a gap that wouldn't be visible from overall accuracy alone.

## How It Works

```
50 QA Pairs → Query LLM (with/without context) → Score Answers → Compute Metrics → Generate Report
```

1. **Query** — Each question is sent to Gemini twice: once with no context, once with the supporting context. Responses are cached to avoid re-querying on reruns.
2. **Score** — Each answer is evaluated three ways:
   - **Semantic similarity** (sentence-transformers, cosine similarity vs. ground truth)
   - **LLM-as-judge** (Gemini grades its own answer for correctness)
   - **Hallucination detection** (checks if the model correctly refuses to answer unsupported questions)
3. **Report** — Scores are aggregated into accuracy/hallucination metrics and a Markdown report.

## Tech Stack

- **LLM:** Google Gemini (`gemini-flash-lite-latest`)
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **CLI:** Typer
- **Validation:** Pydantic
- **Testing:** pytest, pytest-asyncio, pytest-cov
- **Rate limiting:** custom async throttling (`tenacity` retry/backoff)

## Setup

```bash
git clone <your-repo-url>
cd llm-eval-harness
python -m venv venv
venv\Scripts\activate          # Windows
pip install -e .
```

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_key_here
```

Get a free key at https://aistudio.google.com/apikey

## Usage

Run the full pipeline (query → score → metrics → report) in one command:

```bash
python -m llm_eval_harness.cli.main run-all
```

Or run individual steps:

```bash
python -m llm_eval_harness.cli.main query    # query the LLM
python -m llm_eval_harness.cli.main score    # score saved results
python -m llm_eval_harness.cli.main metrics  # compute accuracy/hallucination metrics
python -m llm_eval_harness.cli.main report   # generate the Markdown report
```

Add `--test` to any command to run on a 5-question sample instead of the full 50 (useful for quick verification before burning API quota on a full run).

Results are written to `data/processed/` (raw responses, scores) and `reports/` (metrics summary, final report).

## Testing

```bash
pytest tests/ -v
```

23 tests covering the scoring logic (semantic similarity, LLM judge parsing, hallucination detection) and metrics calculations. The LLM judge is tested with a mocked client so tests run instantly with zero API cost.

Check coverage:

```bash
pytest tests/ --cov=src/llm_eval_harness --cov-report=term-missing
```

Core scoring/metrics logic is at 100% coverage. Orchestration code (batch runner, CLI, report generation) is verified through manual integration runs rather than unit tests, since it primarily wraps I/O and external API calls.

## Project Structure

```
src/llm_eval_harness/
├── cli/              # Typer CLI entrypoint
├── config/           # Settings, logging, exceptions
├── data/              # QA dataset schema, generation, loading
├── llm_clients/       # Gemini API client, usage tracking
├── query_engine/      # Async batch runner, response cache
├── scoring/           # Similarity, LLM-judge, hallucination detection, aggregation
├── metrics/           # Accuracy/hallucination rate calculation
└── reporting/         # Markdown report generation

tests/                 # Unit tests (pytest)
data/raw/              # Source QA pairs
data/processed/        # Query results, scores (generated)
reports/               # Metrics summary, final report (generated)
```

## Known Limitations

- Numerical reasoning is the model's weakest category (40% accuracy) — see `reports/evaluation_report.md` for details.
- Hallucination detection uses keyword matching on refusal phrases rather than a more robust semantic check; edge-case phrasings could be misclassified.
- Free-tier Gemini rate limits require sequential (non-parallel) API calls, so a full 50-question run takes several minutes.