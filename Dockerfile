FROM python:3.11-slim AS builder

WORKDIR /build

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install ".[dashboard]"


FROM python:3.11-slim AS runtime

WORKDIR /app

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN useradd --create-home --shell /bin/bash appuser

COPY --from=builder /opt/venv /opt/venv
COPY pyproject.toml README.md ./
COPY configs ./configs
COPY data/eval_v2.jsonl ./data/eval_v2.jsonl
COPY app ./app
COPY src ./src
COPY reports/sample_benchmark_v2.json ./reports/sample_benchmark_v2.json
COPY reports/sample_benchmark_v2.html ./reports/sample_benchmark_v2.html

RUN mkdir -p data/raw data/processed reports .cache \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

ENTRYPOINT ["llm-eval"]
CMD ["--help"]
