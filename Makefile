# Cross-platform developer Makefile (Linux/macOS/Git Bash; on Windows without Make, run the commands inside .venv/Scripts/)
VENV_BIN := $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts,.venv/bin)
PYTHON ?= $(if $(wildcard $(VENV_BIN)/python*),$(VENV_BIN)/python,python)

.PHONY: help install lint typecheck test eval-mock dashboard docker-build

help: ## Show available targets
	@echo "Targets: install | lint | typecheck | test | eval-mock | dashboard | docker-build"

install: ## Install editable package with dev and dashboard dependencies
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

lint: ## Run ruff linter and format check
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

typecheck: ## Run mypy static type checker on src/
	$(PYTHON) -m mypy src

test: ## Run offline pytest suite with >=80% coverage gate
	$(PYTHON) -m pytest --cov=llm_eval_harness --cov-report=term-missing

eval-mock: ## Run zero-key v2 benchmark with MockProvider and render HTML report
	$(PYTHON) -m llm_eval_harness.cli.main run-all --dataset data/eval_v2.jsonl --config configs/mock.yaml --no-cache --html-report

dashboard: ## Launch interactive Streamlit comparison dashboard on port 8501
	$(PYTHON) -m streamlit run app/dashboard.py --server.port 8501

docker-build: ## Build production container image
	docker build -t llm-eval-harness:2.0.0 .
