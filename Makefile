# Common tasks. `make help` lists them.
.DEFAULT_GOAL := help
.PHONY: help install install-all dev test lint format typecheck api worker app \
        synth synth-validate prepare-layoutlm train-layoutlm train-donut eval \
        docker up down clean init-db

PY ?= python
PYTEST ?= $(PY) -m pytest

help:  ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package with the light extras (no PyTorch)
	$(PY) -m pip install -e ".[pdf,cv,app,dev]"

install-all:  ## Install everything, including PyTorch, OCR and the VLM client
	$(PY) -m pip install -e ".[pdf,cv,ocr,ml,vlm,worker,db,app,synth,dev]"

dev: install  ## Alias for install

test:  ## Run the test suite
	$(PYTEST)

test-cov:  ## Run tests with a coverage report
	$(PYTEST) --cov=invoiceiq --cov-report=term-missing

lint:  ## Lint and check formatting with ruff
	$(PY) -m ruff check src tests synth training evaluation app scripts
	$(PY) -m ruff format --check src tests synth training evaluation app scripts

format:  ## Auto-format with ruff
	$(PY) -m ruff format src tests synth training evaluation app scripts
	$(PY) -m ruff check --fix src tests synth training evaluation app scripts

typecheck:  ## Type-check with mypy
	$(PY) -m mypy

init-db:  ## Create the database tables
	$(PY) -m invoiceiq.cli init-db

api:  ## Run the API with reload
	$(PY) -m uvicorn invoiceiq.api.main:app --reload --port 8000

worker:  ## Run a Celery worker
	celery -A invoiceiq.worker.celery_app worker --loglevel=info --concurrency=2

app:  ## Run the Streamlit UI
	streamlit run app/Home.py

synth:  ## Generate 2000 synthetic GST invoices
	$(PY) synth/generate.py --count 2000 --out data/synthetic

synth-validate:  ## Generate a small batch and check every invoice against the validator
	$(PY) synth/generate.py --count 200 --no-pdf --validate --out data/synthetic/_check

prepare-layoutlm:  ## Build the LayoutLMv3 dataset from synthetic + labelled data
	$(PY) training/prepare_layoutlm.py --input data/synthetic --out data/processed/layoutlm

train-layoutlm:  ## Fine-tune LayoutLMv3 (needs a GPU)
	$(PY) training/train_layoutlm.py --data data/processed/layoutlm --out models/layoutlmv3-invoice

train-donut:  ## Fine-tune Donut (needs a GPU)
	$(PY) training/train_donut.py --data data/synthetic --out models/donut-invoice

eval:  ## Evaluate every engine on the test split
	$(PY) evaluation/run_eval.py --split data/splits/test.txt --out results

eval-baseline:  ## Reproduce the published rules-baseline numbers from scratch
	$(PY) synth/generate.py --count 400 --out data/synthetic --validate
	$(PY) scripts/make_splits.py --input data/synthetic --out data/synthetic/splits
	$(PY) evaluation/run_eval.py --data data/synthetic \
		--split data/synthetic/splits/test.txt --engines rules --out results

docker:  ## Build the Docker image
	docker compose build

up:  ## Start the full stack
	docker compose up

down:  ## Stop the stack
	docker compose down

clean:  ## Remove caches and build artefacts
	$(PY) -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
	$(PY) -c "import shutil; [shutil.rmtree(d, ignore_errors=True) for d in ('.pytest_cache','.ruff_cache','.mypy_cache','build','dist')]"
