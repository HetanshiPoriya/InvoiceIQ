# Development

## Setup

```bash
git clone https://github.com/HetanshiPoriya/InvoiceIQ.git
cd InvoiceIQ
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate

# Light install: rules engine, API, UI, tests - no PyTorch
make install

# Everything, including PyTorch, PaddleOCR and the VLM client
make install-all
```

The extras are split deliberately. `pip install -e ".[pdf,cv,app,dev]"` is
enough to run the pipeline, the API, the UI and the whole test suite - roughly
150 MB rather than several gigabytes. PyTorch is only needed to *train* or to
run the fine-tuned engines.

| Extra | Brings |
|---|---|
| `pdf` | pdfplumber, pypdfium2 - PDF reading and rendering |
| `cv` | OpenCV, NumPy - preprocessing |
| `ocr` | PaddleOCR |
| `ml` | PyTorch, Transformers, datasets, seqeval, Albumentations, MLflow |
| `vlm` | Anthropic client |
| `worker` | Celery, Redis |
| `db` | Postgres driver |
| `app` | Streamlit, Plotly, requests |
| `synth` | Faker, Jinja2, WeasyPrint |
| `dev` | pytest, ruff, mypy, httpx |

On Windows, WeasyPrint needs GTK and often is not worth fighting - the Docker
image has it, and `--no-pdf` generates HTML plus labels without it. The test
suite therefore builds its fixture PDFs with a tiny standard-library PDF writer
(`tests/fixtures/pdf_builder.py`) rather than depending on WeasyPrint.

## Running it

```bash
make init-db
make api      # http://localhost:8000/docs
make app      # http://localhost:8501   (separate terminal)
```

`make init-db` calls `create_all`, which creates missing tables but never
alters existing ones. A database created before a schema change therefore keeps
the old definition - and SQLite cannot drop a constraint in place. If you have
a `invoiceiq.db` from an earlier commit, delete it and re-run `make init-db`;
on Postgres, apply the change by hand. There is no migration tool here on
purpose: the data is disposable development data, and pretending otherwise
would mean carrying Alembic for a project whose only production schema is the
one you start with.

`INVOICEIQ_EAGER=true` is the default, so nothing else needs to be running. For
the full async stack:

```bash
docker compose up --build
```

The image installs whichever extras the `EXTRAS` build arg names, defaulting to
the light set (`pdf,cv,worker,db,app,synth`) so the build stays a couple of
minutes. `INVOICEIQ_OCR_ENGINE` in `docker-compose.yml` defaults to `none` to
match: the default image genuinely has no OCR backend, and defaulting to an
engine it cannot import would only fail later, inside the worker. Add `ocr` to
`EXTRAS` and set `INVOICEIQ_OCR_ENGINE=paddle` to read scans; add `ml` for the
LayoutLMv3 and Donut engines, `vlm` for the Claude fallback.

## Day-to-day

```bash
make test           # whole suite
make test-cov       # with coverage
make lint           # ruff check + ruff format --check
make format         # ruff format + autofix
make typecheck      # mypy (clean; CI runs it too)

pytest tests/test_gstin.py -v
pytest -k correction
```

A useful single-file check:

```bash
invoiceiq process path/to/invoice.pdf
invoiceiq compare path/to/invoice.pdf
invoiceiq validate-gstin 27AAPFU0939F1ZV
invoiceiq vendors
invoiceiq ask "how much did we spend on office supplies last month?"
invoiceiq ask "ITC available in 2026-27"      # a bare year span is the FY
invoiceiq fetch-email          # needs INVOICEIQ_IMAP_* to be set
```

## Configuration

Two layers, lowest priority first: `configs/*.yaml`, then `INVOICEIQ_*`
environment variables. See `.env.example`.

GST rates, tolerances and state codes live in `configs/gst.yaml` and are never
hard-coded - the slabs changed in 2025 and will change again. `configs/labels.yaml`
is the single source of truth for the field inventory: the BIO label set, the
Donut special tokens and the review-UI colours are all derived from it, so
adding a field means editing one file.

## Adding a field

1. add it to `configs/labels.yaml`
2. add it to `InvoiceExtraction` / `NormalizedInvoice` in `schema.py`
3. teach `postprocess/normalize.py` how to type it, if it is not a plain string
4. add a column in `db/models.py`
5. add it to the export columns in `export/excel.py`
6. retrain - the label set has changed, so old checkpoints no longer apply

## Adding an extraction engine

Implement `ExtractionEngine.extract(pages) -> InvoiceExtraction`, register it in
`engines/__init__.py::_build`, and add its name to `ENGINE_NAMES`. Validation,
scoring, the API, the review UI and the evaluation harness all work unchanged -
that is the point of the shared interface.

## Adding a validation rule

Write a `check_*` function in `validation/gst_rules.py` or `validation/totals.py`
returning `ValidationIssue`s, call it from `validation/__init__.py::validate`,
and test both directions: that it fires when it should and stays quiet on a
correct invoice. Put tolerances in `configs/gst.yaml`, never in the code.

## Conventions

- money is `Decimal`, always; dates are day-first
- heavy imports are lazy, so a light install keeps working
- optional dependencies raise a message naming the extra to install, rather
  than an `ImportError` traceback
- every test explains in its name or docstring *why* the behaviour matters
