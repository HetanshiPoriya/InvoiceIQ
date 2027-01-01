# Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          STREAMLIT FRONT END                                 │
│  Upload · Inbox · Review (image + boxed fields) · Invoices · Dashboard · Lab  │
└──────────────┬──────────────────────────────────────────────▲────────────────┘
               │ REST (multipart upload, JSON)                │ results
               ▼                                              │
┌──────────────────────────────────────────────────────────────────────────────┐
│                           FASTAPI BACKEND                                    │
│  POST /documents · GET /documents/{id} · PUT /documents/{id}/review           │
│  GET /export · GET /stats/* · duplicate check (file hash) · DELETE           │
└──────┬────────────────────────┬────────────────────────────────▲─────────────┘
       │ save file              │ enqueue                        │ save result
       ▼                        ▼                                │
┌──────────────┐     ┌────────────────────┐                      │
│ File storage │     │  Redis (job queue) │                      │
│ (local/MinIO)│     └─────────┬──────────┘                      │
└──────▲───────┘               ▼                                 │
       │        ┌──────────────────────────────────────────────┐ │
       │        │        CELERY WORKER: the pipeline           │ │
       └────────┤                                              │ │
                │ 1. INGEST      PDF → pages (pypdfium2);      │ │
                │                text layer? → pdfplumber words│ │
                │ 2. PREPROCESS  OpenCV: page detect, warp,    │ │
                │                deskew, denoise, CLAHE        │ │
                │ 3. OCR         PaddleOCR → words + boxes     │ │
                │ 4. EXTRACT     rules | LayoutLMv3 | Donut |  │ │
                │                VLM  (one interface)          │ │
                │ 5. POST-PROCESS BIO → fields, rows, boxes,   │ │
                │                normalise (Decimal, dates)    │ │
                │ 6. VALIDATE    GST rules, totals, checksum   │ │
                │ 7. CORRECT     constraint-based repair       │ │
                │ 8. SCORE       AUTO_APPROVED | NEEDS_REVIEW  │ │
                └──────────────────────┬───────────────────────┘ │
                                       ▼                         │
                        ┌───────────────────────────────┐        │
                        │ PostgreSQL                    │────────┘
                        │ documents · invoices ·        │
                        │ line_items · issues · reviews │
                        └──────────────┬────────────────┘
                                       │ human corrections
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ TRAINING & EVALUATION (offline, Colab GPU)                                   │
│ synthetic generator + SROIE/CORD + labelled real invoices + review           │
│ corrections → fine-tune LayoutLMv3 / Donut → evaluate (field F1, line items, │
│ validation pass rate) → MLflow → best checkpoint to models/ → loaded by      │
│ the workers                                                                  │
└──────────────────────────────────────────────────────────────────────────────┘
```

## Why it is built this way

**Async jobs.** Inference takes 1-5 seconds per page. Doing it inside the HTTP
request would block the API and time out on a batch upload, so `POST /documents`
returns 202 with a document id and the UI polls. Throughput scales by adding
workers.

But a queue is a burden on anyone who just wants to try the project, so
`INVOICEIQ_EAGER=true` (the default) runs the identical function inline, with
no Redis and no worker. `run_pipeline` deliberately lives in a Celery-free
module so both paths execute exactly the same code - a green eager run really
does predict worker behaviour.

**Pluggable engines.** Every engine implements `extract(pages) -> InvoiceExtraction`.
That uniformity is what makes experiment E1 a fair comparison rather than four
separate programs, and it lets the engine be switched by one config value. It
is also why the rules baseline is worth keeping: it is not a strawman, it is
the number the models have to beat.

**Validation is separate from extraction.** The rules do not know which engine
produced the numbers, so they catch mistakes from a regex, LayoutLMv3 and a VLM
alike. They also run *backwards*: `validation/correction.py` treats the
arithmetic as a solver and uses it to repair the model's output.

**Two schema layers.** `InvoiceExtraction` keeps raw strings with a confidence,
a box and a provenance tag, so the review UI can show what was actually read
off the page. `NormalizedInvoice` holds `Decimal` money and real `date`
objects, and is what validation, export and statistics work on. Mixing them
would mean either losing the confidences or doing arithmetic on strings.

**The raw output is kept.** `invoices.raw_extraction` stores the full model
output as JSON next to the clean typed columns. Discarding it after writing the
row would make the active-learning loop impossible and leave the review UI with
nothing to replay.

**Human review feeds training.** Every correction lands in `reviews` with the
value before and after - the training set the system builds out of its own
mistakes.

## Module map

| Module | Responsibility |
|---|---|
| `invoiceiq/config.py` | YAML + env configuration; GST rates and state codes |
| `invoiceiq/schema.py` | Pydantic models shared by every layer |
| `invoiceiq/document.py` | `Document` / `Page` / `Word` in flight |
| `invoiceiq/ingest.py` | magic-byte sniffing, PDF/image loading, text-layer shortcut |
| `invoiceiq/preprocess.py` | page detection, perspective warp, deskew, denoise, CLAHE |
| `invoiceiq/ocr/` | PaddleOCR, Tesseract, docTR; reading order; line→word splitting |
| `invoiceiq/engines/` | rules, LayoutLMv3, Donut, VLM behind one interface |
| `invoiceiq/postprocess/` | BIO grouping, line-item rows, bbox recovery, normalisation |
| `invoiceiq/validation/` | GSTIN checksum, GST rules, arithmetic, correction solver |
| `invoiceiq/categorize.py` | Expense category from the HSN/SAC code, then the description |
| `invoiceiq/vendors.py` | Vendor memory: profiles learned from accepted invoices |
| `invoiceiq/ask.py` | Plain-English questions parsed into database queries |
| `invoiceiq/mailbox.py` | Email ingestion behind a `Mailbox` protocol (IMAP, or a fake) |
| `invoiceiq/scoring.py` | confidence, status, precision/coverage curve |
| `invoiceiq/export/` | Excel, CSV, Tally, JSON |
| `invoiceiq/api/` | FastAPI routes and schemas |
| `invoiceiq/worker/` | `runner.py` (Celery-free job) and `tasks.py` (Celery wrappers) |
| `invoiceiq/db/` | SQLAlchemy models, session handling, repository |
| `synth/` | synthetic Indian GST invoice generator and augmentation |
| `training/` | dataset preparation and fine-tuning for both models |
| `evaluation/` | metrics and the experiment runner |
| `app/` | Streamlit pages |

## API surface

Generated reference at `http://localhost:8000/docs`; this is the shape of it.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | What is loaded, which engines can run, the active thresholds |
| POST | `/documents` | Upload one or more files, returns 202 |
| GET | `/documents` | List with status filter and paging |
| GET | `/documents/{id}` | Full result: fields, confidences, issues, corrections |
| GET | `/documents/{id}/pages/{n}/image` | Rendered page, for field highlighting |
| PUT | `/documents/{id}/review` | Apply corrections, approve or reject |
| POST | `/documents/{id}/reprocess` | Re-run, optionally with a different engine |
| DELETE | `/documents/{id}` | Delete rows, source file and page images |
| GET | `/export` | Excel, CSV, line-item CSV, Tally purchase register, JSON |
| GET | `/stats/spend` | Grouped by vendor, month or category |
| GET | `/stats/gst` | Per-month GST and input tax credit |
| GET | `/stats/issues` | Which validation rules fire most |
| GET | `/stats/statuses` | Counts per status, and the auto-approve rate |
| GET | `/stats/corrections` | Which fields reviewers fix most - labelling priority |
| GET | `/vendors` | What vendor memory has learned |
| GET | `/training-data` | Human corrections as JSONL for the next fine-tune |
| GET | `/ask` | A plain-English question, answered from the database |

## Request lifecycle

1. `POST /documents` - magic bytes checked, SHA-256 computed, duplicate
   returned if the file is already on file, otherwise stored under a random id
   and queued. Responds 202.
2. Worker: ingest → preprocess → OCR (skipped for digital PDFs) → extract →
   post-process → normalise → correct → categorise → validate → score.
3. Vendor memory fills gaps from accepted history, then validation and scoring
   are **re-run** - if memory supplied a vendor GSTIN the extractor missed, the
   `MISSING_VENDOR_GSTIN` issue is no longer true and the document should not
   keep being held for a problem that has been solved.
4. A vendor GSTIN + invoice number already in the database adds a
   `DUPLICATE_INVOICE` error and forces review. This runs *after* memory, on
   purpose: duplicate detection keys on exactly the field memory can recover.
5. Result and page images are saved; status becomes `AUTO_APPROVED` or
   `NEEDS_REVIEW`.
6. `PUT /documents/{id}/review` applies corrections, records each one, and sets
   `APPROVED` or `REJECTED`. That approval is also what lets the document teach
   vendor memory and appear in reports.
7. `GET /export`, `GET /stats/*` and `GET /ask` read only approved documents.

### Why vendor memory lives in the worker, not the pipeline

`pipeline.process_document` has no database access, and keeping it that way is
what makes the CLI, the Model Lab comparison and every engine benchmark
reproducible: the same file and the same engine always give the same result,
regardless of what else happens to be in the database. Vendor memory is
necessarily stateful, so it is applied in `worker/runner.py`, between
extraction and persistence, where a session already exists.

The practical consequence is worth knowing: `invoiceiq process <file>` shows
what the model read, while uploading the same file shows what the *system*
knows. The difference is the value memory added.
