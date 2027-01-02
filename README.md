# InvoiceIQ

**Invoice and receipt extraction with Document AI.** Upload an invoice PDF or a
phone photo; InvoiceIQ reads it, extracts structured data, checks that the GST
arithmetic actually holds, flags anything doubtful for a human, and exports to
Excel, CSV, Tally or JSON.

```
INPUT: photo/PDF of an invoice              OUTPUT: validated, typed data
┌───────────────────────────────┐          {
│  SHREE GANESH TRADERS         │            "vendor_name": "Shree Ganesh Traders",
│  GSTIN: 27AAPFU0939F1ZV       │            "vendor_gstin": "27AAPFU0939F1ZV",
│  Invoice No: SGT/2026/0142    │            "invoice_number": "SGT/2026/0142",
│  Date: 14-12-2026             │            "invoice_date": "2026-12-14",
│  ─────────────────────────    │            "line_items": [
│  A4 Paper   10 x 250  2500.00 │              {"description": "A4 Paper Ream 75 GSM",
│  Stapler     2 x 150   300.00 │               "quantity": 10, "unit_price": 250.00,
│  ─────────────────────────    │               "amount": 2500.00}, ...],
│  Subtotal           2800.00   │            "subtotal": 2800.00,
│  CGST 9%             252.00   │            "cgst": 252.00, "sgst": 252.00,
│  SGST 9%             252.00   │            "igst": 0.00,
│  TOTAL              3304.00   │            "total": 3304.00,
└───────────────────────────────┘            "status": "AUTO_APPROVED" }
```

## Why this is harder than OCR plus a regex

OCR tells you a page contains the string `3304.00`. It does not tell you whether
that is the grand total, a line amount, or part of a phone number — the meaning
comes from **where the words sit** and **what is next to them**. That is
document understanding, and it needs a model that reads text, layout and pixels
together.

And getting the fields out is only half the job. The expensive mistake in
invoice processing is not a misread address, it is **input tax credit claimed on
a wrong number**. So every extraction is checked against the arithmetic the
invoice must satisfy, and nothing reaches the ledger unless it adds up or a
human has looked at it.

## What it does

- **Ingest** PDFs (digital or scanned) and photos, single or batch, multi-page.
  A software-generated PDF already carries its text with exact coordinates, so
  OCR is skipped entirely — faster and perfectly accurate.
- **Preprocess** phone photos: find the sheet of paper, warp it flat, deskew,
  denoise, even out the lighting.
- **Extract** with any of four engines behind one interface — a rules baseline,
  a fine-tuned **LayoutLMv3**, a fine-tuned **Donut**, or a zero-shot **VLM**.
- **Validate** the GST: GSTIN format and checksum, CGST+SGST vs IGST against the
  supplier's state, equal tax halves, rate slabs, tax amount, line sums, the
  grand total, round-off, and the amount in words.
- **Correct** what the rules can prove: a failed GSTIN checksum with exactly one
  valid OCR-confusion variant, or a total that disagrees with the digits but
  matches the words.
- **Score** each document and either auto-approve it or send it to review, with
  every field boxed on the page image.
- **Categorise** the spend — Office Supplies, Travel, Freight, Professional
  Services and a dozen more — from the HSN/SAC code first, the description
  second, because the code is assigned by the GST Council and means the same
  thing across every vendor.
- **Remember vendors**: the second invoice from a supplier is easier than the
  first. Accepted invoices teach a per-vendor profile (canonical name, address,
  place of supply, invoice-number series, usual category) which fills fields the
  extractor missed — most valuably a vendor GSTIN that OCR lost, without which
  the input tax credit cannot be claimed.
- **Learn**: every human correction is stored as training data, ranked by which
  fields reviewers fix most often, and downloadable as JSONL for the next
  fine-tune.
- **Answer questions** in plain English — "how much did we spend on travel last
  month?" — with a parser, not a language model: the figures come from the
  database, so they cannot be invented, and nothing leaves the machine.
- **Ingest from email** as well as upload, because most invoices arrive as
  attachments. Attachments are trusted by magic bytes, never by filename or by
  the type the sender declares; mail is marked read, never deleted.
- **Export** to formatted Excel, CSV, a Tally-compatible purchase register, or
  JSON — with a spend, category and GST/ITC dashboard.

## Quick start

```bash
git clone https://github.com/HetanshiPoriya/InvoiceIQ.git
cd InvoiceIQ
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate

make install        # rules engine + API + UI + tests, no PyTorch needed
make init-db
make api            # http://localhost:8000/docs
make app            # http://localhost:8501   (separate terminal)
```

Or the whole async stack in one command:

```bash
docker compose up --build
```

That image carries the light extras, which read digital PDFs. Scans need
PaddleOCR, which adds gigabytes, so it is opt-in:

```bash
docker compose build --build-arg EXTRAS=pdf,cv,worker,db,app,synth,ocr
INVOICEIQ_OCR_ENGINE=paddle docker compose up
```

Straight from the command line:

```bash
invoiceiq process invoice.pdf              # extract, validate, print
invoiceiq compare invoice.pdf              # every engine, side by side
invoiceiq validate-gstin 27AAPFUO939F1ZV   # checksum + repair
invoiceiq vendors                          # what vendor memory has learned
invoiceiq ask "GST paid on travel last month"
invoiceiq fetch-email                      # pull invoices from the inbox
```

The default install deliberately pulls **no PyTorch**. The rules engine, the
API, the review UI and the full test suite all run in about 150 MB; the ML
stack is an extra you add when you want to train or run the fine-tuned models.

## Architecture

```
Streamlit UI  ──REST──►  FastAPI  ──queue──►  Celery worker  ──►  PostgreSQL
                            │                      │
                            │                      ▼
                            │        ingest → preprocess → OCR → extract
                            │        → post-process → validate → correct → score
                            ▼
                     file storage
```

Full diagram and the reasoning behind each choice: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

Three design decisions worth calling out:

**The queue is optional.** Inference takes seconds per page, so the API returns
202 and a document id and the UI polls. But a queue is a burden on anyone who
just wants to try the project, so `INVOICEIQ_EAGER=true` (the default) runs the
*identical function* inline with no Redis and no worker. `run_pipeline` lives in
a Celery-free module precisely so both paths execute the same code.

**Validation is independent of extraction.** The rules do not know which engine
produced the numbers, so they catch mistakes from a regex, a transformer and a
VLM alike. They also run backwards — see below.

**The rules baseline is not a strawman.** It is the number every model has to
beat. Without it, "92% field F1" means nothing.

## The parts worth reading

### The GSTIN checksum is a free error detector

A GSTIN is fifteen characters and every position means something:

```
27  AAPFU0939F  1   Z   V
│   │           │   │   └─ check character, computed from the other fourteen
│   │           │   └───── literal 'Z'
│   │           └───────── entity number for this PAN
│   └───────────────────── PAN: 5 letters, 4 digits, 1 letter
└───────────────────────── state code (27 = Maharashtra)
```

That rigidity is a gift. The check character makes a single misread digit
*detectable*, and because each position has a known character class, it is often
*correctable*: try the usual OCR confusions (0/O, 1/I, 5/S, 8/B, 2/Z) only where
the format allows them, and see whether exactly one variant passes.

One valid candidate → fix it and mark the field `source="rule"`. Two or more →
send it to a human. Guessing a tax identifier is worse than asking.

### Validation as a solver, not just a grader

When the totals do not add up, the usual cause is one misread field. But an
invoice over-determines itself — subtotal, each tax head and the total are
linked by an equation, and the amount is printed in words as well. So instead of
giving up and queuing the document for review, the system retries the runner-up
candidates for each amount and keeps the combination that satisfies the
arithmetic.

A correction is only ever applied when it turns a *failing* check into a
*passing* one, it is recorded with its reason, and the field's confidence is
capped so a derived value cannot auto-approve a document on its own. The search
also rejects arithmetically valid nonsense — an early version cheerfully
"solved" a missing total with a negative subtotal.

### Confidence is a minimum, not a mean

An invoice with a perfect vendor name and a doubtful total is a doubtful
invoice. Averaging would hide exactly the case review exists to catch, so the
document's score is the **weakest** of its key fields. And a validation ERROR
blocks auto-approval whatever the confidence — something extracted confidently
but arithmetically wrong is confidently wrong.

### The number worth quoting

Not "92% field F1". This:

> at 99% precision, **N%** of invoices are auto-approved and never touched by a
> human.

That is a threshold choice, tuned on validation data, trading coverage against
precision. `scoring.precision_coverage_curve` sweeps it; see
**[docs/EVALUATION.md](docs/EVALUATION.md)**.

### Synthetic data, and labels for free

There is no public corpus of Indian GST invoices — SROIE is Malaysian receipts,
CORD is Indonesian ones, neither has a GSTIN or a CGST/SGST split. So
`synth/generate.py` builds one: 4 structural templates × 8 themes = 32 distinct
layouts of arithmetically correct invoices, with valid GSTIN checksums and a
realistic intra/inter-state mix.

Because the generator renders the PDF, it knows exactly which words carry which
field — so word-level BIO labels are derived from the text layer with **no
annotation step at all**.

It also checks itself against the real validator, and that immediately found a
bug: `check_tax_amount` was comparing tax against the gross subtotal instead of
the subtotal *after* discount, flagging every discounted invoice as wrong.
300/300 generated invoices now pass every rule.

The honest caveat, stated up front: a model trained only on synthetic data
learns synthetic data. Evaluation is always on real invoices, and the last
fine-tuning stage always uses real data. See **[docs/DATA.md](docs/DATA.md)**.

## Engine comparison

| Engine | Strengths | Weaknesses |
|---|---|---|
| **Rules** | Fast, explainable, no training, no weights | Tuned to layouts it has seen; degrades on unfamiliar ones and on OCR noise |
| **LayoutLMv3** | Strong on header fields, fast, returns bounding boxes | Needs OCR; line items need post-processing; **non-commercial licence** |
| **Donut** | No OCR errors to inherit; nested line items come naturally | Slower; needs more data; can hallucinate; no boxes |
| **VLM** | No training at all; handles unseen layouts | Slow, costly, and the document leaves your machine |

The final system is a hybrid: the best model for extraction, **rules for
validation**, and optionally a VLM fallback for documents nothing else is sure
about.

### Measured so far

The rules baseline, on 160 held-out synthetic invoices split by vendor — no
GPU, no weights, no network, reproducible from a clean checkout:

| Engine | Header field F1 | Line-item F1 | Doc exact match | Validation pass | Median latency/page |
|---|---|---|---|---|---|
| Rules baseline | 1.000 | 1.000 | 100.0% | 100.0% | ~155 ms |

These PDFs were drawn by the built-in writer, not WeasyPrint — GTK was
unavailable here, so the CSS themes never reached the page and the visual
variety behind the number is the narrower of the two renderers.
See [docs/EVALUATION.md](docs/EVALUATION.md).

**Read that as a sanity check, not a result.** The generator and the extractor
were written in the same repository against the same idea of an invoice, so a
perfect score partly measures their agreement; these are digital PDFs with a
text layer, so OCR never runs; and five layouts is not the real world. It is
the pipeline's upper bound, not its score on your invoices. The model rows
stay empty until there is a checkpoint and real labelled invoices — quoting
numbers without them would be fiction.

What the run was actually worth: measuring 160 documents instead of one
fixture exposed **five real defects** that a passing test suite had not —
among them negative amounts not being recognised (a `-0.40` round-off made the
solver overwrite a correct grand total with a fabricated one) and two fields,
`buyer_name` and `vendor_address`, that were in the schema, the exports and the
review UI but never extracted at all. Header F1 went 0.874 → 1.000 as they were
fixed. Details and the per-field table:
**[docs/EVALUATION.md](docs/EVALUATION.md)**.

`make eval` regenerates it from `results/comparison.md`.

## Training

Fine-tuning needs a GPU; a free Colab or Kaggle T4 is enough.

```bash
make synth                                    # 2,000 synthetic invoices
python scripts/download_datasets.py cord sroie
python scripts/make_splits.py --input data --out data/splits

make prepare-layoutlm && make train-layoutlm  # token classification
make train-donut                              # image → JSON
make eval                                     # every engine on the test split
```

Staged as: public receipts + synthetic (cheap, plentiful) → real labelled
invoices (small, valuable) → human review corrections (continuous). Report the
score after each stage; the ablation is more interesting than the final number.

## Testing

```bash
make test
```

464 tests, no network, no GPU, no model weights required. They cover GSTIN
checksums and repair, amount and date parsing (Indian grouping, currency noise,
O/0 confusion, day-first dates), lakh/crore amount-in-words in both directions,
every GST rule, the correction solver, BIO decoding including the malformed
sequences real models emit, line-item row clustering, ingestion and the
text-layer shortcut, the full API lifecycle, Excel export correctness (numbers
must be numbers), storage path safety, EXIF/GPS stripping at both entry points (upload and
email), GSTIN attribution between supplier and recipient across six header
layouts (including one whose supplier address is wider than the column heading
above it), page-cap truncation being reported rather than silent, HSN-based categorisation, vendor memory
(including that it never overwrites a confident read), question parsing (including that an impossible period such as
`2026-13` cannot take the endpoint down), email
ingestion against an in-memory mailbox (including that a `../../etc/passwd.pdf`
attachment cannot escape the storage directory), all five synthetic layouts (including that the supplier and the recipient are
told apart in a two-up header, in both column orders), multi-page invoices
(pages not laid on top of one another, a table continuing onto page two, totals
on the last page, and a continuation note not becoming a line item)
end to end, BIO label derivation (including that every field really is
locatable in the text layer, and that a multi-page invoice is labelled page by
page so its total is not lost with page two), Donut target sequences, the augmentation presets
(including that rotation fills margins white rather than black), every
Streamlit page executed through `AppTest`, and the synthetic generator's own
consistency.

Fixture PDFs are built by a ~60-line standard-library PDF writer, so the suite
needs no WeasyPrint, no GTK and no sample files.

Line-item matching has two backends - SciPy's Hungarian assignment, and a
greedy fallback for the light install. CI has no SciPy and a development
machine with the `ml` extra does, so each environment would otherwise exercise
only one of them; a parametrised test runs both and asserts they pair rows
identically, because otherwise the same engine would score differently on a
laptop and in CI.

## Privacy, licences and limits

- **Real invoices are never committed.** `data/` is gitignored entirely.
- Uploads are identified by **magic bytes**, stored under a **random id**, and
  **EXIF-stripped before anything is written to disk** — phone photos carry GPS
  coordinates. (This held only for the in-memory copy until recently; see
  [docs/PRIVACY.md](docs/PRIVACY.md).)
- `DELETE /documents/{id}` really deletes: rows, source file and page images.
- The VLM engine **sends the document to a third party**. Synthetic or public
  invoices only.
- **`microsoft/layoutlmv3-base` is CC BY-NC-SA 4.0 (non-commercial)** and any
  checkpoint fine-tuned from it inherits that. Donut's base is MIT. For
  commercial use, train LiLT or Donut.
- Output is **not tax advice** and must not be filed unreviewed.
  `AUTO_APPROVED` means "no human looked at this", not "this is certainly
  correct".

Details: **[docs/PRIVACY.md](docs/PRIVACY.md)**.

## Known limits

Worth stating plainly, because they are what a reviewer will ask about:

- **the only measured numbers are on synthetic data**, generated by this same
  repository and rendered as digital PDFs, so OCR never runs and the generator
  shares the extractor's assumptions — treat them as an upper bound, not a
  result (see [docs/EVALUATION.md](docs/EVALUATION.md));
- no fine-tuned checkpoint is published yet, so the default engine is the rules
  baseline and the LayoutLMv3/Donut engines report themselves unavailable until
  one is trained or downloaded;
- faded thermal receipts and handwritten kirana bills are not handled well;
- item tables spanning several pages are concatenated, not truly merged;
- "largest amount near the word total" fails on invoices carrying an advance
  adjustment or a previous balance;
- question answering is a **parser, not a language model**: it handles spend,
  GST, ITC, counts and top-N over a date/vendor/category slice, and says so
  plainly when a question falls outside that rather than guessing;
- expense categories are heuristic — an HSN prefix table plus keywords — and a
  vendor billing everything under one generic SAC code will land in one bucket;
- email ingestion is **IMAP only** and polls on demand or on a beat schedule;
  there is no webhook or push path, and it needs an app password to be set up
  deliberately;
- GSTINs are validated **offline only** — the format and checksum are checked,
  not whether the registration actually exists.

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design, module map, request lifecycle |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Metrics, experiments E1-E6, threshold tuning |
| [docs/DATA.md](docs/DATA.md) | Synthetic generation, public datasets, labelling, splits |
| [docs/PRIVACY.md](docs/PRIVACY.md) | Data handling, upload safety, licences |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Setup, workflow, extending the system |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Build plan and project rules |

## Stack

Python 3.11 · pdfplumber · pypdfium2 · OpenCV · PaddleOCR · Hugging Face
Transformers (LayoutLMv3, Donut) · PyTorch · Pydantic · FastAPI · Celery · Redis
· PostgreSQL · SQLAlchemy · Streamlit · Plotly · openpyxl · MLflow ·
Albumentations · Jinja2 · WeasyPrint · pytest · Docker

## Licence

MIT — see [LICENSE](LICENSE). Note the non-commercial restriction that any
LayoutLMv3-derived checkpoint carries; it applies to the weights, not to this
code.
