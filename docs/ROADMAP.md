# Build plan

| Week | Focus | Deliverables |
|---|---|---|
| 1 | Foundations + baseline | repo structure, configs, Pydantic schema, ingestion, preprocessing, OCR wrapper, GSTIN checksum, rules baseline end to end |
| 2 | Data | synthetic Indian GST invoice generator (15+ layouts), augmentation, SROIE/CORD converters, labelling setup, splits |
| 3 | LayoutLMv3 | dataset prep (words, 0-1000 boxes, BIO tags, sliding windows), fine-tune, BIO grouping + line-item rows, evaluate vs baseline |
| 4 | Donut + VLM | target sequences, fine-tune from the CORD checkpoint, token2json + confidence + bbox matching, VLM zero-shot baseline, experiment E1 |
| 5 | Validation | all GST rules, amount-in-words parser, constraint-based correction, threshold tuning, experiments E2-E6 |
| 6 | Backend | FastAPI endpoints, file checks, dedupe, Celery + Redis, database, exports, stats |
| 7 | Frontend | Streamlit upload / inbox / review / invoices / dashboard / model lab |
| 8 | Polish | Docker Compose, demo, README results tables, limitations, licence notes |

## Project rules

1. Always build and report the simple baseline (rules) before the ML models.
2. Evaluate only on real, held-out invoices, split by vendor.
3. Money is `Decimal`, dates are day-first, GST rates live in config.
4. Never commit real invoices; any public demo uses synthetic data only.
5. Log every training run to MLflow; every number in the README must be
   reproducible from a script.
6. Report what did not work too.

## Beyond the eight weeks

Built after the core system was working, because each one earns its place by
making the data already in the database useful:

| Feature | Where | Why it was worth building |
|---|---|---|
| Expense categorisation | `invoiceiq/categorize.py` | The `category` columns and the dashboard's grouping existed with nothing filling them. HSN/SAC codes are assigned by the GST Council, so a code match generalises across vendors in a way a keyword never does. |
| Vendor memory | `invoiceiq/vendors.py` | The second invoice from a vendor should be easier than the first. Recovering a vendor GSTIN that OCR lost is the difference between claiming input tax credit and not. |
| Question answering | `invoiceiq/ask.py` | "How much did we spend on travel last month?" is the real question. Answered by a parser rather than a language model, so the figures cannot be invented and nothing leaves the machine. |
| Active-learning loop | `GET /training-data`, `GET /stats/corrections` | The corrections table was already a training set; it needed a way out of the database and a ranking of which fields to label first. |
| Email ingestion | `invoiceiq/mailbox.py` | Most invoices are emailed, not uploaded. Everything network-facing sits behind one `Mailbox` protocol, so the logic is tested against an in-memory fake with no account and no network - which is what made it worth building rather than leaving as a stub. |
| Dependency-free PDF renderer | `synth/simple_pdf.py` | WeasyPrint needs GTK, and installing the wheel without it fails at import time. The synthetic corpus - and every number measured from it - was unreproducible for anyone who could not get GTK working. |

### Deliberately not built

- **Handwritten kirana bills.** A different problem with a different model
  (handwriting recognition), not a tweak to this pipeline. Listed under known
  limits instead of half-solved.
- **A generative answerer.** Rejected on purpose: a language model that invents
  a GST figure is worse than no answer at all. See `ask.py`.
