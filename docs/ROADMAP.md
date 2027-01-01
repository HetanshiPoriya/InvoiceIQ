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
