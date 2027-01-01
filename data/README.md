# Data

Everything under `data/` is gitignored. Nothing here is ever committed - real
invoices contain business and personal data (see `docs/PRIVACY.md`).

```
data/
  public/     SROIE, CORD, FUNSD - fetch with `python scripts/download_datasets.py`
  synthetic/  generated invoices - `make synth`
  real/       your own / permissioned invoices, anonymised before labelling
  splits/     train / val / test file lists (test = real, split by vendor)
```
