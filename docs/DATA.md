# Data

## Why a synthetic generator exists

There is no public corpus of Indian GST invoices. SROIE is Malaysian receipts,
CORD is Indonesian receipts, FUNSD is American forms - none of them contain a
GSTIN, a CGST/SGST split, an HSN code or a place of supply. Those are exactly
the fields this project is about.

So `synth/generate.py` builds the corpus. The part that makes it worth doing:
because the generator renders the PDF, it knows precisely which words carry
which field, so `training/prepare_layoutlm.py` reads the words back out of the
text layer and derives word-level BIO tags with **no annotation step at all**.
Thousands of perfectly labelled documents for the cost of running a script.

```
Faker-style Indian data ──► Jinja2 HTML templates (4 structures x 8 themes)
  business names, addresses,      │
  valid GSTINs (real checksums),  ▼
  HSN codes, GST math       WeasyPrint → PDF → image (pypdfium2)
                                  │
                                  ▼
            Albumentations: rotation, perspective, blur, shadow,
            noise, JPEG artefacts ("scan", "photo", "thermal" presets)
                                  │
                                  ▼
          image + ground-truth JSON + word boxes from the text layer
```

### Layout variety beats document count

15 layouts x 300 invoices each teaches a model what a total *is*. 1 layout x
5,000 invoices teaches it where the total sits on that one page. Four
structural templates crossed with eight CSS themes gives 32 distinct layouts,
and there is a test asserting that stays above 15.

### The generator checks itself against the validator

```bash
python synth/generate.py --count 200 --no-pdf --validate
```

Every generated invoice is run through the real validation rules. A
disagreement means either the generator produces impossible invoices or a rule
is wrong - and that is worth knowing *before* training on thousands of
documents. It has already earned its keep: the first run found that
`check_tax_amount` compared tax against the gross subtotal rather than the
subtotal after discount, flagging every discounted invoice as wrong.

### The honest caveat

A model trained only on synthetic data learns synthetic data. The domain gap
against a creased, badly lit photograph of a real bill is real. Hence:
evaluation is always on real invoices, and the final fine-tuning stage always
uses real data.

## Public datasets

| Dataset | Contents | Used for |
|---|---|---|
| **CORD** | ~1,000 Indonesian receipts **with line items** | Line-item structure; a Donut checkpoint already fine-tuned on it is the best starting point |
| **SROIE** (ICDAR 2019) | ~1,000 scanned receipts; company, date, address, total | Header fields; published numbers to compare against |
| **FUNSD** | 199 scanned forms, key-value pairs | Layout and key-value linking |

```bash
python scripts/download_datasets.py cord sroie --out data/public
```

Nothing is vendored: each dataset carries its own licence and is downloaded on
request.

## Real invoices

Small but indispensable - 150-300 documents.

- your own bills: online orders, electricity, internet, restaurants, travel
- family or friends' business invoices, **with permission**
- public sample invoices

Anonymise individuals before labelling. Split roughly 60% train / 40% test,
with the test split **never** trained on, grouped by vendor.

## Labelling real invoices

Label Studio, with OCR pre-annotations so the job is assigning labels rather
than drawing boxes:

1. run PaddleOCR over the images and import the boxes as pre-annotations;
2. label;
3. export and convert to `words` / `bboxes` / `tags`, and to Donut JSON.

Write the labelling guide down before labelling anything, or the labels will be
inconsistent with each other:

- **vendor name** is the business name at the top, not the logo text and not
  "TAX INVOICE"
- **total** is the final amount payable *after* round-off
- **subtotal** is the taxable value before tax, after discount
- a **continuation line** of an item description belongs to the item above
- if a field is genuinely absent, leave it unlabelled - do not infer it

## Augmentation

```bash
python synth/augment.py --input data/synthetic/images --output data/synthetic/aug \
    --preset photo --copies 2
```

Presets: `clean`, `scan`, `photo`, `thermal`. Albumentations keeps bounding
boxes in step with the geometry.

**Never flip.** A mirrored invoice is mirrored text, which does not exist in the
wild, and training on it actively hurts.

## Splits

```bash
python scripts/make_splits.py --input data --out data/splits
```

Groups by vendor GSTIN and refuses to finish if any vendor lands in both train
and test. See `docs/EVALUATION.md` for why that matters.

## Training stages

| Stage | Data | Purpose |
|---|---|---|
| 1 | SROIE + CORD + synthetic Indian invoices | layout understanding, cheap and plentiful |
| 2 | real labelled Indian invoices | close the domain gap |
| 3 | + human review corrections from the app | active learning, continuous improvement |

Report the score after each stage. That ablation - what synthetic data bought,
and what real data bought - is more interesting than the final number alone.
