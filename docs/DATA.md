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
Faker-style Indian data ──► Jinja2 HTML templates (5 structures x 8 themes)
  business names, addresses,      │
  valid GSTINs (real checksums),  ▼
  HSN codes, GST math       WeasyPrint → PDF → image (pypdfium2)
                            (or the built-in renderer, below)
                                  │
                                  ▼
            Albumentations: rotation, perspective, blur, shadow,
            noise, JPEG artefacts ("scan", "photo", "thermal" presets)
                                  │
                                  ▼
          image + ground-truth JSON + word boxes from the text layer
```

### Two renderers, and why

WeasyPrint produces far better-looking pages and is what the augmentation
presets are meant to rasterise. It also needs GTK, which is absent on most
Windows machines and on slim containers - and when the wheel is installed
without those libraries it fails when the module is *imported*, not when it is
installed. That made the corpus, and every number measured from it,
unreproducible for anyone who could not get GTK working.

`synth/simple_pdf.py` removes that dependency for the text-layer path. It
writes a real PDF with the standard library alone - positioned Helvetica, one
content stream, a correct xref table - from which pdfplumber extracts words and
coordinates exactly as it does from a vendor's own software-generated invoice.
The generator uses WeasyPrint when it works and falls back automatically,
recording which renderer produced each document in `ground_truth.jsonl`.

The two are not interchangeable, and the split is deliberate:

| | WeasyPrint | Built-in |
|---|---|---|
| Needs GTK | yes | no |
| Styled, worth rasterising for OCR | yes | no |
| Real text layer with exact coordinates | yes | yes |
| Good for evaluating *extraction* | yes | yes |
| Good for evaluating *OCR* | yes | **no** |

So the published rules-baseline numbers are measured on built-in-rendered
digital PDFs and say so: they isolate extraction, and any error on a real scan
is attributable to OCR rather than to the field logic.

### Augmentation

Four severity presets - `clean`, `scan`, `photo`, `thermal` - applied with
Albumentations, which keeps the bounding boxes in step with the geometry. One
rule: **never flip**. A horizontally flipped invoice is mirrored text, which
does not exist in the wild, and training on it actively hurts; there is a test
asserting no preset contains a flip.

These presets are in the `cv` extra, not `ml`. They need numpy and OpenCV, and
nothing else - grouping them with PyTorch meant the only way to exercise a
documented feature was a 2 GB install, so CI never did, and three separate
defects sat in them unnoticed:

- every severity was silently ignored. Albumentations 2.x renamed
  `quality_lower`/`quality_upper`, `var_limit` and `num_shadows_lower`; passing
  the old names is not an error, so the library warned once and used its own
  defaults;
- **rotated pages were filled black.** `Rotate(value=...)` became
  `Rotate(fill=...)`, and with the argument dropped the margin came out at
  pixel value 0 instead of 255 - teaching a document model exactly the wrong
  thing about margins. Measured, not assumed: a 20-degree rotation gave a
  corner mean of 0.0 before and 255.0 after;
- **the seed did nothing.** Albumentations 2.x draws from a generator owned by
  `Compose`; seeding `random` and `numpy.random`, which is what the module did,
  does not touch it. An augmented corpus described as reproducible was not.

### Layout variety beats document count

15 layouts x 300 invoices each teaches a model what a total *is*. 1 layout x
5,000 invoices teaches it where the total sits on that one page. Five
structural templates crossed with eight CSS themes gives 40 distinct layouts,
and there is a test asserting that stays above 15.

The fifth, `twoup.html`, was added after the other four turned out to share a
blind spot: all of them print the recipient *below* the supplier, so no
document in the corpus ever put the two parties side by side. That is the most
common real geometry, and it defeats any attribution reasoning about visual
lines rather than columns - the "Bill To" heading lands on the supplier's own
name line, and the two GSTINs land on one line together. Three separate
extractors were getting it wrong and the corpus scored 1.000 throughout. Adding
the layout dropped header F1 to 0.991 and named the remaining field
(`vendor_address`, recall 0.800 - exactly the 80 two-up documents), which is
the whole point of having a corpus that can fail.

The same blind spot applied to page count, and was closed the same way.
Every synthetic invoice used to be one page, because `simple_pdf.write_pdf`
wrote one - and page coordinates restart at the top of each page. Three
separate assumptions were wrong at once: lines were grouped by vertical centre
with no page term, so page two's item rows were interleaved word by word with
the supplier's name on page one; the item table's bounding box was computed
across the whole document, so one page's y-range also selected whatever sat in
that band on the next; and a continuation note inside the table's box was read
as a line item.

`write_pdf` now takes any number of pages, and `invoice_pages` splits an item
table at `ROWS_PER_PAGE = 18`, repeating the column headings and a compact
continuation header - supplier, invoice number, date, GSTIN, `Page N of M` -
and printing `Continued on page N of M` where the totals would otherwise sit.
`generate.py` gives one invoice in eight enough items to run over, so a 400
document corpus is about 345 single-page and 55 two-page. `tests/test_multipage.py`
covers the three extraction bugs directly with a pypdfium2 fixture.

Making the corpus multi-page immediately found a fourth bug, in the training
data rather than the extractor: `prepare_layoutlm.load_words` read
`pdf.pages[0]` only, so every invoice whose totals had moved to page two was
labelled with no `TOTAL`, `SUBTOTAL` or tax tags at all - silently teaching a
token classifier that invoices of that shape have no total. It now emits one
example per page (`id` gains a `#p2` suffix, with `document_id`, `page` and
`page_count` alongside), and the trainer renders the page each example names
instead of always page one. A field counts as unmatched only when *no* page of
the document carries it, since a total belongs on the last page alone.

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
