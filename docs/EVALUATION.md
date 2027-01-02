# Evaluation

## The two rules that make the numbers mean anything

**1. Evaluate on real, held-out invoices.** A model trained on the synthetic
generator will score near-perfectly on the generator's own output and that
number says nothing. Synthetic scores are a sanity check; the reported result
is always the real test set.

**2. Split by vendor, not by document.** One vendor uses one invoice template.
If invoices from the same vendor appear in both train and test, the model has
effectively seen the test layout during training, and the score goes up for the
wrong reason. `scripts/make_splits.py` assigns whole vendors to a split and
fails loudly if any vendor ends up on both sides.

## Metrics, and what each is for

| Metric | Question it answers |
|---|---|
| **Field precision / recall / F1** (after normalisation) | Is each field exactly right? "Rs 3,304.00" and "3304.00" are the same total, so both normalise before comparison. Precision and recall are reported separately because inventing a value and leaving it blank are different failures. |
| **Per-field accuracy** | Which fields are hard. Usually vendor address, buyer name and line items. |
| **Line-item F1** | Are the table rows right? Rows are matched between prediction and truth with the Hungarian algorithm first, so a model that reorders rows or misses one in the middle is not punished for every later row. |
| **ANLS** | How close is a text field? Partial credit, with a 0.5 similarity floor so a value that is mostly wrong scores zero instead of being flattered. |
| **Document exact match** | Is the *whole* invoice right across the key fields? The only metric that reflects "could this skip a human". |
| **Validation pass rate** | What share of extractions satisfy every GST and arithmetic rule. |
| **Auto-approve coverage at 99% precision** | How much data entry actually disappears. |
| **Latency per page** (CPU and GPU) | Whether it is usable. |
| **Cost per 1,000 invoices** | Only meaningful for the VLM comparison. |

## The number worth quoting

"92% field F1" is a model number. The number a business cares about is:

> at 99% precision, **N%** of invoices are auto-approved and never touched by a
> human.

That is a threshold choice, not a model property. `scoring.precision_coverage_curve`
sweeps the threshold over the validation set and `threshold_for_precision` picks
the lowest threshold still meeting the target precision - i.e. the one with the
most coverage. Raise the threshold and fewer mistakes slip through but more
documents go to review; lower it and the reverse. Tune on validation, report on
test.

## Running it

```bash
# Prepare the splits first (vendor-grouped)
python scripts/make_splits.py --input data/real --out data/splits

# Every available engine on the real test split
python evaluation/run_eval.py --data data/real --split data/splits/test.txt --out results

# Experiment E4: what constraint-based correction actually recovers
python evaluation/run_eval.py --data data/real --split data/splits/test.txt \
    --no-correct --out results/no_correction
```

Outputs: `results/<engine>.json` (full per-field breakdown),
`results/comparison.md` (the README table), `results/threshold_curve.json`
(the 99%-precision operating point per engine).

## Experiments

| # | Experiment | Question |
|---|---|---|
| E1 | rules vs LayoutLMv3 vs Donut vs VLM on the real test set | Which approach wins on Indian invoices? |
| E2 | PaddleOCR vs Tesseract vs docTR, LayoutLMv3 fixed | How much of the accuracy is OCR quality? |
| E3 | public only → + synthetic → + real | What is synthetic data worth, and what is real data worth? |
| E4 | with vs without validation-based correction | How much do the rules recover? |
| E5 | digital PDFs vs scans vs phone photos | Where does it struggle? |
| E6 | confidence threshold vs auto-approve rate vs precision | How much human work can safely be removed? |

E2 is a one-line change (`INVOICEIQ_OCR_ENGINE`), which is the reason the OCR
layer is pluggable at all.

## Results

### Rules baseline, synthetic held-out set

Reproduce from a clean checkout - no GPU, no weights, no network:

```bash
python synth/generate.py --count 400 --out data/synthetic --validate
python scripts/make_splits.py --input data/synthetic --out data/synthetic/splits
python evaluation/run_eval.py --data data/synthetic \
    --split data/synthetic/splits/test.txt --engines rules --out results
```

160 held-out documents, **grouped by vendor** so no template in the test set
appears in train, and all 400 pass every validation rule at generation time.

| Engine | Header field F1 | Line-item F1 | Doc exact match | Validation pass | Median latency/page |
|---|---|---|---|---|---|
| Rules baseline | **1.000** | **1.000** | **100.0%** | **100.0%** | ~155 ms |

Latency is per page on one CPU core and moved between 46 ms and 216 ms across
runs on the same machine (the high end was measured with the test suite running
beside it) - the spread is what else that machine was doing, not
anything about the pipeline. Treat it as an order of magnitude rather than a
measurement: it is "fast enough that OCR dominates", not a benchmark.

Per field, all at F1 1.000 with support 160 (74 CGST/SGST, 86 IGST, 29
discount, 159 round-off): vendor_name, vendor_gstin, vendor_address,
buyer_name, buyer_gstin, invoice_number, invoice_date, place_of_supply,
subtotal, discount, cgst, sgst, igst, round_off, total, amount_in_words.

### Read this number correctly

It is a **sanity check, not a result**, and the distinction matters more than
the figure:

- **The generator and the extractor share assumptions.** Both were written in
  this repository, against the same idea of what an invoice looks like. A
  perfect score partly measures that agreement. It is the upper bound the
  pipeline can reach, not the score it will get on someone's invoices.
- **No OCR was involved.** These are digital PDFs with a text layer, so
  `ingest.py` takes the exact-coordinates shortcut and the OCR engine never
  runs. This measures extraction in isolation - which is genuinely useful,
  because it means any error on a scan is attributable to OCR rather than to
  the field logic, but it is not the end-to-end number.
- **Five layouts and eight themes is not the real world.** A vendor-grouped
  split guarantees the *vendor* is unseen; it cannot manufacture template
  diversity the generator does not have.
- **These PDFs came from the built-in writer, not WeasyPrint.** Every record in
  `ground_truth.jsonl` carries `renderer: builtin`: GTK was unavailable on the
  machine that generated them, so `synth/simple_pdf.py` drew all 400 rather
  than the Jinja2 templates being rendered. The two renderers implement the
  same five structures, but the CSS themes only reach the page through
  WeasyPrint, so the visual variety these numbers were measured over is the
  narrower of the two. Check the `renderer` field before comparing runs.
- **What a corpus that cannot fail is worth.** The first four layouts all
  printed the recipient below the supplier, so nothing ever put the two
  parties side by side - and three separate extractors were mis-attributing
  that layout while the corpus read 1.000. Adding `twoup` dropped header F1 to
  0.991 and pointed straight at `vendor_address` (recall 0.800, exactly the 80
  two-up documents). A score of 1.000 is only as strong as the variety behind
  it; this one is now stronger than the identical-looking number before it.
  Making the corpus multi-page did the same thing twice more: once to the
  extractor, and once to `vendor_address` and `buyer_name` at 0.998 - a single
  document whose supplier address ran wider than the heading above it, so a
  column boundary taken from the heading line put its PIN code in the
  recipient's column. Columns are now matched to the nearest heading column
  per line rather than to one fixed boundary.
- **Threshold tuning is degenerate here.** With zero errors in the test set,
  the precision/coverage curve resolves to threshold 0.0 at coverage 1.0:
  there is nothing to trade off. Experiment E6 needs real invoices to mean
  anything, and the rules engine's fixed per-rule confidences would limit it
  even then.

The honest next number requires real labelled invoices, split by vendor. Until
then the LayoutLMv3, Donut and VLM rows stay empty rather than fictional:

| Engine | Header field F1 | Line-item F1 | Doc exact match | Validation pass | Median latency/page |
|---|---|---|---|---|---|
| LayoutLMv3 | – | – | – | – | – |
| Donut | – | – | – | – | – |
| VLM zero-shot | – | – | – | – | – |

### What this run found

Running the evaluation was worth more than the score it produced. Measuring
160 documents instead of one fixture exposed five real defects, every one of
them invisible to a passing test suite:

| Defect | Effect | Caught by |
|---|---|---|
| Negative amounts were not recognised as amount tokens | A round-off of `-0.40` was skipped, the extractor took the *grand total* from the row below as the round-off, and the correction solver then "proved" the correct total wrong and overwrote it | `total` wrong on 3 of 8 sample invoices |
| The solver trusted an out-of-range round-off | A fabricated total replaced a correctly read one | Same |
| The vendor-name scorer rewarded length | A postal address is longer than a business name, so the address won | `vendor_name` = the buyer's address |
| Buyer-block tracking was missing in the name extractor | The recipient's address was read as the supplier's name | Same |
| `buyer_name` and `vendor_address` were never extracted at all | Both fields scored F1 0.000 despite being in the schema, the exports and the review UI | Per-field breakdown |

Header F1 moved 0.874 -> 0.907 -> 0.999 -> 1.000 as these were fixed. The
per-field table is why: a single aggregate would have hidden two fields at
zero behind fourteen at one.

### The training data, checked without a GPU

The LayoutLMv3 and Donut rows are empty, but the code that *builds* their
training data can be wrong long before a GPU is involved - and was. Running
`training/prepare_layoutlm.py` over the corpus reported:

```
Fields that could not be located in the text layer (check these):
  invoice_date            40 / 40
```

The matcher looked for the canonical `2025-01-18` while the page printed
`18-Jan-2025`, so **every** training example carried no date label at all. A
model trained on that dataset could never have learned the field, and nothing
would have said so until the GPU hours were already spent. Field values are now
matched against the printed form first, then the canonical one, then the common
Indian printed forms derived from it - which is what real labelled data needs,
since it has no `_display` field to fall back on.

The Donut target had the same root cause with a milder effect: dates are stored
as `[2025, 1, 18]` and were interpolated straight into the sequence, training
the model to emit a Python list repr for a page reading `18-Jan-2025`. The
downstream parser is lenient enough that nothing visibly broke, so this is a
quality fix rather than a bug fix - but it is a strictly harder generation task
for no benefit. Targets now carry ISO dates.

Both are covered by tests that assert every field present on an invoice is
actually tagged on that invoice, so a silent relapse fails the suite rather
than the training run.

Every number here is reproducible from a script, per project rule 5.

## Reporting failures too

Worth recording alongside the wins, because it is what a reviewer will ask:

- faded thermal receipts (low contrast, vertical streaking)
- handwritten kirana bills
- item tables spanning several pages
- invoices where the "total" is the largest number on the page but not the
  grand total (advance adjustments, previous balance)
- rotated or partially cropped phone photos
