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

Not yet filled in - no fine-tuned checkpoint has been trained for this
repository, so quoting numbers here would be fiction. The table below is the
shape the results take; regenerate it with `make eval`, which writes
`results/comparison.md`.

| Engine | Header field F1 | Line-item F1 | Doc exact match | Validation pass | Median latency/page |
|---|---|---|---|---|---|
| Rules baseline | – | – | – | – | – |
| LayoutLMv3 | – | – | – | – | – |
| Donut | – | – | – | – | – |
| VLM zero-shot | – | – | – | – | – |
| Best + correction | – | – | – | – | – |

What the test suite *does* establish today, on the fixture invoice:

- the rules baseline extracts every header field and both line items correctly
  from a digital PDF, with no validation issues;
- with the grand total corrupted, validation catches `TOTAL_MISMATCH` and the
  correction solver restores the right total from the amount in words;
- 300 of 300 generated synthetic invoices satisfy every validation rule.

Every number above is reproducible from a script, per project rule 5.

## Reporting failures too

Worth recording alongside the wins, because it is what a reviewer will ask:

- faded thermal receipts (low contrast, vertical streaking)
- handwritten kirana bills
- item tables spanning several pages
- invoices where the "total" is the largest number on the page but not the
  grand total (advance adjustments, previous balance)
- rotated or partially cropped phone photos
