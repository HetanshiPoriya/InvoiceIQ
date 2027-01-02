"""Fine-tune LayoutLMv3 for invoice field extraction.

    python training/train_layoutlm.py --data data/processed/layoutlm --out models/layoutlmv3-invoice

Needs a GPU; a free Colab or Kaggle T4 is enough. See
``training/colab/train_layoutlm.ipynb``.

Two details that decide whether this works:

* **Entity-level F1, not token accuracy.** Token accuracy is dominated by the
  O class - predicting "O" everywhere scores ~90% and extracts nothing. seqeval
  scores whole entities, so "Shree Ganesh Traders" counts only if all three
  words are right.
* **Stage the data.** Public receipts and synthetic invoices teach layout
  cheaply; the small set of real labelled invoices is what closes the domain
  gap. Train on the cheap data first, then fine-tune on the real data, and
  report both numbers - the ablation is more interesting than the final score.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from invoiceiq.config import get_labels  # noqa: E402

BASE_MODEL = "microsoft/layoutlmv3-base"


def report_to(no_mlflow: bool) -> list[str]:
    """Log to MLflow only when it is actually installed.

    ``report_to=["mlflow"]`` makes Transformers construct ``MLflowCallback``,
    which raises ``RuntimeError`` if the package is missing - so a training run
    died at setup on a machine without the ``ml`` extra's optional tracker,
    after the model and dataset had already been built. Detect it instead.
    """
    if no_mlflow:
        return []
    if importlib.util.find_spec("mlflow") is None:
        print(
            "mlflow is not installed; training without experiment tracking "
            "(pip install mlflow, or pass --no-mlflow to silence this)."
        )
        return []
    return ["mlflow"]


def load_examples(path: Path) -> list[dict]:
    with (path / "dataset.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def split_by_vendor(examples: list[dict], val_ratio: float = 0.1, seed: int = 7):
    """Hold out whole vendors, never individual documents.

    One vendor means one template. Splitting documents at random puts the same
    layout on both sides and inflates the validation score, which is how you
    end up shipping a model that only works on invoices it has memorised.
    """
    import random

    groups: dict[str, list[dict]] = {}
    for example in examples:
        groups.setdefault(example.get("vendor_gstin") or example.get("template") or "x", []).append(
            example
        )
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    validation: list[dict] = []
    train: list[dict] = []
    target = len(examples) * val_ratio
    for key in keys:
        (validation if len(validation) < target else train).extend(groups[key])
    return train, validation


def build_dataset(examples: list[dict], processor, label2id: dict[str, int], max_length: int):
    """Encode examples into the tensors LayoutLMv3 expects."""
    import pypdfium2 as pdfium
    from torch.utils.data import Dataset

    class InvoiceDataset(Dataset):
        def __init__(self, rows: list[dict]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int):
            row = self.rows[index]
            path = Path(row["image_path"])
            if path.suffix.lower() == ".pdf":
                # Page 1 unless the example says otherwise: a document that
                # spans pages contributes one example per page, and pairing
                # page 2's words with page 1's image trains on a mismatch.
                page = int(row.get("page", 1)) - 1
                image = pdfium.PdfDocument(str(path))[page].render(scale=200 / 72).to_pil()
            else:
                from PIL import Image

                image = Image.open(path)
            image = image.convert("RGB")

            encoding = processor(
                image,
                row["words"],
                boxes=row["bboxes"],
                word_labels=[label2id.get(tag, 0) for tag in row["tags"]],
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            return {k: v.squeeze(0) for k, v in encoding.items()}

    return InvoiceDataset(examples)


def build_metrics(id2label: dict[int, str]):
    """Entity-level precision, recall and F1, plus a per-field breakdown."""
    import numpy as np

    # Import seqeval here, while the trainer is still being built, not inside
    # ``compute``. Evaluation first runs at the end of epoch one, so a missing
    # seqeval used to throw away a completed epoch of training - an hour on a
    # T4 - to report a dependency that could have been checked in a second.
    from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

    def compute(eval_prediction):
        logits, labels = eval_prediction
        predictions = np.argmax(logits, axis=2)

        true_labels: list[list[str]] = []
        true_predictions: list[list[str]] = []
        for prediction_row, label_row in zip(predictions, labels, strict=True):
            # -100 marks padding and non-initial sub-tokens; they carry no label.
            pairs = [
                (predicted, actual)
                for predicted, actual in zip(prediction_row, label_row, strict=True)
                if actual != -100
            ]
            if not pairs:
                continue
            true_predictions.append([id2label[int(p)] for p, _ in pairs])
            true_labels.append([id2label[int(a)] for _, a in pairs])

        if not true_labels:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        report = classification_report(
            true_labels, true_predictions, output_dict=True, zero_division=0
        )
        metrics = {
            "precision": precision_score(true_labels, true_predictions, zero_division=0),
            "recall": recall_score(true_labels, true_predictions, zero_division=0),
            "f1": f1_score(true_labels, true_predictions, zero_division=0),
        }
        for field, scores in report.items():
            if isinstance(scores, dict) and field not in {"micro avg", "macro avg", "weighted avg"}:
                metrics[f"f1_{field}"] = scores.get("f1-score", 0.0)
        return metrics

    return compute


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=PROJECT_ROOT / "data" / "processed" / "layoutlm"
    )
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "models" / "layoutlmv3-invoice")
    parser.add_argument(
        "--base-model",
        default=BASE_MODEL,
        help="or a previous stage's checkpoint, to continue fine-tuning",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    try:
        import seqeval  # noqa: F401  # build_metrics needs it at trainer-build time
        import torch
        from transformers import (
            EarlyStoppingCallback,
            LayoutLMv3ForTokenClassification,
            LayoutLMv3Processor,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit("Training needs the 'ml' extra: pip install 'invoiceiq[ml]'") from exc

    labels = get_labels()
    id2label, label2id = labels.id2label, labels.label2id

    examples = load_examples(args.data)
    if not examples:
        raise SystemExit(f"No examples in {args.data}. Run training/prepare_layoutlm.py first.")
    train_rows, val_rows = split_by_vendor(examples, args.val_ratio, args.seed)
    print(f"{len(train_rows)} training / {len(val_rows)} validation examples")

    processor = LayoutLMv3Processor.from_pretrained(args.base_model, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        args.base_model, num_labels=len(labels.bio_labels), id2label=id2label, label2id=label2id
    )

    training_args = TrainingArguments(
        output_dir=str(PROJECT_ROOT / "runs" / "layoutlmv3"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        logging_steps=25,
        seed=args.seed,
        report_to=report_to(args.no_mlflow),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=build_dataset(train_rows, processor, label2id, args.max_length),
        eval_dataset=build_dataset(val_rows, processor, label2id, args.max_length),
        compute_metrics=build_metrics(id2label),
        # Small datasets overfit quickly; stop when validation F1 stops moving.
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
    )

    trainer.train()
    metrics = trainer.evaluate()
    print(
        json.dumps({k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)}, indent=2)
    )

    args.out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.out))
    processor.save_pretrained(str(args.out))
    (args.out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str), encoding="utf-8"
    )
    (args.out / "MODEL_CARD.md").write_text(
        f"""# LayoutLMv3 - InvoiceIQ

Fine-tuned from `{args.base_model}` for token classification over Indian GST
invoices ({len(labels.bio_labels)} BIO labels).

- training examples: {len(train_rows)} (validation {len(val_rows)}, split by vendor)
- epochs: {args.epochs}, lr: {args.lr}, effective batch: {args.batch_size * args.grad_accum}
- validation entity F1: {metrics.get("eval_f1", 0):.4f}

## Licence

Derived from `microsoft/layoutlmv3-base`, which is **CC BY-NC-SA 4.0
(non-commercial)**. This checkpoint inherits that restriction. For commercial
use, train LiLT or Donut instead.

## Intended use and limits

Purchase-invoice data entry with human review. Trained largely on synthetic
Indian invoices, so expect a domain gap on unusual real layouts, handwriting
and faded thermal receipts. Never use the output unreviewed for tax filing.
""",
        encoding="utf-8",
    )
    print(f"Saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
