"""Fine-tune Donut (VisionEncoderDecoder) to generate invoice JSON.

    python training/train_donut.py --data data/processed/donut --out models/donut-invoice

Start from ``naver-clova-ix/donut-base-finetuned-cord-v2``, not plain
``donut-base``: CORD is a receipt dataset with line items, so the model already
knows what a receipt is and what nested items look like. Converging from there
takes a fraction of the epochs.

Donut is memory-hungry - the encoder attends over a 1280x960 image. On a free
T4, batch size 1-2 with gradient accumulation is the realistic setting; reduce
the image size before reducing the data if it will not fit.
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

BASE_MODEL = "naver-clova-ix/donut-base-finetuned-cord-v2"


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


def build_dataset(rows: list[dict], processor, max_length: int):
    from PIL import Image
    from torch.utils.data import Dataset

    class DonutDataset(Dataset):
        def __init__(self, examples: list[dict]) -> None:
            self.examples = examples

        def __len__(self) -> int:
            return len(self.examples)

        def __getitem__(self, index: int):
            row = self.examples[index]
            image = Image.open(row["image_path"]).convert("RGB")
            pixel_values = processor(image, random_padding=True, return_tensors="pt").pixel_values

            target = row["target"] + processor.tokenizer.eos_token
            labels = processor.tokenizer(
                target,
                add_special_tokens=False,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).input_ids.squeeze(0)
            # Padding must not contribute to the loss, or the model learns to
            # emit pad tokens.
            labels[labels == processor.tokenizer.pad_token_id] = -100

            return {"pixel_values": pixel_values.squeeze(0), "labels": labels}

    return DonutDataset(rows)


def split_by_vendor(examples: list[dict], val_ratio: float = 0.1, seed: int = 7):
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "processed" / "donut")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "models" / "donut-invoice")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--image-height", type=int, default=1280)
    parser.add_argument("--image-width", type=int, default=960)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    try:
        import torch
        from transformers import (
            DonutProcessor,
            EarlyStoppingCallback,
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
            VisionEncoderDecoderModel,
        )
    except ImportError as exc:
        raise SystemExit("Training needs the 'ml' extra: pip install 'invoiceiq[ml]'") from exc

    examples = load_examples(args.data)
    if not examples:
        raise SystemExit(f"No examples in {args.data}. Run training/prepare_donut.py first.")
    train_rows, val_rows = split_by_vendor(examples, args.val_ratio, args.seed)
    print(f"{len(train_rows)} training / {len(val_rows)} validation examples")

    processor = DonutProcessor.from_pretrained(args.base_model)
    model = VisionEncoderDecoderModel.from_pretrained(args.base_model)

    # Teach the tokenizer our field tokens, then grow the embedding matrix to
    # match - without the resize, generation indexes past the end of it.
    labels = get_labels()
    processor.tokenizer.add_special_tokens({"additional_special_tokens": labels.donut_tokens})
    model.decoder.resize_token_embeddings(len(processor.tokenizer))

    # Invoices need more resolution than a receipt: small print is the content.
    processor.image_processor.size = {"height": args.image_height, "width": args.image_width}
    model.config.encoder.image_size = [args.image_height, args.image_width]
    model.config.decoder.max_length = args.max_length
    model.config.decoder_start_token_id = processor.tokenizer.convert_tokens_to_ids("<s_invoice>")
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.eos_token_id

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(PROJECT_ROOT / "runs" / "donut"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,  # trades compute for memory; needed on a T4
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=25,
        seed=args.seed,
        predict_with_generate=False,
        report_to=report_to(args.no_mlflow),
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=build_dataset(train_rows, processor, args.max_length),
        eval_dataset=build_dataset(val_rows, processor, args.max_length),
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
        f"""# Donut - InvoiceIQ

Fine-tuned from `{args.base_model}` to generate structured JSON directly from
an invoice image (OCR-free).

- training examples: {len(train_rows)} (validation {len(val_rows)}, split by vendor)
- epochs: {args.epochs}, lr: {args.lr}, image: {args.image_height}x{args.image_width}
- validation loss: {metrics.get("eval_loss", 0):.4f}

## Licence

Donut's base weights are MIT, so unlike the LayoutLMv3 checkpoint this one
carries no non-commercial restriction.

## Intended use and limits

Generative: it can produce a well-formed value that is not on the page.
Always pair it with the validation rules, and never use the output unreviewed
for tax filing. Returns no bounding boxes - the app recovers them by matching
values against OCR words.
""",
        encoding="utf-8",
    )
    print(f"Saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
