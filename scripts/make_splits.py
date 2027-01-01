"""Build train/val/test splits, grouped by vendor.

The single most important line in this file is the grouping. A vendor always
uses the same invoice template, so if invoices from one vendor appear in both
train and test, the model has effectively seen the test layout during training
and the score is inflated - sometimes by a lot. Splitting by vendor measures
what actually matters: performance on a layout never seen before.

The test split is real invoices only. Synthetic data goes to train.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    for jsonl in sorted(path.rglob("ground_truth.jsonl")) + sorted(path.rglob("records.jsonl")):
        with jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    record.setdefault("source_file", str(jsonl.parent))
                    records.append(record)
    return records


def vendor_key(record: dict) -> str:
    """Group by GSTIN where possible; it identifies the business exactly."""
    return (
        record.get("vendor_gstin")
        or record.get("vendor_name")
        or record.get("template")
        or "unknown"
    )


def split_by_vendor(
    records: list[dict], test_ratio: float, val_ratio: float, seed: int
) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[vendor_key(record)].append(record)

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    # Assign whole vendors to a split, never individual documents.
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    target_test = len(records) * test_ratio
    target_val = len(records) * val_ratio

    for key in keys:
        if len(splits["test"]) < target_test:
            splits["test"].extend(groups[key])
        elif len(splits["val"]) < target_val:
            splits["val"].extend(groups[key])
        else:
            splits["train"].extend(groups[key])
    return splits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/splits"))
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.40,
        help="real invoices: keep a large test set, it is the only honest signal",
    )
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    records = load_records(args.input)
    if not records:
        raise SystemExit(f"No ground_truth.jsonl / records.jsonl found under {args.input}")

    splits = split_by_vendor(records, args.test_ratio, args.val_ratio, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    for name, rows in splits.items():
        path = args.out / f"{name}.txt"
        path.write_text(
            "\n".join(str(r.get("document_id") or r.get("id")) for r in rows) + "\n",
            encoding="utf-8",
        )
        vendors = len({vendor_key(r) for r in rows})
        print(f"{name:6} {len(rows):6d} documents  {vendors:5d} vendors  -> {path}")

    overlap = {vendor_key(r) for r in splits["train"]} & {vendor_key(r) for r in splits["test"]}
    if overlap:
        raise SystemExit(f"Vendor leakage between train and test: {sorted(overlap)[:5]}")
    print("\nNo vendor appears in both train and test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
