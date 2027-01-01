"""Fetch the public receipt datasets and convert them to our format.

SROIE and CORD are the benchmarks worth reporting against, because published
numbers exist for them. Neither contains a GSTIN, a CGST/SGST split or an HSN
code, which is exactly why the synthetic generator exists - but they are still
the cheapest way to pre-train the layout understanding before the Indian data
goes in.

Licences differ per dataset and none of them are ours to redistribute, so this
downloads from the Hugging Face Hub at the user's own request rather than
vendoring anything into the repo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DATASETS = {
    # name: (hub id, what it gives us)
    "cord": ("naver-clova-ix/cord-v2", "~1000 Indonesian receipts WITH line items"),
    "sroie": ("darentang/sroie", "~1000 scanned receipts, header fields only"),
    "funsd": ("nielsr/funsd-layoutlmv3", "199 forms, key-value linking"),
}


def download(name: str, out_dir: Path) -> int:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - optional extra
        raise SystemExit(
            "Dataset download needs the 'ml' extra: pip install 'invoiceiq[ml]'"
        ) from exc

    hub_id, description = DATASETS[name]
    print(f"Downloading {name} ({hub_id}): {description}")
    dataset = load_dataset(hub_id)
    target = out_dir / name
    target.mkdir(parents=True, exist_ok=True)

    written = 0
    for split, rows in dataset.items():
        split_dir = target / split
        (split_dir / "images").mkdir(parents=True, exist_ok=True)
        with (split_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
            for index, row in enumerate(rows):
                record: dict = {"id": f"{name}_{split}_{index:05d}"}
                image = row.get("image")
                if image is not None:
                    image_path = split_dir / "images" / f"{record['id']}.png"
                    image.convert("RGB").save(image_path)
                    record["image"] = str(image_path.relative_to(target))
                for key in ("words", "bboxes", "ner_tags", "labels", "ground_truth"):
                    if key in row:
                        record[key] = row[key]
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                written += 1
        print(f"  {split}: {len(rows)} records")

    (target / "LICENCE_NOTE.txt").write_text(
        f"Downloaded from https://huggingface.co/datasets/{hub_id}\n"
        "Check and honour the dataset's own licence before publishing results "
        "or redistributing anything derived from it.\n",
        encoding="utf-8",
    )
    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=f"datasets: {', '.join(DATASETS)} (default: cord sroie)",
    )
    # No `choices` here: argparse validates the *default* against choices too, so
    # a list default plus choices makes the no-argument form impossible. The
    # names are checked below instead.
    parser.add_argument("datasets", nargs="*", default=["cord", "sroie"])
    parser.add_argument("--out", type=Path, default=Path("data/public"))
    args = parser.parse_args()

    names = args.datasets or ["cord", "sroie"]
    unknown = [name for name in names if name not in DATASETS]
    if unknown:
        parser.error(
            f"unknown dataset(s): {', '.join(unknown)}. Choose from {', '.join(DATASETS)}."
        )

    total = 0
    for name in names:
        total += download(name, args.out)
    print(f"\nWrote {total} records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
