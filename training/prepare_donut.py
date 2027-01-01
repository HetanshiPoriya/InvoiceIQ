"""Build the Donut dataset: page image -> target token sequence.

Donut is trained as a translator: given the pixels, write the JSON. So each
example is simply (image, sequence), where the sequence is the ground truth
serialised with our field tokens:

    <s_invoice><s_vendor_name>Shree Ganesh Traders</s_vendor_name>...</s_invoice>

No OCR, no boxes, no BIO tags - which is precisely Donut's appeal and also why
it needs more data to learn the same thing.

    python training/prepare_donut.py --input data/synthetic --out data/processed/donut
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from invoiceiq.config import get_labels  # noqa: E402
from invoiceiq.engines.donut import DonutEngine  # noqa: E402


def render_page(pdf_path: Path, out_path: Path, dpi: int = 150) -> None:
    """Rasterise page 1. Donut reads pixels, so this is the actual input.

    150 DPI is a compromise: the encoder resizes to 1280x960 anyway, and
    rendering larger just slows the data pipeline down.
    """
    import pypdfium2 as pdfium

    image = pdfium.PdfDocument(str(pdf_path))[0].render(scale=dpi / 72).to_pil().convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG")


def prepare(input_dir: Path, out_dir: Path, limit: int | None = None, dpi: int = 150) -> int:
    ground_truth = input_dir / "ground_truth.jsonl"
    if not ground_truth.exists():
        raise SystemExit(f"No ground_truth.jsonl in {input_dir}. Run synth/generate.py first.")

    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    with (
        ground_truth.open(encoding="utf-8") as source,
        (out_dir / "dataset.jsonl").open("w", encoding="utf-8") as sink,
    ):
        for line in source:
            if limit is not None and written >= limit:
                break
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            pdf_path = input_dir / (record.get("pdf_path") or "")
            if not record.get("pdf_path") or not pdf_path.exists():
                continue

            document_id = record["document_id"]
            image_path = images_dir / f"{document_id}.png"
            try:
                render_page(pdf_path, image_path, dpi)
            except Exception as exc:
                print(f"  {document_id}: could not render ({exc})")
                continue

            sink.write(
                json.dumps(
                    {
                        "id": document_id,
                        "image_path": str(image_path.resolve()),
                        "target": DonutEngine.to_sequence(record),
                        "ground_truth": {
                            spec["name"]: record.get(spec["name"])
                            for spec in get_labels().header_fields
                        }
                        | {"line_items": record.get("line_items")},
                        "vendor_gstin": record.get("vendor_gstin"),
                        "template": record.get("template"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1

    (out_dir / "special_tokens.json").write_text(
        json.dumps(get_labels().donut_tokens, indent=2), encoding="utf-8"
    )
    print(f"Wrote {written} examples to {out_dir / 'dataset.jsonl'}")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "processed" / "donut")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()
    prepare(args.input, args.out, args.limit, args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
