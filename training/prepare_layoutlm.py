"""Build the LayoutLMv3 dataset: words, 0-1000 boxes, BIO tags.

The labels come from the PDF text layer rather than from a human. Because the
synthetic generator rendered the page, we know every field's exact value; so
reading the words back out of the text layer and matching them against those
values gives word-level BIO tags with no annotation step at all. That is the
whole reason the generator writes HTML/PDF instead of images.

Matching is done longest-value-first and is span-aware: "Shree Ganesh Traders"
claims three consecutive words as B- I- I-, and a word already claimed by a
longer field is never re-used by a shorter one. Fuzzy matching covers the small
differences between the rendered string and the extracted tokens (currency
symbols, hyphenation, a stray space).

    python training/prepare_layoutlm.py --input data/synthetic --out data/processed/layoutlm
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from invoiceiq.config import get_labels  # noqa: E402
from invoiceiq.document import Word  # noqa: E402

_NON_ALNUM = re.compile(r"[^0-9a-z]")

#: Fields whose value is a single token and which must not absorb neighbours.
SINGLE_TOKEN_FIELDS = frozenset(
    {"subtotal", "discount", "cgst", "sgst", "igst", "cess", "round_off", "total"}
)


def key(text: str) -> str:
    return _NON_ALNUM.sub("", str(text).lower())


def candidate_values(name: str, record: dict[str, Any]) -> list[str]:
    """Every string a field might legitimately appear as on the page.

    A date is stored canonically ("2025-01-18") and printed however the vendor's
    software chose ("18-Jan-2025", "18/01/2025"). Matching only the canonical
    form finds nothing, which silently left *every* training example with no
    date label at all - the model could never have learned the field.

    The synthetic generator records the printed form as ``<name>_display``, so
    that is tried first. Real labelled data has no such field, so the common
    Indian printed forms are generated from the canonical date as a fallback.
    """
    raw = record.get(name)
    if raw in (None, ""):
        return []

    candidates: list[str] = []
    display = record.get(f"{name}_display")
    if display:
        candidates.append(str(display))

    # The generator writes dates as [year, month, day]; real labelled data
    # writes them as ISO strings. Normalise both to ISO before deriving the
    # printed forms, or the fallback below is unreachable for one of them.
    iso = str(raw).strip()
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        try:
            iso = f"{int(raw[0]):04d}-{int(raw[1]):02d}-{int(raw[2]):02d}"
        except (TypeError, ValueError):
            iso = ""
    if iso:
        candidates.append(iso)

    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", iso)
    if match:
        year, month, day = match.groups()
        months = (
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        )
        name_of_month = months[int(month) - 1]
        candidates += [
            f"{day}-{month}-{year}",
            f"{day}/{month}/{year}",
            f"{day}.{month}.{year}",
            f"{day}-{name_of_month}-{year}",
            f"{day} {name_of_month} {year}",
            f"{day}-{month}-{year[2:]}",
            f"{day}/{month}/{year[2:]}",
            f"{int(day)}-{int(month)}-{year}",
            f"{int(day)}/{int(month)}/{year}",
        ]

    seen: set[str] = set()
    return [c for c in candidates if c and not (c in seen or seen.add(c))]


def find_span(
    words: list[Word], value: str, taken: set[int], max_span: int = 12
) -> tuple[int, int] | None:
    """Locate ``value`` as a run of consecutive unclaimed words."""
    target = key(value)
    if not target:
        return None

    best: tuple[float, int, int] | None = None
    for start in range(len(words)):
        if start in taken:
            continue
        joined = ""
        for end in range(start, min(start + max_span, len(words))):
            if end in taken:
                break
            joined += key(words[end].text)
            if not joined:
                continue
            if len(joined) > len(target) + 6:
                break
            if joined == target:
                return start, end
            # Near-miss: keep the best in case nothing matches exactly.
            if joined.startswith(target) or target.startswith(joined):
                score = len(joined) / max(len(target), 1)
                if 0.75 <= score <= 1.25 and (best is None or abs(1 - score) < abs(1 - best[0])):
                    best = (score, start, end)

    if best is not None:
        return best[1], best[2]
    return None


def tag_words(words: list[Word], record: dict[str, Any]) -> list[str]:
    """Assign a BIO tag to every word from the ground-truth record."""
    labels = get_labels()
    tags = ["O"] * len(words)
    taken: set[int] = set()

    header = [
        (spec["name"], spec["label"], candidate_values(spec["name"], record))
        for spec in labels.header_fields
    ]
    # Longest values first: "Shree Ganesh Traders Pvt Ltd" must claim its words
    # before "Traders" (a different field) can steal one of them.
    header.sort(key=lambda entry: -max((len(v) for v in entry[2]), default=0))

    for name, label, values in header:
        max_span = 1 if name in SINGLE_TOKEN_FIELDS else 12
        for value in values:
            span = find_span(words, value, taken, max_span=max_span)
            if span is None:
                continue
            start, end = span
            for index in range(start, end + 1):
                tags[index] = f"{'B' if index == start else 'I'}-{label}"
                taken.add(index)
            break  # first form that is actually on the page wins

    item_labels = {spec["name"]: spec["label"] for spec in labels.item_fields}
    for item in record.get("line_items") or []:
        for field_name, field_label in item_labels.items():
            value = str(item.get(field_name) or "")
            if not value:
                continue
            span = find_span(words, value, taken, max_span=8)
            if span is None:
                continue
            start, end = span
            for index in range(start, end + 1):
                tags[index] = f"{'B' if index == start else 'I'}-{field_label}"
                taken.add(index)

    return tags


def load_words(path: Path) -> tuple[list[Word], int, int]:
    """Words and page size from a rendered PDF's text layer."""
    import pdfplumber
    import pypdfium2 as pdfium

    renderer = pdfium.PdfDocument(str(path))
    image = renderer[0].render(scale=200 / 72).to_pil()
    with pdfplumber.open(str(path)) as pdf:
        page = pdf.pages[0]
        scale = image.width / max(float(page.width), 1.0)
        words = [
            Word(
                text=w["text"],
                bbox=[
                    int(w["x0"] * scale),
                    int(w["top"] * scale),
                    int(w["x1"] * scale),
                    int(w["bottom"] * scale),
                ],
                conf=1.0,
            )
            for w in page.extract_words(keep_blank_chars=False, use_text_flow=True)
        ]
    return words, image.width, image.height


def prepare(input_dir: Path, out_dir: Path, limit: int | None = None) -> int:
    """Convert generated invoices into LayoutLMv3 training examples."""
    from invoiceiq.ocr.reading_order import sort_reading_order

    ground_truth = input_dir / "ground_truth.jsonl"
    if not ground_truth.exists():
        raise SystemExit(f"No ground_truth.jsonl in {input_dir}. Run synth/generate.py first.")

    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    unmatched: dict[str, int] = {}

    with (
        ground_truth.open(encoding="utf-8") as source,
        (out_dir / "dataset.jsonl").open("w", encoding="utf-8") as sink,
    ):
        for line_number, line in enumerate(source):
            if limit is not None and written >= limit:
                break
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            pdf_path = input_dir / (record.get("pdf_path") or "")
            if not record.get("pdf_path") or not pdf_path.exists():
                continue  # HTML-only run: no text layer to read

            try:
                words, width, height = load_words(pdf_path)
            except Exception as exc:
                print(f"  line {line_number}: could not read {pdf_path.name} ({exc})")
                continue
            words = sort_reading_order(words)
            tags = tag_words(words, record)

            # Track which fields we failed to locate: a field that never matches
            # is a silent labelling bug, and it would quietly teach the model
            # that the field does not exist.
            for spec in get_labels().header_fields:
                if candidate_values(spec["name"], record) and f"B-{spec['label']}" not in tags:
                    unmatched[spec["name"]] = unmatched.get(spec["name"], 0) + 1

            sink.write(
                json.dumps(
                    {
                        "id": record["document_id"],
                        "image_path": str(pdf_path.resolve()),
                        "words": [w.text for w in words],
                        "bboxes": [w.normalized_bbox(width, height) for w in words],
                        "tags": tags,
                        "width": width,
                        "height": height,
                        "template": record.get("template"),
                        "theme": record.get("theme"),
                        "vendor_gstin": record.get("vendor_gstin"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1

    (out_dir / "labels.json").write_text(
        json.dumps(get_labels().bio_labels, indent=2), encoding="utf-8"
    )
    print(f"Wrote {written} examples to {out_dir / 'dataset.jsonl'}")
    if unmatched:
        print("\nFields that could not be located in the text layer (check these):")
        for name, count in sorted(unmatched.items(), key=lambda kv: -kv[1]):
            print(f"  {name:20} {count:5d} / {written}")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    parser.add_argument(
        "--out", type=Path, default=PROJECT_ROOT / "data" / "processed" / "layoutlm"
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    prepare(args.input, args.out, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
