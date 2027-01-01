"""Run every engine over a test split and write the comparison tables.

    python evaluation/run_eval.py --data data/synthetic --out results
    python evaluation/run_eval.py --data data/real --engines rules,layoutlmv3,donut

Writes ``results/<engine>.json`` per engine, ``results/comparison.md`` for the
README, and ``results/threshold_curve.json`` for experiment E6.

Two reminders this script exists to enforce:

* evaluate on **real, held-out** invoices. Synthetic scores are a sanity check,
  not a result - a model can score 0.99 on its own generator and still fail on
  a creased photograph;
* split by **vendor**, so a layout seen in training never appears in the test
  set (``scripts/make_splits.py`` does this).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import EvaluationResult, comparison_table, evaluate  # noqa: E402

from invoiceiq.engines import ENGINE_NAMES, EngineUnavailable, get_engine  # noqa: E402
from invoiceiq.scoring import threshold_for_precision  # noqa: E402


def load_ground_truth(data_dir: Path, split_file: Path | None) -> list[dict[str, Any]]:
    ground_truth_path = data_dir / "ground_truth.jsonl"
    if not ground_truth_path.exists():
        raise SystemExit(f"No ground_truth.jsonl in {data_dir}")

    wanted: set[str] | None = None
    if split_file and split_file.exists():
        wanted = {
            line.strip()
            for line in split_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    records: list[dict[str, Any]] = []
    with ground_truth_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if wanted is not None and record.get("document_id") not in wanted:
                continue
            records.append(record)
    return records


def resolve_source(data_dir: Path, record: dict) -> Path | None:
    """The file to feed the pipeline: prefer the PDF, fall back to an image."""
    for key in ("pdf_path", "image_path", "file_path"):
        value = record.get(key)
        if value:
            candidate = data_dir / value
            if candidate.exists():
                return candidate
    for pattern in (
        f"**/{record['document_id']}.pdf",
        f"**/{record['document_id']}.png",
        f"**/{record['document_id']}.jpg",
    ):
        found = next(data_dir.glob(pattern), None)
        if found is not None:
            return found
    return None


def to_comparable(normalized) -> dict[str, Any]:
    """Flatten a NormalizedInvoice into the dict the metrics expect."""
    payload = json.loads(normalized.model_dump_json())
    payload["line_items"] = [
        {k: v for k, v in item.items() if k != "position"} for item in payload.get("line_items", [])
    ]
    return payload


def run_engine(
    engine_name: str, records: list[dict], data_dir: Path, correct: bool = True
) -> tuple[EvaluationResult, list[tuple[float, bool]]]:
    """Evaluate one engine; also returns (confidence, correct) per document."""
    from invoiceiq.pipeline import process_document

    predictions: list[dict[str, Any]] = []
    golds: list[dict[str, Any]] = []
    threshold_records: list[tuple[float, bool]] = []
    failures = 0

    for record in records:
        source = resolve_source(data_dir, record)
        if source is None:
            continue
        gold = {
            key: record.get(key)
            for key in record
            if key not in {"line_items", "tax_breakup", "template", "theme"}
        }
        gold["line_items"] = record.get("line_items") or []

        try:
            result = process_document(
                source, document_id=record["document_id"], engine_name=engine_name, correct=correct
            )
        except Exception as exc:
            failures += 1
            print(f"  {record['document_id']}: {exc}")
            continue

        prediction = to_comparable(result.normalized)
        prediction["latency_ms"] = result.processing_ms
        prediction["validation_passed"] = result.validation_passed
        predictions.append(prediction)
        golds.append(gold)

        from metrics import normalise

        is_correct = all(
            normalise(field, prediction.get(field)) == normalise(field, gold.get(field))
            for field in ("vendor_gstin", "invoice_number", "invoice_date", "total")
        )
        threshold_records.append((result.overall_confidence, is_correct))

    if failures:
        print(f"  ({failures} document(s) could not be processed)")
    return evaluate(predictions, golds), threshold_records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "real")
    parser.add_argument("--split", type=Path, default=None, help="e.g. data/splits/test.txt")
    parser.add_argument("--engines", default=",".join(ENGINE_NAMES))
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--no-correct",
        action="store_true",
        help="disable constraint-based correction (experiment E4: measure what the rules recover)",
    )
    args = parser.parse_args()

    records = load_ground_truth(args.data, args.split)
    if args.limit:
        records = records[: args.limit]
    if not records:
        raise SystemExit("No records to evaluate.")
    print(f"Evaluating {len(records)} document(s) from {args.data}\n")

    args.out.mkdir(parents=True, exist_ok=True)
    results: dict[str, EvaluationResult] = {}
    curves: dict[str, Any] = {}

    for engine_name in [n.strip() for n in args.engines.split(",") if n.strip()]:
        try:
            if not get_engine(engine_name).is_available:
                print(f"{engine_name}: not available, skipping")
                continue
        except (EngineUnavailable, ValueError) as exc:
            print(f"{engine_name}: {exc}")
            continue

        print(f"{engine_name}...")
        result, threshold_records = run_engine(
            engine_name, records, args.data, correct=not args.no_correct
        )
        results[engine_name] = result

        summary = result.summary()
        (args.out / f"{engine_name}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(
            f"  header F1 {result.header_f1:.3f} | items F1 {result.line_item_f1:.3f} | "
            f"exact {result.document_exact_match:.1%} | "
            f"validation {result.validation_pass_rate:.1%} | "
            f"{result.median_latency_ms:.0f} ms\n"
        )

        operating_point = threshold_for_precision(threshold_records, 0.99)
        curves[engine_name] = {
            "records": len(threshold_records),
            "at_99_precision": operating_point,
        }

    if not results:
        raise SystemExit("No engine could be evaluated.")

    table = comparison_table(results)
    (args.out / "comparison.md").write_text(table, encoding="utf-8")
    (args.out / "threshold_curve.json").write_text(json.dumps(curves, indent=2), encoding="utf-8")

    print(table)
    for engine_name, curve in curves.items():
        point = curve["at_99_precision"]
        if point:
            print(
                f"{engine_name}: at 99% precision, {point['coverage']:.1%} of documents "
                f"auto-approve (threshold {point['threshold']})"
            )
        else:
            print(f"{engine_name}: no threshold reaches 99% precision on this set")

    print(f"\nWrote results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
