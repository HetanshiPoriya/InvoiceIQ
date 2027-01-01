"""Evaluation metrics.

The guiding rule: compare values the way a *user* would, not the way a string
comparison would. "Rs 3,304.00" and "3304.00" are the same total, and scoring
them as a miss would make the numbers meaningless. So every comparison
normalises first, using the same parsers the pipeline itself uses.

Four views, because each answers a different question:

* **field F1** - is each field exactly right? The headline accuracy number.
* **ANLS** - how close is a text field? Partial credit, so "Shree Ganesh
  Tradres" is not scored the same as a blank.
* **line-item F1** - are the table rows right? Rows are matched between
  prediction and truth with the Hungarian algorithm before being compared,
  since a model can emit them in a different order or miss one in the middle.
* **document exact match** - is the *whole* invoice right? The only metric that
  reflects "could this skip a human entirely".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from invoiceiq.config import get_labels
from invoiceiq.postprocess.normalize import (
    normalize_gstin,
    parse_amount,
    parse_invoice_date,
    parse_quantity,
    parse_rate,
)

MONEY_FIELDS = frozenset(
    {
        "subtotal",
        "discount",
        "cgst",
        "sgst",
        "igst",
        "cess",
        "round_off",
        "total",
        "unit_price",
        "amount",
    }
)
DATE_FIELDS = frozenset({"invoice_date", "due_date"})
GSTIN_FIELDS = frozenset({"vendor_gstin", "buyer_gstin"})


def normalise(field_name: str, value: Any) -> Any:
    """Canonical form of a field value, for comparison."""
    if value in (None, "", "null"):
        return None
    if field_name in MONEY_FIELDS:
        return parse_amount(str(value))
    if field_name in DATE_FIELDS:
        return parse_invoice_date(str(value))
    if field_name in GSTIN_FIELDS:
        return normalize_gstin(str(value))
    if field_name == "quantity":
        return parse_quantity(str(value))
    if field_name == "tax_rate":
        parsed = parse_rate(str(value))
        return parsed.normalize() if parsed is not None else None
    # Text: case and whitespace are not errors worth counting.
    return " ".join(str(value).split()).lower() or None


def levenshtein(a: str, b: str) -> int:
    try:
        from rapidfuzz.distance import Levenshtein

        return Levenshtein.distance(a, b)
    except ImportError:  # pragma: no cover - rapidfuzz is a core dep
        previous = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            current = [i]
            for j, cb in enumerate(b, start=1):
                current.append(
                    min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
                )
            previous = current
        return previous[-1]


def anls(predicted: str | None, gold: str | None, threshold: float = 0.5) -> float:
    """Average Normalised Levenshtein Similarity for one field.

    Below ``threshold`` similarity the score is zeroed rather than given partial
    credit: a value that is half wrong is wrong, and the threshold is what stops
    ANLS from flattering a model that produces vaguely-right text.
    """
    if not predicted and not gold:
        return 1.0
    if not predicted or not gold:
        return 0.0
    predicted, gold = str(predicted).strip().lower(), str(gold).strip().lower()
    if not predicted or not gold:
        return 0.0
    similarity = 1 - levenshtein(predicted, gold) / max(len(predicted), len(gold))
    return similarity if similarity >= threshold else 0.0


@dataclass
class FieldScore:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    anls_sum: float = 0.0
    anls_count: int = 0

    @property
    def precision(self) -> float:
        denominator = self.true_positive + self.false_positive
        return self.true_positive / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.true_positive + self.false_negative
        return self.true_positive / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def anls(self) -> float:
        return self.anls_sum / self.anls_count if self.anls_count else 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "anls": round(self.anls, 4),
            "support": self.true_positive + self.false_negative,
        }


def score_field(score: FieldScore, field_name: str, predicted: Any, gold: Any) -> None:
    """Update ``score`` with one (prediction, truth) pair."""
    pv, gv = normalise(field_name, predicted), normalise(field_name, gold)

    if gv is not None:
        score.anls_count += 1
        score.anls_sum += anls(str(predicted) if predicted is not None else None, str(gold))

    if pv is not None and pv == gv:
        score.true_positive += 1
        return
    if pv is not None:
        score.false_positive += 1
    if gv is not None:
        score.false_negative += 1


def match_line_items(
    predicted: list[dict], gold: list[dict]
) -> list[tuple[int | None, int | None]]:
    """Pair predicted rows with true rows by description similarity.

    Hungarian assignment on the similarity matrix, so a model that swaps two
    rows or drops one in the middle is not punished for every later row as a
    naive positional comparison would.
    """
    if not predicted and not gold:
        return []
    if not predicted:
        return [(None, j) for j in range(len(gold))]
    if not gold:
        return [(i, None) for i in range(len(predicted))]

    def similarity(p: dict, g: dict) -> float:
        description = anls(p.get("description"), g.get("description"), threshold=0.0)
        pa, ga = normalise("amount", p.get("amount")), normalise("amount", g.get("amount"))
        amount = 1.0 if pa is not None and pa == ga else 0.0
        return 0.65 * description + 0.35 * amount

    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        cost = np.array([[1 - similarity(p, g) for g in gold] for p in predicted])
        rows, columns = linear_sum_assignment(cost)
        pairs = [(int(r), int(c)) for r, c in zip(rows, columns, strict=True) if cost[r][c] < 0.75]
    except ImportError:
        # Greedy fallback so evaluation still runs without SciPy.
        pairs = []
        used: set[int] = set()
        for i, p in enumerate(predicted):
            best = max(
                ((j, similarity(p, g)) for j, g in enumerate(gold) if j not in used),
                key=lambda t: t[1],
                default=None,
            )
            if best and best[1] > 0.25:
                pairs.append((i, best[0]))
                used.add(best[0])

    matched_predicted = {i for i, _ in pairs}
    matched_gold = {j for _, j in pairs}
    pairs += [(i, None) for i in range(len(predicted)) if i not in matched_predicted]
    pairs += [(None, j) for j in range(len(gold)) if j not in matched_gold]
    return pairs


@dataclass
class EvaluationResult:
    fields: dict[str, FieldScore] = field(default_factory=dict)
    item_fields: dict[str, FieldScore] = field(default_factory=dict)
    documents: int = 0
    exact_matches: int = 0
    validation_passes: int = 0
    latency_ms: list[int] = field(default_factory=list)

    @property
    def header_f1(self) -> float:
        scores = [s.f1 for s in self.fields.values() if (s.true_positive + s.false_negative)]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def line_item_f1(self) -> float:
        scores = [s.f1 for s in self.item_fields.values() if (s.true_positive + s.false_negative)]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def document_exact_match(self) -> float:
        return self.exact_matches / self.documents if self.documents else 0.0

    @property
    def validation_pass_rate(self) -> float:
        return self.validation_passes / self.documents if self.documents else 0.0

    @property
    def median_latency_ms(self) -> float:
        if not self.latency_ms:
            return 0.0
        ordered = sorted(self.latency_ms)
        return float(ordered[len(ordered) // 2])

    def summary(self) -> dict[str, Any]:
        return {
            "documents": self.documents,
            "header_field_f1": round(self.header_f1, 4),
            "line_item_f1": round(self.line_item_f1, 4),
            "document_exact_match": round(self.document_exact_match, 4),
            "validation_pass_rate": round(self.validation_pass_rate, 4),
            "median_latency_ms": self.median_latency_ms,
            "per_field": {name: score.as_dict() for name, score in sorted(self.fields.items())},
            "per_item_field": {
                name: score.as_dict() for name, score in sorted(self.item_fields.items())
            },
        }


def evaluate(
    predictions: list[dict], golds: list[dict], key_fields: tuple[str, ...] | None = None
) -> EvaluationResult:
    """Score a set of predictions against ground truth.

    Both lists are dicts of normalized values with a ``line_items`` list, and
    must be in the same order.
    """
    labels = get_labels()
    key_fields = key_fields or labels.key_fields
    header_names = [spec["name"] for spec in labels.header_fields]
    item_names = [spec["name"] for spec in labels.item_fields]

    result = EvaluationResult(
        fields={name: FieldScore() for name in header_names},
        item_fields={name: FieldScore() for name in item_names},
    )

    for predicted, gold in zip(predictions, golds, strict=True):
        result.documents += 1
        if predicted.get("latency_ms"):
            result.latency_ms.append(int(predicted["latency_ms"]))
        if predicted.get("validation_passed"):
            result.validation_passes += 1

        for name in header_names:
            score_field(result.fields[name], name, predicted.get(name), gold.get(name))

        for predicted_index, gold_index in match_line_items(
            predicted.get("line_items") or [], gold.get("line_items") or []
        ):
            predicted_item = (
                (predicted.get("line_items") or [])[predicted_index]
                if predicted_index is not None
                else {}
            )
            gold_item = (gold.get("line_items") or [])[gold_index] if gold_index is not None else {}
            for name in item_names:
                score_field(
                    result.item_fields[name], name, predicted_item.get(name), gold_item.get(name)
                )

        # Document exact match looks only at the key fields: nobody re-keys an
        # invoice because the vendor's address line wrapped differently.
        if all(
            normalise(name, predicted.get(name)) == normalise(name, gold.get(name))
            for name in key_fields
        ):
            result.exact_matches += 1

    return result


def comparison_table(results: dict[str, EvaluationResult]) -> str:
    """Markdown table for the README, one row per engine."""
    header = (
        "| Engine | Header field F1 | Line-item F1 | Doc exact match | "
        "Validation pass | Median latency/page |\n"
        "|---|---|---|---|---|---|\n"
    )
    rows = "".join(
        f"| {name} | {r.header_f1:.3f} | {r.line_item_f1:.3f} | "
        f"{r.document_exact_match:.1%} | {r.validation_pass_rate:.1%} | "
        f"{r.median_latency_ms:.0f} ms |\n"
        for name, r in results.items()
    )
    return header + rows


def money_equal(a: Any, b: Any, tolerance: str = "0.01") -> bool:
    pa, pb = (
        parse_amount(str(a)) if a is not None else None,
        parse_amount(str(b)) if b is not None else None,
    )
    if pa is None or pb is None:
        return pa is pb
    return abs(pa - pb) <= Decimal(tolerance)
