"""Confidence scoring and the auto-approve decision.

No extractor is right every time, so the useful question is not "is the model
accurate?" but "which documents can skip a human?". The answer is a threshold,
and the threshold is a business decision expressed as a trade-off:

* raise it  -> fewer mistakes slip through, more documents go to review
* lower it  -> less human work, more wrong data in the ledger

So tune it on the validation set: pick the lowest threshold at which the
auto-approved slice is >= 99% correct, then report what share of documents that
covers. "92% field F1" is a model number; "we removed 64% of the data entry at
99% precision" is the one that matters.

The overall score is the **minimum** confidence across the key fields, not the
mean. An invoice with a perfect vendor name and a doubtful total is a doubtful
invoice; averaging would hide exactly the case review exists to catch.
"""

from __future__ import annotations

from invoiceiq.config import Thresholds, get_labels, get_settings
from invoiceiq.schema import (
    ExtractedField,
    InvoiceExtraction,
    Severity,
    Status,
    ValidationIssue,
)


def key_field_confidences(extraction: InvoiceExtraction) -> dict[str, float]:
    """Confidence per key field; a missing field scores zero."""
    scores: dict[str, float] = {}
    for name in get_labels().key_fields:
        field = extraction.field(name)
        scores[name] = field.confidence if field is not None and field.present else 0.0
    return scores


def overall_confidence(extraction: InvoiceExtraction) -> float:
    """The weakest key field decides the document's score."""
    scores = key_field_confidences(extraction)
    return min(scores.values()) if scores else 0.0


def line_item_confidence(extraction: InvoiceExtraction) -> float:
    """Mean confidence across item descriptions and amounts."""
    values: list[float] = []
    for item in extraction.line_items:
        for field in (item.description, item.amount):
            if field.present:
                values.append(field.confidence)
    return sum(values) / len(values) if values else 0.0


def decide_status(
    extraction: InvoiceExtraction,
    issues: list[ValidationIssue],
    thresholds: Thresholds | None = None,
) -> tuple[float, Status]:
    """Return ``(confidence, status)``.

    A validation ERROR blocks auto-approval regardless of confidence: a
    confidently extracted invoice whose totals do not add up is confidently
    wrong, and that is the case the rules exist to catch.
    """
    thresholds = thresholds or get_settings().thresholds
    confidence = overall_confidence(extraction)
    has_error = any(issue.severity is Severity.ERROR for issue in issues)

    if confidence >= thresholds.auto_approve and not has_error:
        return confidence, Status.AUTO_APPROVED
    return confidence, Status.NEEDS_REVIEW


def needs_vlm_fallback(confidence: float, thresholds: Thresholds | None = None) -> bool:
    """Whether to retry a low-confidence document with the VLM engine."""
    thresholds = thresholds or get_settings().thresholds
    return confidence < thresholds.vlm_fallback


def fields_needing_review(
    extraction: InvoiceExtraction,
    issues: list[ValidationIssue] | None = None,
    thresholds: Thresholds | None = None,
) -> set[str]:
    """Field names the review UI should highlight.

    Two reasons to highlight: low confidence, or a validation rule naming the
    field. The second matters because a field can be read perfectly and still be
    implicated - TOTAL_MISMATCH points at every amount involved.
    """
    thresholds = thresholds or get_settings().thresholds
    flagged: set[str] = set()

    for name, field in extraction.header_fields().items():
        if not field.present or field.confidence < thresholds.field_review:
            flagged.add(name)
    for issue in issues or []:
        flagged.update(issue.fields)

    return flagged


def confidence_band(field: ExtractedField, thresholds: Thresholds | None = None) -> str:
    """``high`` / ``medium`` / ``low``, for colouring the UI."""
    thresholds = thresholds or get_settings().thresholds
    if not field.present:
        return "low"
    if field.confidence >= thresholds.auto_approve:
        return "high"
    if field.confidence >= thresholds.field_review:
        return "medium"
    return "low"


def precision_coverage_curve(
    records: list[tuple[float, bool]], steps: int = 21
) -> list[dict[str, float]]:
    """Precision and coverage across candidate thresholds.

    ``records`` is ``(confidence, was_correct)`` per document from the
    validation set; the output feeds the threshold-tuning table in
    ``docs/EVALUATION.md`` and experiment E6.
    """
    if not records:
        return []
    curve: list[dict[str, float]] = []
    for step in range(steps):
        threshold = step / (steps - 1)
        auto = [correct for confidence, correct in records if confidence >= threshold]
        coverage = len(auto) / len(records)
        precision = (sum(auto) / len(auto)) if auto else 1.0
        curve.append(
            {
                "threshold": round(threshold, 3),
                "coverage": round(coverage, 4),
                "precision": round(precision, 4),
                "auto_approved": len(auto),
            }
        )
    return curve


def threshold_for_precision(
    records: list[tuple[float, bool]], target_precision: float = 0.99
) -> dict[str, float] | None:
    """Lowest threshold meeting ``target_precision`` - i.e. the most coverage.

    This is the number to quote: "at 99% precision, N% of invoices are
    auto-approved".
    """
    candidates = [
        point
        for point in precision_coverage_curve(records)
        if point["precision"] >= target_precision and point["auto_approved"] > 0
    ]
    return max(candidates, key=lambda p: p["coverage"]) if candidates else None
