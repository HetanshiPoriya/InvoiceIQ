"""Confidence scoring, status decisions and threshold tuning."""

from __future__ import annotations

from invoiceiq.config import Thresholds
from invoiceiq.schema import (
    ExtractedField,
    InvoiceExtraction,
    Severity,
    Status,
    ValidationIssue,
)
from invoiceiq.scoring import (
    confidence_band,
    decide_status,
    fields_needing_review,
    overall_confidence,
    precision_coverage_curve,
    threshold_for_precision,
)

THRESHOLDS = Thresholds(auto_approve=0.90, field_review=0.70, vlm_fallback=0.50)


def extraction(**confidences) -> InvoiceExtraction:
    defaults = {"vendor_gstin": 0.95, "invoice_number": 0.95, "invoice_date": 0.95, "total": 0.95}
    defaults.update(confidences)
    return InvoiceExtraction(
        **{
            name: ExtractedField(value=f"value-{name}", confidence=confidence)
            for name, confidence in defaults.items()
        }
    )


def test_confidence_is_the_minimum_across_key_fields():
    """The weakest field decides: averaging hides the doubtful one."""
    assert overall_confidence(extraction(total=0.40)) == 0.40


def test_a_missing_key_field_scores_zero():
    incomplete = extraction()
    incomplete.total = ExtractedField.empty()
    assert overall_confidence(incomplete) == 0.0


def test_confident_and_clean_auto_approves():
    confidence, status = decide_status(extraction(), [], THRESHOLDS)
    assert status is Status.AUTO_APPROVED
    assert confidence == 0.95


def test_low_confidence_needs_review():
    _, status = decide_status(extraction(total=0.60), [], THRESHOLDS)
    assert status is Status.NEEDS_REVIEW


def test_a_validation_error_blocks_auto_approval_whatever_the_confidence():
    """Confidently extracted but arithmetically wrong is confidently wrong."""
    issues = [
        ValidationIssue(
            rule="TOTAL_MISMATCH", severity=Severity.ERROR, message="x", fields=["total"]
        )
    ]
    confidence, status = decide_status(extraction(), issues, THRESHOLDS)

    assert confidence == 0.95
    assert status is Status.NEEDS_REVIEW


def test_a_warning_alone_does_not_block_auto_approval():
    issues = [
        ValidationIssue(rule="DATE_TOO_OLD", severity=Severity.WARNING, message="x", fields=[])
    ]
    _, status = decide_status(extraction(), issues, THRESHOLDS)

    assert status is Status.AUTO_APPROVED


def test_fields_needing_review_covers_low_confidence_and_rule_targets():
    issues = [
        ValidationIssue(
            rule="TOTAL_MISMATCH",
            severity=Severity.ERROR,
            message="x",
            fields=["subtotal", "total"],
        )
    ]
    flagged = fields_needing_review(extraction(invoice_number=0.50), issues, THRESHOLDS)

    assert "invoice_number" in flagged  # low confidence
    assert "subtotal" in flagged  # named by a rule despite being confident


def test_confidence_bands():
    assert confidence_band(ExtractedField(value="x", confidence=0.95), THRESHOLDS) == "high"
    assert confidence_band(ExtractedField(value="x", confidence=0.80), THRESHOLDS) == "medium"
    assert confidence_band(ExtractedField(value="x", confidence=0.10), THRESHOLDS) == "low"
    assert confidence_band(ExtractedField.empty(), THRESHOLDS) == "low"


def test_precision_coverage_curve_trades_one_against_the_other():
    records = [(0.99, True), (0.95, True), (0.92, True), (0.85, False), (0.40, False)]
    curve = precision_coverage_curve(records, steps=11)

    at_zero = next(p for p in curve if p["threshold"] == 0.0)
    assert at_zero["coverage"] == 1.0
    assert at_zero["precision"] == 0.6

    # Coverage must fall monotonically as the threshold rises.
    coverages = [p["coverage"] for p in curve]
    assert coverages == sorted(coverages, reverse=True)


def test_threshold_for_precision_maximises_coverage():
    """The number to quote: how much human work disappears at 99% precision."""
    records = [(0.99, True), (0.95, True), (0.92, True), (0.85, False), (0.40, False)]
    point = threshold_for_precision(records, 0.99)

    assert point is not None
    assert point["precision"] == 1.0
    assert point["coverage"] == 0.6  # three of five documents


def test_threshold_returns_none_when_the_target_is_unreachable():
    assert threshold_for_precision([(0.99, False), (0.98, False)], 0.99) is None


def test_empty_input():
    assert precision_coverage_curve([]) == []
    assert threshold_for_precision([]) is None
