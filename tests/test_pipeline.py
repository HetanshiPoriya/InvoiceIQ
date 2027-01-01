"""End-to-end extraction on a real PDF, including the correction solver."""

from __future__ import annotations

from decimal import Decimal


def test_rules_engine_extracts_every_header_field(isolated_env, sample_pdf):
    from invoiceiq.pipeline import process_document

    result = process_document(sample_pdf)
    invoice = result.normalized

    assert invoice.vendor_name == "SHREE GANESH TRADERS"
    assert invoice.vendor_gstin == "27AAPFU0939F1ZV"
    assert invoice.buyer_gstin == "27AACCA1234F1Z8"
    assert invoice.invoice_number == "SGT/2026/0142"
    assert invoice.invoice_date.isoformat() == "2026-12-14"
    assert invoice.place_of_supply.startswith("Maharashtra")
    assert invoice.subtotal == Decimal("2800.00")
    assert invoice.cgst == Decimal("252.00")
    assert invoice.sgst == Decimal("252.00")
    assert invoice.total == Decimal("3304.00")


def test_line_items_keep_digits_inside_descriptions(isolated_env, sample_pdf):
    """Column geometry decides where a description ends, not token shape.

    "A4 Paper Ream 75 GSM" must not lose its 75.
    """
    from invoiceiq.pipeline import process_document

    items = process_document(sample_pdf).normalized.line_items

    assert len(items) == 2
    assert items[0].description == "A4 Paper Ream 75 GSM"
    assert items[0].hsn_sac == "4802"
    assert items[0].quantity == Decimal("10.000")
    assert items[0].unit_price == Decimal("250.00")
    assert items[0].amount == Decimal("2500.00")
    assert items[1].description == "Stapler Heavy Duty"
    assert items[1].amount == Decimal("300.00")


def test_a_correct_invoice_raises_no_validation_issues(isolated_env, sample_pdf):
    from invoiceiq.pipeline import process_document

    result = process_document(sample_pdf)

    assert result.issues == []
    assert result.validation_passed


def test_digital_pdf_never_calls_ocr(isolated_env, sample_pdf, monkeypatch):
    """The text-layer shortcut must actually short-circuit OCR."""
    called = False

    def explode(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("OCR should not run on a digital PDF")

    monkeypatch.setattr("invoiceiq.ocr.get_ocr_engine", explode)
    from invoiceiq.pipeline import process_document

    process_document(sample_pdf)
    assert not called


def test_correction_recovers_a_misread_total(isolated_env, broken_pdf):
    """The amount in words is an independent reading of the same number.

    The fixture prints 8304.00 as the grand total while the words say three
    thousand three hundred four, and the components agree with the words.
    """
    from invoiceiq.pipeline import process_document

    result = process_document(broken_pdf, correct=True)

    assert result.normalized.total == Decimal("3304.00")
    assert [c.field for c in result.corrections] == ["total"]
    assert result.corrections[0].old_value == "8304.00"
    assert result.corrections[0].source == "rule"
    assert result.validation_passed


def test_without_correction_the_same_invoice_fails_validation(isolated_env, broken_pdf):
    """Experiment E4 in miniature: what the rules actually recover."""
    from invoiceiq.pipeline import process_document

    result = process_document(broken_pdf, correct=False)

    assert result.normalized.total == Decimal("8304.00")
    assert result.corrections == []
    assert "TOTAL_MISMATCH" in {issue.rule for issue in result.issues}
    assert not result.validation_passed


def test_result_carries_provenance_and_timing(isolated_env, sample_pdf):
    from invoiceiq.pipeline import process_document

    result = process_document(sample_pdf)

    assert result.engine == "rules"
    assert result.pages == 1
    assert result.processing_ms >= 0
    assert result.processed_at is not None
    assert 0.0 <= result.overall_confidence <= 1.0


def test_confidence_is_the_weakest_key_field(isolated_env, sample_pdf):
    """Averaging would hide the one doubtful field review exists to catch."""
    from invoiceiq.pipeline import process_document
    from invoiceiq.scoring import key_field_confidences, overall_confidence

    result = process_document(sample_pdf)
    scores = key_field_confidences(result.extraction)

    assert overall_confidence(result.extraction) == min(scores.values())


def test_compare_engines_returns_one_entry_per_engine(isolated_env, sample_pdf):
    from invoiceiq.pipeline import compare_engines

    outcomes = compare_engines(sample_pdf, ["rules", "layoutlmv3"])

    assert set(outcomes) == {"rules", "layoutlmv3"}
    # No fine-tuned checkpoint in a test environment: an explanation, not a crash.
    assert isinstance(outcomes["layoutlmv3"], str)
