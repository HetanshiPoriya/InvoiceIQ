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


def test_vlm_fallback_is_off_unless_configured(monkeypatch, sample_pdf):
    """Regression: the fallback was implemented and threshold-configured but
    nothing ever enabled it, so the branch was unreachable."""
    from invoiceiq import config, pipeline

    config.get_settings.cache_clear()
    assert config.get_settings().vlm_fallback_enabled is False

    calls: list[str] = []
    original = pipeline.get_engine

    def spy(name):
        calls.append(name)
        return original(name)

    monkeypatch.setattr(pipeline, "get_engine", spy)
    pipeline.process_document(sample_pdf, engine_name="rules")
    assert "vlm" not in calls


def test_vlm_fallback_is_reachable_when_enabled(monkeypatch, sample_pdf):
    """With vlm.fallback on, a low-confidence document does try the VLM.

    The VLM engine is unavailable here (no API key, optional extra), so the
    pipeline must fall back to the original result rather than fail - which is
    the behaviour that matters in production too.
    """
    from invoiceiq import config, pipeline

    monkeypatch.setenv("INVOICEIQ_VLM_FALLBACK_ENABLED", "true")
    config.get_settings.cache_clear()
    try:
        assert config.get_settings().vlm_fallback_enabled is True

        # Force the document below the fallback threshold.
        monkeypatch.setattr(pipeline, "needs_vlm_fallback", lambda confidence: True)
        attempted: list[str] = []
        original = pipeline.get_engine

        def spy(name):
            attempted.append(name)
            if name == "vlm":
                from invoiceiq.engines import EngineUnavailable

                raise EngineUnavailable("no API key in tests")
            return original(name)

        monkeypatch.setattr(pipeline, "get_engine", spy)
        result = pipeline.process_document(sample_pdf, engine_name="rules")

        assert "vlm" in attempted
        assert result.engine == "rules"  # unavailable fallback must not lose the result
        assert result.normalized.total is not None
    finally:
        config.get_settings.cache_clear()


def test_buyer_gstin_is_never_attributed_to_the_vendor(tmp_path):
    """Regression: with the vendor's GSTIN line missing, the rules engine read
    the buyer's GSTIN - two lines below "Bill To:" - as the vendor's.

    This is the worst error the engine can make here: the buyer's own GSTIN
    passes every format and checksum check, so nothing downstream would catch
    it, and it would silently authorise an input tax credit claim against the
    wrong registration. A blank field sent to review is strictly better.
    """
    from pdf_builder import write_invoice_without_vendor_gstin

    from invoiceiq.pipeline import process_document

    result = process_document(write_invoice_without_vendor_gstin(tmp_path / "damaged.pdf"))

    from invoiceiq.schema import Status

    assert result.normalized.vendor_gstin is None
    assert result.normalized.buyer_gstin == "27AACCA1234F1Z8"
    assert result.status is not Status.AUTO_APPROVED


def test_vendor_gstin_is_still_read_when_it_is_present(sample_pdf):
    """The buyer-block fix must not cost us the ordinary case."""
    from invoiceiq.pipeline import process_document

    result = process_document(sample_pdf)
    assert result.normalized.vendor_gstin == "27AAPFU0939F1ZV"
    assert result.normalized.buyer_gstin == "27AACCA1234F1Z8"


def test_a_truncated_document_warns_the_reviewer(tmp_path, monkeypatch):
    """Pages dropped at the cap must reach the review UI as an issue.

    Without it the reviewer sees "the totals do not add up" on a document whose
    later pages were never read, with nothing connecting the two. A WARNING,
    not an ERROR: the pages that were read may hold a complete invoice.
    """
    import pypdfium2 as pdfium
    from pdf_builder import build_pdf

    from invoiceiq.config import get_settings
    from invoiceiq.pipeline import process_document

    monkeypatch.setenv("INVOICEIQ_MAX_PAGES", "2")
    monkeypatch.setenv("INVOICEIQ_OCR_ENGINE", "none")
    get_settings.cache_clear()
    try:
        parts = [
            build_pdf(
                [
                    (40, 50, "SHREE GANESH TRADERS", 14),
                    (40, 70, "GSTIN: 27AAPFU0939F1ZV", 9),
                    (380, 50, "Invoice No: 77", 9),
                    (380, 64, "Date: 14-12-2026", 9),
                    (360, 300, "Grand Total", 10),
                    (505, 300, "2500.00", 10),
                ]
                if i == 0
                else [(40, 50, f"Annexure {i}", 11)],
                tmp_path / f"p{i}.pdf",
            )
            for i in range(4)
        ]
        merged = pdfium.PdfDocument.new()
        for part in parts:
            merged.import_pages(pdfium.PdfDocument(str(part)))
        long_pdf = tmp_path / "long.pdf"
        merged.save(str(long_pdf))

        result = process_document(str(long_pdf), document_id="truncated")

        truncation = [i for i in result.issues if i.rule == "PAGES_TRUNCATED"]
        assert len(truncation) == 1
        assert truncation[0].severity == "WARNING"
        assert "2 more were skipped" in truncation[0].message
        assert result.pages == 2
    finally:
        get_settings.cache_clear()


def test_a_short_document_carries_no_truncation_warning(sample_pdf):
    from invoiceiq.pipeline import process_document

    result = process_document(str(sample_pdf), document_id="short")
    assert not [i for i in result.issues if i.rule == "PAGES_TRUNCATED"]
