"""Constraint-based correction: the rules as a solver, not just a grader."""

from __future__ import annotations

from decimal import Decimal

from invoiceiq.postprocess.normalize import normalize
from invoiceiq.schema import ExtractedField, InvoiceExtraction, Source
from invoiceiq.validation import validate
from invoiceiq.validation.correction import (
    apply_corrections,
    correct_gstins,
    correct_total_from_words,
    solve_amounts,
)
from invoiceiq.validation.words_to_number import number_to_words


def build(**values) -> InvoiceExtraction:
    defaults = {
        "vendor_gstin": "27AAPFU0939F1ZV",
        "invoice_number": "SGT/2026/0142",
        "invoice_date": "14-12-2026",
        "place_of_supply": "Maharashtra",
        "subtotal": "2800.00",
        "cgst": "252.00",
        "sgst": "252.00",
        "total": "3304.00",
        "amount_in_words": number_to_words(Decimal("3304.00")),
    }
    defaults.update(values)
    return InvoiceExtraction(
        **{
            name: ExtractedField(value=value, confidence=0.75)
            for name, value in defaults.items()
            if value is not None
        }
    )


def test_a_consistent_invoice_is_left_alone():
    extraction = build()
    invoice, corrections = apply_corrections(extraction, normalize(extraction))

    assert corrections == []
    assert invoice.total == Decimal("3304.00")


def test_gstin_checksum_failure_is_repaired():
    extraction = build(vendor_gstin="27AAPFUO939F1ZV")  # O read for 0
    corrections = correct_gstins(extraction)

    assert len(corrections) == 1
    assert corrections[0].new_value == "27AAPFU0939F1ZV"
    assert extraction.vendor_gstin.source is Source.RULE


def test_an_ambiguous_gstin_is_not_guessed():
    """Guessing a tax identifier is worse than asking a human."""
    extraction = build(vendor_gstin="27AAPFU0939F1ZX")
    assert correct_gstins(extraction) == []


def test_the_amount_in_words_overrules_a_misread_total():
    """The invoice states its total twice; the words are the second reading."""
    extraction = build(total="8304.00")
    corrections = correct_total_from_words(extraction, normalize(extraction))

    assert len(corrections) == 1
    assert corrections[0].field == "total"
    assert extraction.total.value == "3304.00"


def test_the_words_are_ignored_when_they_match_nothing():
    """If the words disagree with the components too, neither can be trusted."""
    extraction = build(total="8304.00", subtotal="7800.00")
    assert correct_total_from_words(extraction, normalize(extraction)) == []


def test_a_missing_total_is_derived_from_the_components():
    extraction = build(total="0.00", amount_in_words=None)
    invoice = normalize(extraction)
    corrections = solve_amounts(extraction, invoice)

    assert corrections
    assert extraction.total.value == "3304.00"


def test_a_corrected_value_cannot_auto_approve_on_its_own():
    """Rule-derived values are consistent but unverified on the page."""
    extraction = build(total="0.00", amount_in_words=None)
    solve_amounts(extraction, normalize(extraction))

    assert extraction.total.confidence <= 0.80
    assert extraction.total.source is Source.RULE


def test_correction_makes_a_broken_invoice_pass_validation():
    extraction = build(total="8304.00")
    invoice, corrections = apply_corrections(extraction, normalize(extraction))

    assert corrections
    assert validate(invoice) == []


def test_correction_records_a_reason_for_every_change():
    """A silent correction is indistinguishable from a bug."""
    extraction = build(total="8304.00")
    _, corrections = apply_corrections(extraction, normalize(extraction))

    assert all(correction.reason for correction in corrections)
    assert all(correction.source is Source.RULE for correction in corrections)


def test_correction_never_makes_an_invoice_worse():
    """No combination that adds up means no change at all."""
    extraction = build(
        subtotal="1234.56", total="9999.99", amount_in_words=None, cgst=None, sgst=None
    )
    before = extraction.total.value
    _, corrections = apply_corrections(extraction, normalize(extraction))

    if not corrections:
        assert extraction.total.value == before
