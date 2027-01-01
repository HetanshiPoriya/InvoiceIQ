"""GST validation rules: tax type, rates, tax amount, dates."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from invoiceiq.schema import Severity
from invoiceiq.validation import validate
from invoiceiq.validation.gst_rules import check_dates, check_tax_amount, check_tax_type
from invoiceiq.validation.words_to_number import number_to_words


def rules(issues) -> set[str]:
    return {issue.rule for issue in issues}


def test_a_correct_invoice_raises_nothing(good_invoice):
    assert validate(good_invoice) == []


def test_same_state_supply_must_charge_cgst_and_sgst(good_invoice):
    """Vendor and buyer both in 27: IGST is the wrong head."""
    invoice = good_invoice.model_copy(deep=True)
    invoice.cgst = invoice.sgst = None
    invoice.igst = Decimal("504.00")

    assert "TAX_TYPE_SHOULD_BE_CGST_SGST" in rules(check_tax_type(invoice))


def test_interstate_supply_must_charge_igst(good_invoice):
    """Vendor in Maharashtra, buyer in Karnataka: CGST+SGST is wrong."""
    invoice = good_invoice.model_copy(deep=True)
    invoice.buyer_gstin = "29AACCA1234F1Z5"
    invoice.place_of_supply = "Karnataka"

    assert "TAX_TYPE_SHOULD_BE_IGST" in rules(check_tax_type(invoice))


def test_cgst_must_equal_sgst(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.cgst = Decimal("300.00")
    invoice.sgst = Decimal("204.00")

    assert "CGST_SGST_UNEQUAL" in rules(check_tax_type(invoice))


def test_igst_and_cgst_together_is_an_error(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.igst = Decimal("100.00")

    assert "TAX_TYPE_MIXED" in rules(check_tax_type(invoice))


def test_nil_rated_invoice_is_not_flagged(good_invoice):
    """No tax at all is legitimate - exempt or nil-rated supply."""
    invoice = good_invoice.model_copy(deep=True)
    invoice.cgst = invoice.sgst = invoice.igst = Decimal("0.00")
    invoice.total = invoice.subtotal

    assert check_tax_type(invoice) == []


def test_tax_amount_must_match_the_rate(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.cgst = invoice.sgst = Decimal("100.00")

    assert "TAX_AMOUNT_MISMATCH" in rules(check_tax_amount(invoice))


def test_tax_is_checked_against_the_subtotal_after_discount(good_invoice):
    """A trade discount reduces the taxable value.

    Checking 18% against the gross subtotal flags every discounted invoice as
    wrong - a bug the synthetic generator's self-check caught.
    """
    invoice = good_invoice.model_copy(deep=True)
    invoice.discount = Decimal("800.00")          # taxable value becomes 2000.00
    invoice.cgst = invoice.sgst = Decimal("180.00")  # 18% of 2000 = 360, half each
    invoice.total = Decimal("2360.00")
    invoice.amount_in_words = number_to_words(Decimal("2360.00"))

    assert check_tax_amount(invoice) == []
    assert validate(invoice) == []


def test_mixed_rates_skip_the_tax_amount_check(good_invoice):
    """With two rates on one invoice the effective rate is unknowable here."""
    invoice = good_invoice.model_copy(deep=True)
    invoice.line_items[0].tax_rate = Decimal("5")

    assert check_tax_amount(invoice) == []


def test_unconfigured_rate_is_a_warning(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    for item in invoice.line_items:
        item.tax_rate = Decimal("17")

    issues = validate(invoice)
    assert "TAX_RATE_INVALID" in rules(issues)
    assert all(i.severity is Severity.WARNING for i in issues if i.rule == "TAX_RATE_INVALID")


def test_future_date_is_a_warning(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.invoice_date = date.today() + timedelta(days=30)

    assert "DATE_IN_FUTURE" in rules(check_dates(invoice))


def test_very_old_date_is_a_warning(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.invoice_date = date.today() - timedelta(days=2000)

    assert "DATE_TOO_OLD" in rules(check_dates(invoice))


def test_due_date_before_invoice_date_is_a_warning(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.due_date = invoice.invoice_date - timedelta(days=5)

    assert "DUE_DATE_BEFORE_INVOICE_DATE" in rules(check_dates(invoice))


def test_missing_required_fields_are_errors(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.vendor_gstin = None
    invoice.total = None

    issues = validate(invoice)
    assert "REQUIRED_FIELDS_MISSING" in rules(issues)
    missing = next(i for i in issues if i.rule == "REQUIRED_FIELDS_MISSING")
    assert set(missing.fields) == {"vendor_gstin", "total"}
    assert missing.severity is Severity.ERROR


def test_invalid_gstin_is_reported_per_party(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.buyer_gstin = "27AACCA1234F1ZX"

    issues = validate(invoice)
    assert "GSTIN_CHECKSUM_FAILED" in rules(issues)
    assert any("buyer_gstin" in i.fields for i in issues)
