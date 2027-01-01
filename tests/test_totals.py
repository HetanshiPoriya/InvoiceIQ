"""Arithmetic validation: subtotals, totals, round-off, amount in words."""

from __future__ import annotations

from decimal import Decimal

from invoiceiq.schema import Severity
from invoiceiq.validation.totals import (
    check_amount_in_words,
    check_line_item_math,
    check_round_off,
    check_subtotal,
    check_total,
    expected_total,
)


def test_correct_invoice_passes_every_arithmetic_check(good_invoice):
    assert check_subtotal(good_invoice) is None
    assert check_total(good_invoice) is None
    assert check_line_item_math(good_invoice) == []
    assert check_amount_in_words(good_invoice) is None


def test_expected_total_includes_every_component(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.discount = Decimal("100.00")
    invoice.cess = Decimal("50.00")
    invoice.round_off = Decimal("-0.40")

    # 2800 - 100 + 252 + 252 + 50 - 0.40
    assert expected_total(invoice) == Decimal("3253.60")


def test_total_mismatch_is_an_error(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.total = Decimal("8304.00")

    issue = check_total(invoice)
    assert issue is not None
    assert issue.rule == "TOTAL_MISMATCH"
    assert issue.severity is Severity.ERROR
    assert "3304.00" in issue.message


def test_total_within_tolerance_passes(good_invoice):
    """Invoices round in several places; +/- Rs 1 is not an error."""
    invoice = good_invoice.model_copy(deep=True)
    invoice.total = Decimal("3304.50")

    assert check_total(invoice) is None


def test_subtotal_must_equal_the_sum_of_line_amounts(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.subtotal = Decimal("3000.00")

    issue = check_subtotal(invoice)
    assert issue is not None
    assert issue.rule == "SUBTOTAL_MISMATCH"


def test_line_item_math_is_a_warning_not_an_error(good_invoice):
    """Per-unit discounts make legitimate exceptions common."""
    invoice = good_invoice.model_copy(deep=True)
    invoice.line_items[0].amount = Decimal("2000.00")

    issues = check_line_item_math(invoice)
    assert len(issues) == 1
    assert issues[0].severity is Severity.WARNING
    assert "Row 1" in issues[0].message


def test_round_off_larger_than_a_rupee_is_suspicious(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.round_off = Decimal("5.00")

    issue = check_round_off(invoice)
    assert issue is not None
    assert issue.rule == "ROUND_OFF_TOO_LARGE"


def test_amount_in_words_disagreeing_with_digits_is_flagged(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.amount_in_words = "Rupees Eight Thousand Three Hundred Four Only"

    issue = check_amount_in_words(invoice)
    assert issue is not None
    assert issue.rule == "AMOUNT_IN_WORDS_MISMATCH"


def test_unparseable_words_do_not_produce_a_false_alarm(good_invoice):
    """Cannot check is not the same as mismatch."""
    invoice = good_invoice.model_copy(deep=True)
    invoice.amount_in_words = "????"

    assert check_amount_in_words(invoice) is None


def test_checks_are_skipped_when_inputs_are_missing(good_invoice):
    invoice = good_invoice.model_copy(deep=True)
    invoice.subtotal = None

    assert check_total(invoice) is None
    assert check_subtotal(invoice) is None
