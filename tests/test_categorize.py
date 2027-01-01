"""Expense categorisation: HSN codes first, description text second."""

from __future__ import annotations

from decimal import Decimal

import pytest

from invoiceiq.categorize import (
    categorize_invoice,
    categorize_line,
    category_from_hsn,
    category_from_text,
)
from invoiceiq.config import get_categories
from invoiceiq.schema import NormalizedInvoice, NormalizedLineItem


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("4820", "Office Supplies"),
        ("8471", "IT Equipment"),
        ("998313", "Software & Subscriptions"),
        ("9965", "Freight & Logistics"),
        ("9401", "Furniture & Fixtures"),
    ],
)
def test_hsn_prefix_match(code, expected):
    assert category_from_hsn(code) == expected


def test_longer_hsn_prefix_wins():
    """4820 (notebooks) must beat chapter 48 (paper as raw material)."""
    assert category_from_hsn("48") == "Raw Material"
    assert category_from_hsn("4820") == "Office Supplies"


def test_ambiguous_prefix_defers_to_text():
    """9971 covers both bank charges and insurance, so the code cannot decide."""
    assert category_from_hsn("9971") is None
    assert (
        categorize_line(NormalizedLineItem(description="Fire policy premium", hsn_sac="9971"))
        == "Insurance"
    )
    assert (
        categorize_line(NormalizedLineItem(description="Bank charges for NEFT", hsn_sac="9971"))
        == "Bank & Finance Charges"
    )


@pytest.mark.parametrize("code", [None, "", "abc", "9"])
def test_unusable_codes_are_not_guessed(code):
    assert category_from_hsn(code) is None


def test_hsn_beats_a_misleading_description():
    """The code is authoritative; "paper" in a laptop's description must not win."""
    item = NormalizedLineItem(description="Laptop with paper-white display", hsn_sac="8471")
    assert categorize_line(item) == "IT Equipment"


def test_keywords_match_on_word_boundaries():
    """ "pen" must not fire inside "expenditure"."""
    assert category_from_text("Monthly expenditure summary") is None
    assert category_from_text("Ball pen box of 10") == "Office Supplies"


def test_unknown_line_falls_back_to_the_default():
    default = get_categories().default
    assert categorize_line(NormalizedLineItem(description="Zorbium flange")) == default


def test_invoice_category_follows_the_largest_line():
    """One invoice is one purchase; the biggest line decides where it is booked."""
    invoice = NormalizedInvoice(
        line_items=[
            NormalizedLineItem(
                position=1, description="A4 Paper", hsn_sac="4802", amount=Decimal("2500")
            ),
            NormalizedLineItem(
                position=2, description="Dell laptop", hsn_sac="8471", amount=Decimal("62000")
            ),
        ]
    )
    categorize_invoice(invoice)
    assert invoice.category == "IT Equipment"
    assert [item.category for item in invoice.line_items] == ["Office Supplies", "IT Equipment"]


def test_invoice_with_no_usable_lines_falls_back_to_the_vendor_name():
    invoice = NormalizedInvoice(vendor_name="Sharma Courier & Transport")
    categorize_invoice(invoice)
    assert invoice.category == "Freight & Logistics"


def test_invoice_with_nothing_to_go_on_is_uncategorised():
    invoice = NormalizedInvoice()
    categorize_invoice(invoice)
    assert invoice.category == get_categories().default


def test_categorisation_is_deterministic_on_a_tie():
    """Equal value and count: the same invoice must always land in one bucket."""

    def build() -> NormalizedInvoice:
        return NormalizedInvoice(
            line_items=[
                NormalizedLineItem(position=1, description="Ball pen", amount=Decimal("100")),
                NormalizedLineItem(position=2, description="Laptop", amount=Decimal("100")),
            ]
        )

    first, second = build(), build()
    categorize_invoice(first)
    categorize_invoice(second)
    assert first.category == second.category


def test_pipeline_fills_categories(sample_pdf):
    from invoiceiq.pipeline import process_document

    result = process_document(sample_pdf)
    assert result.normalized.category == "Office Supplies"
    assert all(item.category for item in result.normalized.line_items)
