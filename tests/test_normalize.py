"""Amount, date, quantity and GSTIN normalisation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from invoiceiq.postprocess.normalize import (
    normalize_gstin,
    parse_amount,
    parse_invoice_date,
    parse_quantity,
    parse_rate,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1,23,456.50", "123456.50"),   # Indian digit grouping
        ("123,456.50", "123456.50"),    # Western grouping
        ("₹ 3,304.00", "3304.00"),
        ("Rs.3304/-", "3304.00"),
        ("Rs 3304", "3304.00"),
        ("INR 3,304.00", "3304.00"),
        ("3304", "3304.00"),
        ("3304,00", "3304.00"),          # comma as the decimal mark
        ("3.304.00", "3304.00"),         # dot used for thousands
        ("(250.00)", "-250.00"),         # bracketed negative
        ("-250.00", "-250.00"),
        ("2,500.00 Cr", "2500.00"),
        ("12O0.00", "1200.00"),          # OCR read 0 as the letter O
        ("0.00", "0.00"),
    ],
)
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == Decimal(expected)


@pytest.mark.parametrize("raw", ["", "abc", None, "-", "N/A"])
def test_parse_amount_rejects_non_amounts(raw):
    assert parse_amount(raw) is None


def test_money_is_exact():
    """Decimal, not float: 0.1 + 0.2 must be 0.3 on an invoice."""
    total = parse_amount("0.10") + parse_amount("0.20")
    assert total == Decimal("0.30")
    assert str(total) == "0.30"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("03/04/2026", date(2026, 4, 3)),     # day-first: 3 April, not 4 March
        ("14-12-2026", date(2026, 12, 14)),
        ("14.12.2026", date(2026, 12, 14)),
        ("14-Dec-26", date(2026, 12, 14)),
        ("14 December 2026", date(2026, 12, 14)),
        ("2026-12-14", date(2026, 12, 14)),
        ("Date: 14-12-2026", date(2026, 12, 14)),
    ],
)
def test_parse_invoice_date(raw, expected):
    assert parse_invoice_date(raw) == expected


def test_dayfirst_is_the_indian_default():
    assert parse_invoice_date("03/04/2026").month == 4
    assert parse_invoice_date("03/04/2026", dayfirst=False).month == 3


def test_parse_invoice_date_rejects_nonsense():
    assert parse_invoice_date("not a date") is None
    assert parse_invoice_date(None) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("10", "10.000"), ("10 kg", "10.000"), ("0.500", "0.500"), ("2 Pcs", "2.000")],
)
def test_parse_quantity_strips_units(raw, expected):
    assert parse_quantity(raw) == Decimal(expected)


@pytest.mark.parametrize(
    ("raw", "expected"), [("18%", "18.00"), ("18", "18.00"), ("9 + 9", "18.00"), ("2.5%", "2.50")]
)
def test_parse_rate(raw, expected):
    assert parse_rate(raw) == Decimal(expected)


def test_normalize_gstin_fixes_character_classes_by_position():
    """The format is rigid, so an O where a digit belongs is certainly a zero."""
    assert normalize_gstin("27AAPFUO939F1ZV") == "27AAPFU0939F1ZV"
    assert normalize_gstin("27aapfu0939f1zv") == "27AAPFU0939F1ZV"
    assert normalize_gstin("27-AAPFU 0939F1ZV") == "27AAPFU0939F1ZV"


def test_normalize_gstin_leaves_wrong_lengths_alone():
    """Too short to reason about positions: clean it, but do not invent digits."""
    assert normalize_gstin("27AAPFU") == "27AAPFU"
    assert normalize_gstin(None) is None
