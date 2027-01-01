"""Indian amount-in-words parsing, in both directions."""

from __future__ import annotations

from decimal import Decimal

import pytest

from invoiceiq.validation.words_to_number import number_to_words, words_to_number


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ("Rupees Three Thousand Three Hundred Four Only", "3304.00"),
        (
            "Rupees One Lakh Twenty Three Thousand Four Hundred Fifty Six and Fifty Paise Only",
            "123456.50",
        ),
        (
            "INR Twelve Crore Thirty Four Lakh Fifty Six Thousand Seven Hundred Eighty Nine Only",
            "123456789.00",
        ),
        ("Rupees Two Thousand and 50/100 Only", "2000.50"),
        ("Rupees Ninety Nine Only", "99.00"),
        ("Rupees Ten Lakh Only", "1000000.00"),
        ("Rupees Nine Hundred Five and Five Paise", "905.05"),
        ("rupees five hundred only", "500.00"),
    ],
)
def test_words_to_number(words, expected):
    assert words_to_number(words) == Decimal(expected)


def test_thousand_is_not_split_on_its_embedded_and():
    """'thousand' contains 'and'; splitting on the substring loses the value.

    This was a real bug: "One Lakh Twenty Three Thousand..." parsed as 100023.
    """
    value = words_to_number(
        "Rupees One Lakh Twenty Three Thousand Four Hundred Fifty Six and Fifty Paise Only"
    )
    assert value == Decimal("123456.50")


def test_unparseable_text_returns_none():
    """None means "cannot check", which must not be read as "mismatch"."""
    assert words_to_number("garbage text here") is None
    assert words_to_number("") is None
    assert words_to_number(None) is None


@pytest.mark.parametrize(
    "amount",
    ["0.00", "1.00", "99.99", "100.00", "3304.00", "123456.50", "1000000.05", "123456789.00"],
)
def test_round_trip(amount):
    """Rendering then parsing must return the original number."""
    value = Decimal(amount)
    rendered = number_to_words(value)
    assert words_to_number(rendered) == value


def test_number_to_words_uses_indian_grouping():
    assert "Lakh" in number_to_words(Decimal("123456.00"))
    assert "Crore" in number_to_words(Decimal("12345678.00"))
    assert number_to_words(Decimal("0.00")) == "Rupees Zero Only"
