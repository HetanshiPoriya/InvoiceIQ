"""Plain-English questions: parsing, and the figures they resolve to."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from invoiceiq.ask import (
    EXAMPLES,
    _money,
    answer,
    fiscal_year,
    match_category,
    match_vendor,
    parse_metric,
    parse_period,
)

TODAY = date(2027, 1, 15)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How much input tax credit is available?", "itc"),
        ("What ITC can we claim?", "itc"),
        ("How many invoices are waiting for review?", "count"),
        ("Total GST paid last month", "tax"),
        ("How much IGST did we pay?", "tax"),
        ("Top vendors this year", "top_vendors"),
        ("Spend by category", "by_category"),
        ("How much did we spend on travel?", "spend"),
    ],
)
def test_parse_metric(question, expected):
    assert parse_metric(question) == expected


@pytest.mark.parametrize(
    ("question", "start", "end"),
    [
        ("spend last month", date(2026, 12, 1), date(2026, 12, 31)),
        ("spend in November 2026", date(2026, 11, 1), date(2026, 11, 30)),
        ("spend in 2026-11", date(2026, 11, 1), date(2026, 11, 30)),
        ("spend in FY 2026-27", date(2026, 4, 1), date(2027, 3, 31)),
        ("spend in 2025", date(2025, 1, 1), date(2025, 12, 31)),
        ("spend last year", date(2026, 1, 1), date(2026, 12, 31)),
    ],
)
def test_parse_period(question, start, end):
    assert parse_period(question, TODAY)[:2] == (start, end)


def test_a_bare_month_means_the_most_recent_one():
    """Asked in January, "in November" is last November, not next."""
    assert parse_period("GST in November", TODAY)[0] == date(2026, 11, 1)


def test_no_period_means_everything():
    assert parse_period("how much have we spent", TODAY) == (None, None, "all time")


def test_indian_fiscal_year_runs_april_to_march():
    assert fiscal_year(2026) == (date(2026, 4, 1), date(2027, 3, 31))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Decimal("0"), "Rs 0.00"),
        (Decimal("1234.5"), "Rs 1,234.50"),
        (Decimal("123456.50"), "Rs 1,23,456.50"),
        (Decimal("12345678.9"), "Rs 1,23,45,678.90"),
    ],
)
def test_money_uses_indian_digit_grouping(value, expected):
    assert _money(value) == expected


def test_match_category_by_name_or_by_a_single_word():
    names = ["Office Supplies", "Travel", "IT Equipment"]
    assert match_category("spend on office supplies", names) == "Office Supplies"
    assert match_category("how much travel did we book", names) == "Travel"
    assert match_category("spend on nothing in particular", names) is None


def test_match_vendor_is_fuzzy():
    names = ["SHREE GANESH TRADERS PVT LTD"]
    assert match_vendor("gst paid to shree ganesh", names) == names[0]
    assert match_vendor("gst paid to tata motors", names) is None


def _approved_invoice(api_client, sample_pdf):
    upload = api_client.post(
        "/documents", files={"files": ("inv.pdf", sample_pdf.read_bytes(), "application/pdf")}
    )
    document_id = upload.json()["documents"][0]["id"]
    api_client.put(f"/documents/{document_id}/review", json={"corrections": {}, "approve": True})
    return document_id


def test_empty_question_is_refused_with_examples():
    reply = answer("", session=None)
    assert reply.understood is False
    assert reply.suggestions == EXAMPLES


def test_spend_question_reports_the_real_total(api_client, sample_pdf):
    _approved_invoice(api_client, sample_pdf)
    reply = api_client.get("/ask", params={"q": "How much did we spend in December 2026?"}).json()
    assert reply["understood"] is True
    assert "3,304.00" in reply["answer"]
    assert reply["rows"][0]["total"] == pytest.approx(3304.00)


def test_gst_question_separates_tax_from_total(api_client, sample_pdf):
    _approved_invoice(api_client, sample_pdf)
    reply = api_client.get("/ask", params={"q": "Total GST paid in December 2026"}).json()
    assert reply["metric"] == "tax"
    assert "504.00" in reply["answer"]


def test_category_filter_is_applied(api_client, sample_pdf):
    _approved_invoice(api_client, sample_pdf)
    hit = api_client.get("/ask", params={"q": "spend on office supplies in December 2026"}).json()
    miss = api_client.get("/ask", params={"q": "spend on travel in December 2026"}).json()
    assert "3,304.00" in hit["answer"]
    assert "No accepted invoices" in miss["answer"]


def test_unreviewed_invoices_are_never_counted(api_client, sample_pdf):
    """Only accepted documents are reportable figures."""
    api_client.post(
        "/documents", files={"files": ("inv.pdf", sample_pdf.read_bytes(), "application/pdf")}
    )
    reply = api_client.get("/ask", params={"q": "How much did we spend in December 2026?"}).json()
    assert "No accepted invoices" in reply["answer"]

    pending = api_client.get("/ask", params={"q": "How many invoices need review?"}).json()
    assert pending["rows"][0]["invoices"] == 1


def test_top_vendors_question(api_client, sample_pdf):
    _approved_invoice(api_client, sample_pdf)
    reply = api_client.get("/ask", params={"q": "Top vendors in December 2026"}).json()
    assert reply["metric"] == "top_vendors"
    assert "SHREE GANESH TRADERS" in reply["answer"].upper()


def test_itc_question_requires_a_vendor_gstin(api_client, sample_pdf):
    _approved_invoice(api_client, sample_pdf)
    reply = api_client.get("/ask", params={"q": "How much ITC is available in FY 2026-27?"}).json()
    assert reply["metric"] == "itc"
    assert reply["rows"][0]["itc"] == pytest.approx(504.00)


# --- malformed periods ----------------------------------------------------
#
# parse_period fed its month straight to date(), so anything matching
# \b(\d{4})-(\d{2})\b became a month number. "spend in 2026-27" - which is how
# an Indian financial year is written without the FY prefix, so a question a
# user would really ask - raised "month must be in 1..12" out of GET /ask as a
# 500, and "spend in 0000-01" did the same with "year 0 is out of range".


@pytest.mark.parametrize(
    "question",
    [
        "spend in 2026-13",
        "spend in 2026-00",
        "spend in 9999-99",
        "spend in 0000-01",
        "FY 0000",
        "spend in 2026-02-30",
        "total for 2026-99",
    ],
)
def test_an_impossible_period_does_not_raise(question):
    """It may parse to anything sensible or to nothing; it may not crash."""
    start, end, label = parse_period(question, TODAY)
    assert isinstance(label, str) and label
    if start is not None and end is not None:
        assert start <= end


@pytest.mark.parametrize(
    ("question", "start", "end", "label"),
    [
        # A bare year span is the financial year in Indian accounting.
        ("spend in 2026-27", date(2026, 4, 1), date(2027, 3, 31), "FY 2026-27"),
        ("spend in 2026-2027", date(2026, 4, 1), date(2027, 3, 31), "FY 2026-27"),
        ("spend in 2026/27", date(2026, 4, 1), date(2027, 3, 31), "FY 2026-27"),
    ],
)
def test_a_bare_year_span_is_read_as_a_financial_year(question, start, end, label):
    assert parse_period(question, TODAY) == (start, end, label)


def test_an_ambiguous_span_keeps_the_iso_month_reading():
    """2011-12 is both "December 2011" and a financial year.

    The ISO reading wins, because "FY 2011-12" is available for the other one
    and silently reinterpreting an ISO month would be the worse surprise.
    """
    assert parse_period("spend in 2011-12", TODAY)[:2] == (date(2011, 12, 1), date(2011, 12, 31))
    assert parse_period("spend in FY 2011-12", TODAY)[:2] == (date(2011, 4, 1), date(2012, 3, 31))


def test_year_boundaries_are_handled_from_january():
    """Asked on 2 January, "last month" and "last quarter" are both last year."""
    january = date(2027, 1, 2)
    assert parse_period("spend last month", january)[:2] == (
        date(2026, 12, 1),
        date(2026, 12, 31),
    )
    assert parse_period("spend last quarter", january) == (
        date(2026, 10, 1),
        date(2026, 12, 31),
        "Q4 2026",
    )
    assert parse_period("spend in November", january)[0] == date(2026, 11, 1)
