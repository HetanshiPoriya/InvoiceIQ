"""Export correctness: numbers stay numbers, sums match the data."""

from __future__ import annotations

import io
from datetime import date
from decimal import Decimal

import pytest

from invoiceiq.export import build_workbook, invoices_csv, line_items_csv, results_json, tally_csv
from invoiceiq.schema import InvoiceExtraction, InvoiceResult, Status


@pytest.fixture
def results(good_invoice):
    second = good_invoice.model_copy(deep=True)
    second.invoice_number = "SGT/2026/0143"
    second.invoice_date = date(2027, 1, 5)
    second.total = Decimal("1180.00")
    second.subtotal = Decimal("1000.00")
    second.cgst = second.sgst = Decimal("90.00")
    second.line_items = []

    return [
        InvoiceResult(
            document_id="doc1",
            extraction=InvoiceExtraction(),
            normalized=good_invoice,
            overall_confidence=0.93,
            status=Status.AUTO_APPROVED,
            engine="rules",
        ),
        InvoiceResult(
            document_id="doc2",
            extraction=InvoiceExtraction(),
            normalized=second,
            overall_confidence=0.88,
            status=Status.APPROVED,
            engine="rules",
        ),
    ]


def test_workbook_has_the_three_expected_sheets(results):
    workbook = build_workbook(results)
    assert workbook.sheetnames == ["Invoices", "Line Items", "GST Summary"]


def test_amounts_are_written_as_numbers_with_a_rupee_format(results):
    """If the total column does not sum in Excel, the export has failed."""
    workbook = build_workbook(results)
    sheet = workbook["Invoices"]
    headers = [cell.value for cell in sheet[1]]
    column = headers.index("Total") + 1

    values = [sheet.cell(row=row, column=column).value for row in (2, 3)]
    assert all(isinstance(v, int | float) for v in values)
    assert sum(values) == pytest.approx(3304.00 + 1180.00)
    assert "#,##0.00" in sheet.cell(row=2, column=column).number_format


def test_dates_are_written_as_dates(results):
    workbook = build_workbook(results)
    sheet = workbook["Invoices"]
    headers = [cell.value for cell in sheet[1]]
    cell = sheet.cell(row=2, column=headers.index("Invoice Date") + 1)

    assert isinstance(cell.value, date)
    assert cell.number_format == "DD-MM-YYYY"


def test_header_row_is_frozen_and_filterable(results):
    sheet = build_workbook(results)["Invoices"]
    assert sheet.freeze_panes == "A2"
    assert sheet.auto_filter.ref is not None


def test_line_items_sheet_links_rows_to_their_invoice(results):
    sheet = build_workbook(results)["Line Items"]
    rows = list(sheet.iter_rows(min_row=2, values_only=True))

    assert len(rows) == 2  # only the first invoice has items
    assert all(row[0] == "SGT/2026/0142" for row in rows)
    assert {row[3] for row in rows} == {"A4 Paper", "Stapler"}


def test_gst_summary_groups_by_month_and_totals_itc(results):
    sheet = build_workbook(results)["GST Summary"]
    rows = list(sheet.iter_rows(min_row=2, values_only=True))
    months = {row[0]: row for row in rows}

    assert set(months) == {"2026-12", "2027-01"}
    # ITC for December = CGST 252 + SGST 252.
    assert months["2026-12"][8] == pytest.approx(504.00)
    assert months["2027-01"][8] == pytest.approx(180.00)


def test_gst_summary_excludes_invoices_with_validation_errors(results, good_invoice):
    """Claiming credit on a broken invoice is the expensive mistake."""
    from invoiceiq.schema import Severity, ValidationIssue

    results[0].issues = [
        ValidationIssue(rule="TOTAL_MISMATCH", severity=Severity.ERROR, message="x", fields=[])
    ]
    sheet = build_workbook(results)["GST Summary"]
    rows = {row[0]: row for row in sheet.iter_rows(min_row=2, values_only=True)}

    assert rows["2026-12"][1] == 0     # no invoices counted
    assert rows["2026-12"][9] == 1     # one excluded
    assert rows["2026-12"][8] == 0     # no ITC claimed


def test_workbook_saves_and_reopens(results, tmp_path):
    from invoiceiq.export import export_to_bytes

    payload = export_to_bytes(results)
    from openpyxl import load_workbook

    reopened = load_workbook(io.BytesIO(payload))
    assert reopened["Invoices"].max_row == 3


def test_invoices_csv_has_one_row_per_document(results):
    lines = invoices_csv(results).strip().splitlines()
    assert len(lines) == 3
    assert "3304.00" in lines[1]


def test_line_items_csv(results):
    lines = line_items_csv(results).strip().splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("Invoice No,Vendor GSTIN,Row")


def test_tally_csv_uses_tally_headers_and_date_format(results):
    body = tally_csv(results)
    assert "Supplier GSTIN/UIN" in body
    assert "Integrated Tax" in body
    assert "14-12-2026" in body


def test_json_export_keeps_confidences_and_issues(results):
    import json

    payload = json.loads(results_json(results))
    assert len(payload) == 2
    assert payload[0]["overall_confidence"] == 0.93
    assert "extraction" in payload[0]
