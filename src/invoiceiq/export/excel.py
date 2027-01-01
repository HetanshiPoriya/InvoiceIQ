"""Excel export.

The point of this file is that the output is a *spreadsheet*, not a picture of
one. Amounts are written as numbers with a rupee format, dates as real dates.
If an accountant cannot select the total column and see a sum in the status bar,
the export has failed at its only job.

Three sheets:
  Invoices    one row per document
  Line Items  one row per item, linked by invoice number
  GST Summary by month: taxable value, each tax head, and ITC available
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from typing import Any

from invoiceiq.schema import InvoiceResult

MONEY_FORMAT = "₹#,##0.00"
DATE_FORMAT = "DD-MM-YYYY"
QTY_FORMAT = "#,##0.000"

INVOICE_COLUMNS: tuple[tuple[str, str, str], ...] = (
    # (header, attribute, number format)
    ("Invoice Date", "invoice_date", DATE_FORMAT),
    ("Vendor", "vendor_name", ""),
    ("Vendor GSTIN", "vendor_gstin", ""),
    ("Invoice No", "invoice_number", ""),
    ("Place of Supply", "place_of_supply", ""),
    ("Taxable Value", "subtotal", MONEY_FORMAT),
    ("Discount", "discount", MONEY_FORMAT),
    ("CGST", "cgst", MONEY_FORMAT),
    ("SGST", "sgst", MONEY_FORMAT),
    ("IGST", "igst", MONEY_FORMAT),
    ("Cess", "cess", MONEY_FORMAT),
    ("Round Off", "round_off", MONEY_FORMAT),
    ("Total", "total", MONEY_FORMAT),
)
ITEM_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("Description", "description", ""),
    ("HSN/SAC", "hsn_sac", ""),
    ("Quantity", "quantity", QTY_FORMAT),
    ("Unit Price", "unit_price", MONEY_FORMAT),
    ("Tax Rate %", "tax_rate", "0.00"),
    ("Amount", "amount", MONEY_FORMAT),
)


def _require_openpyxl():
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError as exc:  # pragma: no cover - openpyxl is a core dep
        raise ImportError("Excel export needs openpyxl") from exc
    return Workbook, Font, PatternFill, Alignment, get_column_letter


def _as_number(value: Any) -> Any:
    """openpyxl writes Decimal as text; floats are fine for display."""
    return float(value) if isinstance(value, Decimal) else value


def _style_header(sheet, columns: int, Font, PatternFill, Alignment) -> None:
    fill = PatternFill("solid", fgColor="1F2937")
    for column in range(1, columns + 1):
        cell = sheet.cell(row=1, column=column)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = fill
        cell.alignment = Alignment(vertical="center")
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions


def _autosize(sheet, get_column_letter, minimum: int = 10, maximum: int = 48) -> None:
    widths: dict[int, int] = {}
    for row in sheet.iter_rows():
        for cell in row:
            if cell.value is not None:
                widths[cell.column] = max(widths.get(cell.column, 0), len(str(cell.value)))
    for column, width in widths.items():
        sheet.column_dimensions[get_column_letter(column)].width = min(
            max(width + 2, minimum), maximum
        )


def build_workbook(results: list[InvoiceResult]):
    """Build the workbook in memory."""
    Workbook, Font, PatternFill, Alignment, get_column_letter = _require_openpyxl()
    workbook = Workbook()

    invoices = workbook.active
    invoices.title = "Invoices"
    headers = [h for h, _, _ in INVOICE_COLUMNS] + ["Status", "Confidence", "Engine", "Issues"]
    invoices.append(headers)

    items_sheet = workbook.create_sheet("Line Items")
    items_sheet.append(["Invoice No", "Vendor GSTIN", "Row", *[h for h, _, _ in ITEM_COLUMNS]])

    for result in results:
        invoice = result.normalized
        row = [_as_number(getattr(invoice, attr, None)) for _, attr, _ in INVOICE_COLUMNS]
        row += [
            str(result.status),
            round(result.overall_confidence, 3),
            result.engine,
            len(result.issues),
        ]
        invoices.append(row)
        written = invoices.max_row
        for index, (_, _, fmt) in enumerate(INVOICE_COLUMNS, start=1):
            if fmt:
                invoices.cell(row=written, column=index).number_format = fmt

        for item in invoice.line_items:
            items_sheet.append(
                [
                    invoice.invoice_number,
                    invoice.vendor_gstin,
                    item.position + 1,
                    *[_as_number(getattr(item, attr, None)) for _, attr, _ in ITEM_COLUMNS],
                ]
            )
            item_row = items_sheet.max_row
            for index, (_, _, fmt) in enumerate(ITEM_COLUMNS, start=4):
                if fmt:
                    items_sheet.cell(row=item_row, column=index).number_format = fmt

    _build_gst_summary(workbook, results, Font, PatternFill, Alignment)

    for sheet, column_count in (
        (invoices, len(headers)),
        (items_sheet, 3 + len(ITEM_COLUMNS)),
    ):
        _style_header(sheet, column_count, Font, PatternFill, Alignment)
        _autosize(sheet, get_column_letter)
    _autosize(workbook["GST Summary"], get_column_letter)

    return workbook


def _build_gst_summary(
    workbook, results: list[InvoiceResult], Font, PatternFill, Alignment
) -> None:
    """Per-month taxable value, tax by head, and ITC available.

    ITC is the GST already paid to suppliers that the business can set off
    against its own liability - so it is simply the sum of the tax heads on
    valid purchase invoices. Invoices with validation errors are excluded and
    counted separately: claiming credit on a broken invoice is the expensive
    mistake this whole system exists to prevent.
    """
    sheet = workbook.create_sheet("GST Summary")
    sheet.append(
        [
            "Month",
            "Invoices",
            "Taxable Value",
            "CGST",
            "SGST",
            "IGST",
            "Cess",
            "Total",
            "ITC Available",
            "Excluded (errors)",
        ]
    )

    buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "count": 0,
            "subtotal": Decimal("0"),
            "cgst": Decimal("0"),
            "sgst": Decimal("0"),
            "igst": Decimal("0"),
            "cess": Decimal("0"),
            "total": Decimal("0"),
            "excluded": 0,
        }
    )

    for result in results:
        invoice = result.normalized
        month = invoice.invoice_date.strftime("%Y-%m") if invoice.invoice_date else "unknown"
        bucket = buckets[month]
        if not result.validation_passed:
            bucket["excluded"] += 1
            continue
        bucket["count"] += 1
        for key in ("subtotal", "cgst", "sgst", "igst", "cess", "total"):
            value = getattr(invoice, key, None)
            if value is not None:
                bucket[key] += value

    for month in sorted(buckets):
        bucket = buckets[month]
        itc = bucket["cgst"] + bucket["sgst"] + bucket["igst"] + bucket["cess"]
        sheet.append(
            [
                month,
                bucket["count"],
                float(bucket["subtotal"]),
                float(bucket["cgst"]),
                float(bucket["sgst"]),
                float(bucket["igst"]),
                float(bucket["cess"]),
                float(bucket["total"]),
                float(itc),
                bucket["excluded"],
            ]
        )
        for column in range(3, 10):
            sheet.cell(row=sheet.max_row, column=column).number_format = MONEY_FORMAT

    _style_header(sheet, 10, Font, PatternFill, Alignment)


def export_to_bytes(results: list[InvoiceResult]) -> bytes:
    """Workbook as bytes, for an HTTP response."""
    buffer = BytesIO()
    build_workbook(results).save(buffer)
    return buffer.getvalue()


def export_to_file(results: list[InvoiceResult], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    build_workbook(results).save(path)
    return path


def month_of(value: date | None) -> str:
    return value.strftime("%Y-%m") if value else "unknown"
