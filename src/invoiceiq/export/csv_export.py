"""CSV and JSON export, including a Tally-compatible layout.

Plain CSV is the lowest common denominator; the Tally variant uses the column
names that accounting package expects, so a user can import purchases without
re-mapping anything by hand.
"""

from __future__ import annotations

import csv
import io
import json
from decimal import Decimal
from typing import Any

from invoiceiq.export.excel import INVOICE_COLUMNS, ITEM_COLUMNS
from invoiceiq.schema import InvoiceResult

TALLY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Date", "invoice_date"),
    ("Supplier Name", "vendor_name"),
    ("Supplier GSTIN/UIN", "vendor_gstin"),
    ("Voucher No", "invoice_number"),
    ("Place of Supply", "place_of_supply"),
    ("Taxable Value", "subtotal"),
    ("Central Tax", "cgst"),
    ("State Tax", "sgst"),
    ("Integrated Tax", "igst"),
    ("Cess", "cess"),
    ("Invoice Value", "total"),
)


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, Decimal):
        return f"{value:.2f}"
    return str(value)


def invoices_csv(results: list[InvoiceResult]) -> str:
    """One row per invoice."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([h for h, _, _ in INVOICE_COLUMNS] + ["Status", "Confidence", "Engine"])
    for result in results:
        invoice = result.normalized
        writer.writerow(
            [_cell(getattr(invoice, attr, None)) for _, attr, _ in INVOICE_COLUMNS]
            + [str(result.status), f"{result.overall_confidence:.3f}", result.engine]
        )
    return buffer.getvalue()


def line_items_csv(results: list[InvoiceResult]) -> str:
    """One row per line item, keyed back to its invoice."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["Invoice No", "Vendor GSTIN", "Row", *[h for h, _, _ in ITEM_COLUMNS]])
    for result in results:
        invoice = result.normalized
        for item in invoice.line_items:
            writer.writerow(
                [
                    _cell(invoice.invoice_number),
                    _cell(invoice.vendor_gstin),
                    item.position + 1,
                    *[_cell(getattr(item, attr, None)) for _, attr, _ in ITEM_COLUMNS],
                ]
            )
    return buffer.getvalue()


def tally_csv(results: list[InvoiceResult]) -> str:
    """Purchase register in the column names Tally expects."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([h for h, _ in TALLY_COLUMNS])
    for result in results:
        invoice = result.normalized
        row = []
        for _, attr in TALLY_COLUMNS:
            value = getattr(invoice, attr, None)
            if attr == "invoice_date" and value is not None:
                row.append(value.strftime("%d-%m-%Y"))  # Tally reads DD-MM-YYYY
            else:
                row.append(_cell(value))
        writer.writerow(row)
    return buffer.getvalue()


def results_json(results: list[InvoiceResult], indent: int = 2) -> str:
    """Full results including confidences, boxes and issues."""
    return json.dumps(
        [json.loads(result.model_dump_json()) for result in results],
        indent=indent,
        ensure_ascii=False,
    )
