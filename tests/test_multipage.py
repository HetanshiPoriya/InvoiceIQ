"""Multi-page invoices.

Every synthetic invoice is one page - ``simple_pdf.write_pdf`` writes one page
and the Jinja2 templates fit on one - so nothing in the corpus exercised a
document with a second page, and three separate assumptions about page
coordinates were wrong at once.
"""

from __future__ import annotations

import pytest

VENDOR = "27AAPFU0939F1ZV"
BUYER = "29AABCU9603R1ZJ"

_TABLE_HEADER = [
    (40, "#"),
    (70, "Description"),
    (250, "HSN/SAC"),
    (330, "Qty"),
    (390, "Rate"),
    (450, "GST %"),
    (520, "Amount"),
]


def _header_row(y: float) -> list[tuple[float, float, str, float]]:
    return [(x, y, text, 9) for x, text in _TABLE_HEADER]


def _row(y: float, serial: str, description: str, hsn: str, qty: str, rate: str, amount: str):
    return [
        (40, y, serial, 9),
        (70, y, description, 9),
        (250, y, hsn, 9),
        (330, y, qty, 9),
        (390, y, rate, 9),
        (450, y, "18%", 9),
        (520, y, amount, 9),
    ]


@pytest.fixture
def two_page_invoice(tmp_path):
    """A realistic two-page invoice: header and two rows on page one, a third
    row and the totals on page two, with a continuation note between them."""
    import pypdfium2 as pdfium
    from pdf_builder import build_pdf

    page_one = (
        [
            (40, 50, "APEX PAPER AND SONS", 13),
            (40, 68, "12 Industrial Estate, Pune 411001", 8),
            (40, 84, f"GSTIN: {VENDOR}", 9),
            (40, 104, "Bill To:", 9),
            (40, 120, "Zenith Retail Private Limited", 9),
            (40, 136, f"GSTIN: {BUYER}", 9),
            (40, 160, "Invoice No: AP/2026-27/0042", 9),
            (40, 176, "Date: 18-Jan-2026", 9),
        ]
        + _header_row(210)
        + _row(235, "1", "A4 Paper Ream 75 GSM", "4802", "10.000", "250.00", "2500.00")
        + _row(255, "2", "Stapler Heavy Duty", "8305", "2.000", "150.00", "300.00")
        + [(40, 700, "Continued on page 2 of 2", 8)]
    )
    page_two = (
        [(40, 50, "APEX PAPER AND SONS - Invoice AP/2026-27/0042 - Page 2 of 2", 9)]
        + _header_row(80)
        + _row(105, "3", "Office Chair Mesh Back", "9401", "1.000", "5000.00", "5000.00")
        + [
            (360, 200, "Subtotal", 9),
            (520, 200, "7800.00", 9),
            (360, 220, "CGST 9%", 9),
            (520, 220, "702.00", 9),
            (360, 240, "SGST 9%", 9),
            (520, 240, "702.00", 9),
            (360, 265, "Grand Total", 11),
            (520, 265, "9204.00", 11),
        ]
    )

    parts = [
        build_pdf(page_one, tmp_path / "p1.pdf"),
        build_pdf(page_two, tmp_path / "p2.pdf"),
    ]
    merged = pdfium.PdfDocument.new()
    for part in parts:
        merged.import_pages(pdfium.PdfDocument(str(part)))
    out = tmp_path / "two_page.pdf"
    merged.save(str(out))
    return out


def test_pages_are_not_laid_on_top_of_one_another(two_page_invoice):
    """Page coordinates restart at the top of every page.

    Grouping words into lines by vertical centre alone put page two's rows on
    page one's: the supplier's name came back as "APEX 3 Office Chair PAPER
    Mesh Back AND SONS 5000.00", interleaved word by word.
    """
    from invoiceiq.ingest import load_document
    from invoiceiq.ocr.reading_order import group_into_lines

    document = load_document(str(two_page_invoice))
    words = [w for page in document.pages for w in (page.words or [])]
    lines = group_into_lines(words)

    assert len(document.pages) == 2
    for line in lines:
        assert len({w.page for w in line}) == 1, "a line spans two pages"
    # And the lines come back in page order.
    assert [line[0].page for line in lines] == sorted(line[0].page for line in lines)


def test_every_header_field_survives_a_second_page(two_page_invoice):
    from invoiceiq.pipeline import process_document

    invoice = process_document(str(two_page_invoice), document_id="mp").normalized

    assert invoice.vendor_name == "APEX PAPER AND SONS"
    assert invoice.vendor_gstin == VENDOR
    assert invoice.buyer_name == "Zenith Retail Private Limited"
    assert invoice.buyer_gstin == BUYER
    assert invoice.invoice_number == "AP/2026-27/0042"
    assert str(invoice.invoice_date) == "2026-01-18"


def test_totals_printed_on_the_last_page_are_read(two_page_invoice):
    from decimal import Decimal

    from invoiceiq.pipeline import process_document

    invoice = process_document(str(two_page_invoice), document_id="mp").normalized

    assert invoice.subtotal == Decimal("7800.00")
    assert invoice.cgst == Decimal("702.00")
    assert invoice.sgst == Decimal("702.00")
    assert invoice.total == Decimal("9204.00")


def test_a_table_continuing_onto_page_two_is_read_whole(two_page_invoice):
    """The table's bounding box is a y-range, and one box computed across the
    whole document also selected whatever sat in that band on page two."""
    from decimal import Decimal

    from invoiceiq.pipeline import process_document

    items = process_document(str(two_page_invoice), document_id="mp").normalized.line_items

    assert [i.description for i in items] == [
        "A4 Paper Ream 75 GSM",
        "Stapler Heavy Duty",
        "Office Chair Mesh Back",
    ]
    assert items[2].amount == Decimal("5000.00"), "the row on page two"
    assert items[0].quantity == Decimal("10.000"), "three decimals, as GST allows"
    assert items[0].hsn_sac == "4802"


def test_a_continuation_note_is_not_a_line_item(two_page_invoice):
    """ "Continued on page 2 of 2" sits inside the table's box, and "2 of 2" is
    two amount-shaped tokens, so it was read as a row worth 2.00."""
    from invoiceiq.pipeline import process_document

    items = process_document(str(two_page_invoice), document_id="mp").normalized.line_items

    assert not any("continued" in (i.description or "").lower() for i in items)


def test_the_arithmetic_reconciles_across_pages(two_page_invoice):
    """The end of it: items on two pages summing to a total on the second."""
    from invoiceiq.pipeline import process_document

    result = process_document(str(two_page_invoice), document_id="mp")
    rules = {issue.rule for issue in result.issues}

    assert "SUBTOTAL_MISMATCH" not in rules
    assert "TOTAL_MISMATCH" not in rules
    assert "LINE_ITEM_MATH" not in rules


def test_a_serial_column_is_not_read_as_the_description(two_page_invoice):
    """Taking "everything left of the second column" returned the row number.

    This project's own HTML templates print a "#" column first, so the shape is
    not hypothetical.
    """
    from invoiceiq.pipeline import process_document

    items = process_document(str(two_page_invoice), document_id="mp").normalized.line_items

    assert all(not (i.description or "").strip()[:1].isdigit() for i in items)
