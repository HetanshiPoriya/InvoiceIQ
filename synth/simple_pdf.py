"""A dependency-free PDF renderer for synthetic invoices.

WeasyPrint produces far prettier documents, but it needs GTK, which is absent
on most Windows machines and on slim containers - and when the wheel is
installed without those libraries it fails at *import* time, not install time.
That made the whole synthetic corpus, and therefore the evaluation that
depends on it, unreproducible for anyone who could not get GTK working.

This module removes that dependency for the text-layer path. It writes a real
PDF with the standard library alone: positioned Helvetica text, one content
stream per page, a correct xref table. pdfplumber extracts words and
coordinates from it exactly as it does from a vendor's own software-generated
invoice, which is the case the digital-PDF shortcut in ``ingest.py`` handles.

What it does **not** do is produce pixels worth running OCR over - there is no
scanner noise, no skew and no compression here. That is the point of keeping
the two renderers separate rather than replacing WeasyPrint: this one measures
extraction, and says so.

Four layouts, matching the four HTML templates, so a vendor-grouped split
still sees genuinely different geometry rather than one template four times.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: (x, y, text, font size, bold). y counts down from the top of the page.
Line = tuple[float, float, str, float, bool]

PAGE_WIDTH, PAGE_HEIGHT = 595.0, 842.0  # A4 in points
MARGIN = 40.0


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _text_width(text: str, size: float) -> float:
    """Rough Helvetica advance width, good enough for right-alignment."""
    return sum(0.78 if ch.isupper() else 0.28 if ch in ".,:;'|! " else 0.52 for ch in text) * size


def _content_stream(lines: list[Line]) -> bytes:
    parts = ["BT"]
    for x, y, text, size, bold in lines:
        if text is None or str(text) == "":
            continue
        font = "F2" if bold else "F1"
        # PDF's origin is bottom-left; lay out from the top for sanity.
        parts.append(f"/{font} {size:g} Tf 1 0 0 1 {x:g} {PAGE_HEIGHT - y:g} Tm")
        parts.append(f"({_escape(str(text))}) Tj")
    parts.append("ET")
    return "\n".join(parts).encode("latin-1", "replace")


def write_pdf(lines: list[Line] | list[list[Line]], path: Path | str) -> Path:
    """Write positioned text to a PDF, one page or several.

    Pass a list of lines for one page, or a list of those for several. Page
    coordinates restart at the top of each page, which is the whole reason
    multi-page output matters here: code that groups words by vertical position
    has to know which page each one came from, and a corpus of single-page
    documents can never show that it does.

    Two fonts are embedded by reference (Helvetica and Helvetica-Bold), which
    are base-14 fonts every reader already has, so nothing needs shipping.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pages: list[list[Line]] = (
        list(lines)  # type: ignore[arg-type]
        if lines and isinstance(lines[0], list)
        else [list(lines)]  # type: ignore[arg-type]
    )

    # Object numbering: 1 catalog, 2 page tree, then a Page and a Contents for
    # each page, then the two fonts last.
    first_page_object = 3
    font_regular = first_page_object + 2 * len(pages)
    font_bold = font_regular + 1
    kids = " ".join(f"{first_page_object + 2 * i} 0 R" for i in range(len(pages)))

    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("latin-1"),
    ]
    for index, page_lines in enumerate(pages):
        stream = _content_stream(page_lines)
        contents = first_page_object + 2 * index + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH:g} {PAGE_HEIGHT:g}] "
                f"/Resources << /Font << /F1 {font_regular} 0 R /F2 {font_bold} 0 R >> >> "
                f"/Contents {contents} 0 R >>"
            ).encode("latin-1")
        )
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n"
    ).encode()

    path.write_bytes(bytes(out))
    return path


def _money_row(
    label: str,
    value: Any,
    x_label: float,
    x_value: float,
    y: float,
    size: float = 9,
    bold: bool = False,
) -> list[Line]:
    """A right-aligned amount with its label, the way invoices print them."""
    if value in (None, ""):
        return []
    text = str(value)
    return [
        (x_label, y, label, size, bold),
        (x_value - _text_width(text, size), y, text, size, bold),
    ]


def invoice_lines(
    record: dict[str, Any],
    layout: str = "classic",
    *,
    page: int = 1,
    page_count: int = 1,
    totals: bool = True,
) -> list[Line]:
    """Lay out one page of an invoice record. ``layout`` picks one of five
    geometries.

    The layouts differ in where the supplier block, the metadata block and the
    item columns sit, because a split grouped by vendor is only meaningful if
    the templates really do look different to the extractor.

    Pages after the first carry a compact continuation header and repeat the
    item table's column headings, which is what a real continuation page does -
    and what per-page table detection needs in order to find the rows at all.
    """
    get = record.get
    lines: list[Line] = []
    right = PAGE_WIDTH - MARGIN

    if page > 1:
        # --- Continuation page header ---------------------------------------
        lines += [
            (MARGIN, 48, get("vendor_name", ""), 10, True),
            (MARGIN, 64, f"Invoice No: {get('invoice_number', '')}", 8.5, False),
            # The date belongs here too: a continuation page that does not
            # carry it leaves the extractor - and a token classifier trained
            # page by page - with no date on that page at all.
            (MARGIN + 190, 64, f"Date: {get('invoice_date_display', '')}", 8.5, False),
            (
                right - _text_width(f"Page {page} of {page_count}", 8.5),
                64,
                f"Page {page} of {page_count}",
                8.5,
                False,
            ),
            (MARGIN, 80, f"GSTIN: {get('vendor_gstin', '')}", 8.5, False),
        ]
        body_top = 104.0
        return lines + _invoice_body(
            record, layout, body_top, right, page=page, page_count=page_count, totals=totals
        )

    # --- Header: who is selling, and the document's own identifiers ---------
    if layout == "modern":
        # Title first, supplier beneath it, metadata on the right.
        lines += [(MARGIN, 52, get("doc_title", "TAX INVOICE"), 17, True)]
        y = 86
        lines += [(MARGIN, y, get("vendor_name", ""), 13, True)]
        lines += [(MARGIN, y + 16, get("vendor_address", ""), 8.5, False)]
        lines += [(MARGIN, y + 30, f"GSTIN: {get('vendor_gstin', '')}", 9, True)]
        if get("vendor_phone"):
            lines += [(MARGIN, y + 44, f"Ph: {get('vendor_phone')}", 8.5, False)]
        meta_x = 360.0
        lines += [(meta_x, y, f"Invoice No: {get('invoice_number', '')}", 9, False)]
        lines += [(meta_x, y + 14, f"Date: {get('invoice_date_display', '')}", 9, False)]
        if get("due_date_display"):
            lines += [(meta_x, y + 28, f"Due Date: {get('due_date_display')}", 9, False)]
        body_top = 160.0
    elif layout == "compact":
        # Everything tight to the top-left; metadata directly under the name.
        lines += [(MARGIN, 46, get("vendor_name", ""), 12, True)]
        lines += [(MARGIN, 60, get("vendor_address", ""), 8, False)]
        lines += [(MARGIN, 72, f"GSTIN: {get('vendor_gstin', '')}", 8.5, True)]
        lines += [(MARGIN, 88, get("doc_title", "TAX INVOICE"), 11, True)]
        lines += [(MARGIN, 104, f"Invoice No: {get('invoice_number', '')}", 8.5, False)]
        lines += [(MARGIN, 116, f"Date: {get('invoice_date_display', '')}", 8.5, False)]
        body_top = 140.0
    elif layout == "tabular":
        # Centred title, supplier centred beneath, metadata in a row.
        title = str(get("doc_title", "TAX INVOICE"))
        lines += [((PAGE_WIDTH - _text_width(title, 15)) / 2, 50, title, 15, True)]
        name = str(get("vendor_name", ""))
        lines += [((PAGE_WIDTH - _text_width(name, 13)) / 2, 74, name, 13, True)]
        addr = str(get("vendor_address", ""))
        lines += [((PAGE_WIDTH - _text_width(addr, 8.5)) / 2, 90, addr, 8.5, False)]
        gst = f"GSTIN: {get('vendor_gstin', '')}"
        lines += [((PAGE_WIDTH - _text_width(gst, 9)) / 2, 104, gst, 9, True)]
        lines += [(MARGIN, 128, f"Invoice No: {get('invoice_number', '')}", 9, False)]
        lines += [(320, 128, f"Date: {get('invoice_date_display', '')}", 9, False)]
        body_top = 152.0
    elif layout == "twoup":
        # Supplier top-left, recipient top-right, sharing the same rows. The
        # single most common real geometry, and the one that breaks any
        # attribution that reasons about visual lines instead of columns: the
        # "Bill To" heading lands on the supplier's own name line, and the two
        # GSTINs land on one line together.
        buyer_x = 330.0
        lines += [(MARGIN, 50, get("vendor_name", ""), 12, True)]
        lines += [(buyer_x, 50, "Bill To:", 10, True)]
        lines += [(MARGIN, 66, get("vendor_address", ""), 8, False)]
        lines += [(buyer_x, 66, get("buyer_name", ""), 8.5, True)]
        lines += [(MARGIN, 80, f"GSTIN: {get('vendor_gstin', '')}", 8.5, True)]
        lines += [(buyer_x, 80, get("buyer_address", ""), 8, False)]
        if get("buyer_gstin"):
            lines += [(buyer_x, 94, f"GSTIN: {get('buyer_gstin')}", 8.5, False)]
        lines += [(MARGIN, 118, f"Invoice No: {get('invoice_number', '')}", 9, False)]
        lines += [(MARGIN, 132, f"Date: {get('invoice_date_display', '')}", 9, False)]
        title = str(get("doc_title", "TAX INVOICE"))
        lines += [((PAGE_WIDTH - _text_width(title, 12)) / 2, 150, title, 12, True)]
        body_top = 176.0
    else:  # classic
        lines += [(MARGIN, 50, get("vendor_name", ""), 16, True)]
        lines += [(MARGIN, 68, get("vendor_address", ""), 9, False)]
        lines += [(MARGIN, 82, f"GSTIN: {get('vendor_gstin', '')}", 9, True)]
        if get("vendor_phone"):
            lines += [(MARGIN, 96, f"Ph: {get('vendor_phone')}", 9, False)]
        lines += [(380, 50, f"Invoice No: {get('invoice_number', '')}", 9, False)]
        lines += [(380, 64, f"Date: {get('invoice_date_display', '')}", 9, False)]
        if get("due_date_display"):
            lines += [(380, 78, f"Due Date: {get('due_date_display')}", 9, False)]
        title = str(get("doc_title", "TAX INVOICE"))
        lines += [((PAGE_WIDTH - _text_width(title, 13)) / 2, 120, title, 13, True)]
        body_top = 150.0

    # --- Recipient block ----------------------------------------------------
    # "Bill To:" and the buyer's GSTIN are separated by the address, which is
    # exactly the geometry the vendor/buyer GSTIN attribution has to survive.
    # The two-up layout has already printed the recipient beside the supplier.
    if layout != "twoup":
        lines += [(MARGIN, body_top, f"Bill To: {get('buyer_name', '')}", 9, True)]
        lines += [(MARGIN, body_top + 14, get("buyer_address", ""), 9, False)]
        if get("buyer_gstin"):
            lines += [(MARGIN, body_top + 28, f"GSTIN: {get('buyer_gstin')}", 9, False)]
    if get("place_of_supply"):
        lines += [(380, body_top, f"Place of Supply: {get('place_of_supply')}", 9, False)]
    lines += [(380, body_top + 14, "Reverse Charge: No", 9, False)]

    return lines + _invoice_body(
        record, layout, body_top, right, page=page, page_count=page_count, totals=totals
    )


def _invoice_body(
    record: dict[str, Any],
    layout: str,
    body_top: float,
    right: float,
    *,
    page: int,
    page_count: int,
    totals: bool,
) -> list[Line]:
    """The item table, and the totals block when this is the last page."""
    get = record.get
    lines: list[Line] = []

    # --- Item table ---------------------------------------------------------
    # Column positions vary by layout; the amount column is right-aligned
    # because that is how every real invoice prints money.
    columns = {
        "classic": (MARGIN, 250.0, 310.0, 370.0, 440.0, 520.0),
        "modern": (MARGIN, 240.0, 300.0, 360.0, 430.0, 520.0),
        "compact": (MARGIN, 230.0, 290.0, 345.0, 410.0, 520.0),
        "tabular": (MARGIN, 260.0, 320.0, 380.0, 450.0, 520.0),
        "twoup": (MARGIN, 245.0, 305.0, 365.0, 435.0, 520.0),
    }[layout]
    desc_x, hsn_x, qty_x, rate_x, gst_x, amount_x = columns

    header_y = body_top + 65
    for x, label in (
        (desc_x, "Description"),
        (hsn_x, "HSN"),
        (qty_x, "Qty"),
        (rate_x, "Rate"),
        (gst_x, "GST %"),
    ):
        lines.append((x, header_y, label, 9, True))
    lines.append((amount_x - _text_width("Amount", 9), header_y, "Amount", 9, True))

    y = header_y + 25
    for item in record.get("line_items", []) or []:
        lines.append((desc_x, y, item.get("description", ""), 9, False))
        lines.append((hsn_x, y, item.get("hsn_sac", ""), 9, False))
        quantity = str(item.get("quantity", ""))
        unit = item.get("unit") or ""
        lines.append((qty_x, y, f"{quantity} {unit}".strip(), 9, False))
        lines.append((rate_x, y, item.get("unit_price", ""), 9, False))
        lines.append((gst_x, y, f"{item.get('tax_rate', '')}%", 9, False))
        amount = str(item.get("amount", ""))
        lines.append((amount_x - _text_width(amount, 9), y, amount, 9, False))
        y += 18

    if not totals:
        # A real continuation page says so, under the last row it carries.
        lines.append(
            (
                MARGIN,
                y + 18,
                f"Continued on page {page + 1} of {page_count}",
                8,
                False,
            )
        )
        return lines

    # --- Totals -------------------------------------------------------------
    y += 14
    label_x = 360.0
    lines += _money_row("Subtotal", get("subtotal"), label_x, amount_x, y)
    if get("discount"):
        y += 15
        lines += _money_row("Discount", get("discount"), label_x, amount_x, y)
    half = get("half_rate", "")
    for name, label in (
        ("cgst", f"CGST {half}%"),
        ("sgst", f"SGST {half}%"),
        ("igst", f"IGST {get('headline_rate', '')}%"),
        ("cess", "Cess"),
    ):
        if get(name):
            y += 15
            lines += _money_row(label, get(name), label_x, amount_x, y)
    if get("round_off"):
        y += 15
        lines += _money_row("Round Off", get("round_off"), label_x, amount_x, y)
    y += 19
    lines += _money_row("Grand Total", get("total"), label_x, amount_x, y, size=11, bold=True)

    if get("amount_in_words"):
        y += 26
        lines.append((MARGIN, y, f"Amount in words: {get('amount_in_words')}", 8.5, False))

    y += 30
    lines.append((MARGIN, y, "Declaration: Goods once sold will not be taken back.", 8, False))
    lines.append(
        (
            right - _text_width("Authorised Signatory", 8.5),
            y + 24,
            "Authorised Signatory",
            8.5,
            False,
        )
    )
    return lines


#: Item rows that fit below the table header before the page runs out.
ROWS_PER_PAGE = 18


def invoice_pages(
    record: dict[str, Any], layout: str = "classic", rows_per_page: int = ROWS_PER_PAGE
) -> list[list[Line]]:
    """Lay out an invoice as one page, or several when the items do not fit.

    An invoice long enough to need a second page is ordinary, and it is the one
    shape no single-page corpus can test: page coordinates restart at the top of
    every page, so anything that groups words by vertical position has to know
    which page each came from, and a document with one page can never show
    whether it does.
    """
    items = list(record.get("line_items") or [])
    if len(items) <= rows_per_page:
        return [invoice_lines(record, layout)]

    chunks = [items[i : i + rows_per_page] for i in range(0, len(items), rows_per_page)]
    pages: list[list[Line]] = []
    for index, chunk in enumerate(chunks):
        pages.append(
            invoice_lines(
                {**record, "line_items": chunk},
                layout,
                page=index + 1,
                page_count=len(chunks),
                totals=index == len(chunks) - 1,
            )
        )
    return pages


def write_invoice_pdf(record: dict[str, Any], path: Path | str, layout: str = "classic") -> Path:
    """Render one synthetic invoice record to a PDF with a real text layer."""
    return write_pdf(invoice_pages(record, layout), path)
