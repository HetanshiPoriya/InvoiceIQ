"""A minimal PDF writer, so the tests have a real digital PDF to read.

The synthetic generator renders through WeasyPrint, which needs system
libraries (GTK/Pango) that a CI runner or a Windows laptop often does not have.
The ingestion and end-to-end tests still need a PDF *with a text layer*, so
this writes one directly: a single page of Helvetica text positioned by
coordinates, using only the standard library.

It is deliberately tiny - enough structure for pdfplumber to extract words and
boxes from, and nothing else.
"""

from __future__ import annotations

from pathlib import Path

PAGE_WIDTH, PAGE_HEIGHT = 595, 842  # A4 in PostScript points


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def build_pdf(lines: list[tuple[float, float, str, float]], path: Path | str) -> Path:
    """Write a one-page PDF.

    ``lines`` is ``(x, y_from_top, text, font_size)``; y is measured from the
    top of the page, because that is how everyone thinks about a document,
    and converted to PDF's bottom-left origin here.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    content_parts = ["BT", "/F1 10 Tf"]
    for x, y_top, text, size in lines:
        y = PAGE_HEIGHT - y_top
        content_parts.append(f"/F1 {size:g} Tf")
        content_parts.append(f"1 0 0 1 {x:g} {y:g} Tm")
        content_parts.append(f"({_escape(text)}) Tj")
    content_parts.append("ET")
    content = "\n".join(content_parts).encode("latin-1", errors="replace")

    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
            f"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ).encode("latin-1"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode()
        out += body
        out += b"\nendobj\n"

    xref_offset = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode()

    path.write_bytes(bytes(out))
    return path


#: A complete, arithmetically correct GST invoice, laid out the way a real one
#: is: vendor block top-left, invoice number and date top-right, item table in
#: the middle, totals flush right at the bottom.
SAMPLE_INVOICE_LINES: list[tuple[float, float, str, float]] = [
    (40, 50, "SHREE GANESH TRADERS", 16),
    (40, 68, "123 MG Road, Pune, Maharashtra - 411001", 9),
    (40, 82, "GSTIN: 27AAPFU0939F1ZV", 9),
    (40, 96, "Ph: +91 9822011234", 9),
    (380, 50, "Invoice No: SGT/2026/0142", 9),
    (380, 64, "Date: 14-12-2026", 9),
    (380, 78, "Due Date: 13-01-2027", 9),
    (230, 120, "TAX INVOICE", 13),
    (40, 150, "Bill To: Acme Industries Private Limited", 9),
    (40, 164, "45 Link Road, Thane, Maharashtra - 400601", 9),
    (40, 178, "GSTIN: 27AACCA1234F1Z8", 9),
    (380, 150, "Place of Supply: Maharashtra (27)", 9),
    (380, 164, "Reverse Charge: No", 9),
    (40, 215, "Description", 9),
    (250, 215, "HSN", 9),
    (310, 215, "Qty", 9),
    (370, 215, "Rate", 9),
    (440, 215, "GST %", 9),
    (510, 215, "Amount", 9),
    (40, 240, "A4 Paper Ream 75 GSM", 9),
    (250, 240, "4802", 9),
    (310, 240, "10", 9),
    (370, 240, "250.00", 9),
    (440, 240, "18%", 9),
    (505, 240, "2500.00", 9),
    (40, 258, "Stapler Heavy Duty", 9),
    (250, 258, "8305", 9),
    (310, 258, "2", 9),
    (370, 258, "150.00", 9),
    (440, 258, "18%", 9),
    (510, 258, "300.00", 9),
    (400, 300, "Sub Total", 9),
    (505, 300, "2800.00", 9),
    (400, 316, "CGST 9%", 9),
    (513, 316, "252.00", 9),
    (400, 332, "SGST 9%", 9),
    (513, 332, "252.00", 9),
    (400, 352, "Grand Total", 10),
    (505, 352, "3304.00", 10),
    (40, 390, "Amount in words: Rupees Three Thousand Three Hundred Four Only", 9),
    (40, 420, "Goods once sold will not be taken back. Subject to Pune jurisdiction.", 8),
]

#: The same invoice with a broken total, to exercise validation and correction.
BROKEN_TOTAL_LINES = [
    (x, y, "8304.00" if text == "3304.00" else text, size)
    for x, y, text, size in SAMPLE_INVOICE_LINES
]


def write_sample_invoice(path: Path | str) -> Path:
    return build_pdf(SAMPLE_INVOICE_LINES, path)


def write_broken_invoice(path: Path | str) -> Path:
    return build_pdf(BROKEN_TOTAL_LINES, path)


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1] if len(sys.argv) > 1 else "sample_invoice.pdf")
    print(write_sample_invoice(target))


def write_invoice_without_vendor_gstin(path: Path | str) -> Path:
    """The same vendor, a later invoice, with the GSTIN line unreadable.

    This is the case vendor memory exists for: a smudged or cropped GSTIN
    blocks the input tax credit, even though the system has seen that vendor's
    registration on an invoice it already accepted.
    """
    lines = []
    for x, y, text, size in SAMPLE_INVOICE_LINES:
        if text.startswith("GSTIN: 27AAPFU"):
            continue  # the vendor's own GSTIN line did not survive the scan
        if text == "Invoice No: SGT/2026/0142":
            text = "Invoice No: SGT/2026/0143"  # a later invoice, not a duplicate
        lines.append((x, y, text, size))
    return build_pdf(lines, path)
