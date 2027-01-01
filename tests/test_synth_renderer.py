"""The dependency-free PDF renderer.

The reproducible evaluation rests on this: WeasyPrint needs GTK, which is
absent on most Windows machines and slim containers, and when the wheel is
installed without those libraries it fails at import time. Without a fallback
the synthetic corpus - and every number measured from it - is unreproducible
for anyone who cannot get GTK working.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synth"))

from simple_pdf import invoice_lines, write_invoice_pdf  # noqa: E402

RECORD = {
    "doc_title": "TAX INVOICE",
    "vendor_name": "Shree Ganesh Traders",
    "vendor_address": "123 MG Road, Pune, Maharashtra - 411001",
    "vendor_gstin": "27AAPFU0939F1ZV",
    "vendor_phone": "+91 9822011234",
    "buyer_name": "Acme Industries Private Limited",
    "buyer_address": "45 Link Road, Thane, Maharashtra - 400601",
    "buyer_gstin": "27AACCA1234F1Z8",
    "invoice_number": "SGT/2026/0142",
    "invoice_date_display": "14-12-2026",
    "due_date_display": "13-01-2027",
    "place_of_supply": "Maharashtra (27)",
    "line_items": [
        {
            "description": "A4 Paper Ream 75 GSM",
            "hsn_sac": "4802",
            "unit": "Rm",
            "quantity": "10",
            "unit_price": "250.00",
            "tax_rate": "18",
            "amount": "2500.00",
        },
        {
            "description": "Stapler Heavy Duty",
            "hsn_sac": "8305",
            "unit": "Pcs",
            "quantity": "2",
            "unit_price": "150.00",
            "tax_rate": "18",
            "amount": "300.00",
        },
    ],
    "subtotal": "2800.00",
    "cgst": "252.00",
    "sgst": "252.00",
    "round_off": "-0.40",
    "total": "3304.00",
    "headline_rate": "18",
    "half_rate": "9",
    "amount_in_words": "Rupees Three Thousand Three Hundred Four Only",
}

LAYOUTS = ("classic", "modern", "compact", "tabular")


@pytest.mark.parametrize("layout", LAYOUTS)
def test_rendered_pdf_has_an_extractable_text_layer(tmp_path, layout):
    pdfplumber = pytest.importorskip("pdfplumber")

    path = write_invoice_pdf(RECORD, tmp_path / f"{layout}.pdf", layout=layout)
    assert path.read_bytes().startswith(b"%PDF-")

    with pdfplumber.open(path) as pdf:
        assert len(pdf.pages) == 1
        text = pdf.pages[0].extract_text() or ""

    for expected in ("Shree Ganesh Traders", "27AAPFU0939F1ZV", "SGT/2026/0142", "3304.00"):
        assert expected in text, f"{expected!r} missing from the {layout} layout"


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_pipeline_reads_every_layout(tmp_path, layout):
    """The point of the renderer: these must work end to end, not merely open."""
    pytest.importorskip("pdfplumber")
    from invoiceiq.pipeline import process_document

    result = process_document(write_invoice_pdf(RECORD, tmp_path / f"{layout}.pdf", layout))
    normalized = result.normalized

    assert normalized.vendor_gstin == "27AAPFU0939F1ZV"
    assert normalized.buyer_gstin == "27AACCA1234F1Z8"
    assert normalized.invoice_number == "SGT/2026/0142"
    assert str(normalized.total) == "3304.00"
    assert str(normalized.subtotal) == "2800.00"
    assert str(normalized.round_off) == "-0.40"
    assert len(normalized.line_items) == 2


def test_layouts_really_do_differ(tmp_path):
    """A vendor-grouped split is only meaningful if the templates differ; four
    copies of one layout would make the split decorative."""
    geometries = {
        layout: tuple(
            sorted((round(x), round(y)) for x, y, _, _, _ in invoice_lines(RECORD, layout))
        )
        for layout in LAYOUTS
    }
    assert len(set(geometries.values())) == len(LAYOUTS)


def test_negative_round_off_is_rendered_as_written(tmp_path):
    """The renderer must not quietly drop the minus sign the extractor is
    being tested on."""
    pdfplumber = pytest.importorskip("pdfplumber")

    path = write_invoice_pdf(RECORD, tmp_path / "signed.pdf", "classic")
    with pdfplumber.open(path) as pdf:
        assert "-0.40" in (pdf.pages[0].extract_text() or "")


def test_generator_falls_back_when_weasyprint_is_unusable(tmp_path, monkeypatch):
    """Installing the wheel without GTK raises OSError on *import*, not
    ImportError - the case the generator originally let escape."""
    # The generator renders the HTML template before falling back, so this one
    # test needs Jinja2. CI's light job installs without the synth extra on
    # purpose - to prove the extras really are optional - so skip rather than
    # fail there.
    pytest.importorskip("jinja2")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synth"))
    import generate

    def explode(html, path):
        raise generate.RendererUnavailable("cannot load library 'libgobject-2.0-0'")

    monkeypatch.setattr(generate, "html_to_pdf", explode)
    records = generate.generate(count=3, out_dir=tmp_path, seed=1)

    assert len(records) == 3
    assert {r["renderer"] for r in records} == {"builtin"}
    for record in records:
        assert (tmp_path / record["pdf_path"]).exists()
