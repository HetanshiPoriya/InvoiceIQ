"""Ingestion: file sniffing, the text-layer shortcut, limits."""

from __future__ import annotations

import pytest

from invoiceiq.document import UnreadableDocument
from invoiceiq.ingest import check_file, file_digest, load_document, sniff_mime


def test_mime_is_sniffed_from_magic_bytes_not_the_name():
    """An uploaded filename is attacker-controlled; the first bytes are not."""
    assert sniff_mime(b"%PDF-1.4\n...") == "application/pdf"
    assert sniff_mime(b"\xff\xd8\xff\xe0rest") == "image/jpeg"
    assert sniff_mime(b"\x89PNG\r\n\x1a\nrest") == "image/png"
    assert sniff_mime(b"RIFF1234WEBPVP8 ") == "image/webp"
    assert sniff_mime(b"just some text") is None


def test_check_file_rejects_non_documents():
    with pytest.raises(UnreadableDocument, match="not a PDF"):
        check_file("notes.txt", b"hello world")


def test_check_file_rejects_empty_files():
    with pytest.raises(UnreadableDocument, match="empty"):
        check_file("empty.pdf", b"")


def test_check_file_rejects_oversized_files(isolated_env, monkeypatch):
    monkeypatch.setenv("INVOICEIQ_MAX_FILE_MB", "1")
    from invoiceiq import config

    config.get_settings.cache_clear()
    with pytest.raises(UnreadableDocument, match="exceeds"):
        check_file("big.pdf", b"%PDF-" + b"\x00" * (2 * 1024 * 1024))


def test_digest_is_content_based():
    """Dedupe must key on content: the same scan arrives under many names."""
    assert file_digest(b"abc") == file_digest(b"abc")
    assert file_digest(b"abc") != file_digest(b"abd")
    assert len(file_digest(b"abc")) == 64


def test_digital_pdf_uses_its_text_layer(sample_pdf):
    """No OCR needed when the PDF already carries its words and coordinates."""
    document = load_document(sample_pdf)

    assert len(document.pages) == 1
    page = document.pages[0]
    assert page.has_text_layer
    assert page.words is not None
    assert not document.needs_ocr
    assert len(page.words) > 50
    assert "SHREE" in page.text


def test_text_layer_words_carry_pixel_boxes(sample_pdf):
    page = load_document(sample_pdf).pages[0]
    vendor = next(w for w in page.words if w.text == "SHREE")

    assert len(vendor.bbox) == 4
    assert 0 < vendor.bbox[0] < page.width
    assert vendor.bbox[2] > vendor.bbox[0]
    # Boxes are in rendered-image pixels, not PDF points.
    assert page.width > 595


def test_normalized_boxes_are_on_the_0_1000_grid(sample_pdf):
    page = load_document(sample_pdf).pages[0]
    for word in page.words[:20]:
        box = word.normalized_bbox(page.width, page.height)
        assert all(0 <= value <= 1000 for value in box)


def test_missing_file_raises():
    with pytest.raises(UnreadableDocument, match="does not exist"):
        load_document("no/such/file.pdf")


def test_corrupt_pdf_raises_unreadable(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4\nthis is not really a pdf")

    with pytest.raises(UnreadableDocument):
        load_document(broken)


def test_image_is_loaded_as_a_single_page_needing_ocr(tmp_path):
    from PIL import Image

    path = tmp_path / "photo.png"
    Image.new("RGB", (600, 800), "white").save(path)

    document = load_document(path)
    assert len(document.pages) == 1
    assert document.pages[0].words is None
    assert document.needs_ocr
    assert document.pages[0].source == "photo"


# --- EXIF stripping -------------------------------------------------------
#
# The README promises uploads are "EXIF-stripped - phone photos carry GPS
# coordinates". That was true only of the in-memory page image OCR reads; the
# *stored* source file was the upload byte for byte, GPS and all, and deleting
# the document was the only thing that ever removed it. These pin the promise.


def _jpeg_with_gps() -> bytes:
    import io

    from PIL import Image
    from PIL.TiffImagePlugin import IFDRational

    img = Image.new("RGB", (120, 80), "white")
    exif = img.getexif()
    exif[0x010F] = "TestPhone"
    exif[0x0110] = "Model X"
    gps = exif.get_ifd(0x8825)
    gps[1] = "N"
    gps[2] = (IFDRational(19), IFDRational(4), IFDRational(0))
    gps[3] = "E"
    gps[4] = (IFDRational(72), IFDRational(52), IFDRational(0))
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


def test_gps_and_device_identity_are_removed_from_a_photo():
    import io

    from PIL import Image

    from invoiceiq.ingest import strip_metadata

    raw = _jpeg_with_gps()
    before = Image.open(io.BytesIO(raw)).getexif()
    assert before.get(0x010F) == "TestPhone"
    assert dict(before.get_ifd(0x8825)), "fixture must actually carry GPS"

    cleaned = strip_metadata(raw, "image/jpeg")
    after = Image.open(io.BytesIO(cleaned)).getexif()

    assert after.get(0x010F) is None
    assert not dict(after.get_ifd(0x8825))
    assert b"TestPhone" not in cleaned
    assert Image.open(io.BytesIO(cleaned)).size == (120, 80)


def test_orientation_is_applied_to_the_pixels_before_the_tag_is_dropped():
    """Otherwise stripping metadata would silently rotate every portrait photo.

    A landscape image tagged "rotate 90 CW" must come back portrait, with the
    rotation baked into the pixels rather than left to a tag that is gone.
    """
    import io

    from PIL import Image

    from invoiceiq.ingest import strip_metadata

    img = Image.new("RGB", (120, 60), "white")
    for x in range(30):  # a black stripe down the left edge
        for y in range(60):
            img.putpixel((x, y), (0, 0, 0))
    exif = img.getexif()
    exif[0x0112] = 6  # Orientation: rotate 90 CW
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", exif=exif)

    result = Image.open(io.BytesIO(strip_metadata(buffer.getvalue(), "image/jpeg")))

    assert result.size == (60, 120), "rotation was not applied to the pixels"
    assert result.getexif().get(0x0112) is None
    # The stripe has moved from the left edge to the top edge.
    top_edge = sum(result.getpixel((x, 2))[0] for x in range(60)) / 60
    assert top_edge < 64, "the dark stripe should now run along the top"


def test_a_pdf_is_stored_byte_for_byte():
    """Rewriting a PDF would risk the text layer the extractor depends on."""
    from invoiceiq.ingest import strip_metadata

    data = b"%PDF-1.4\n% not a real pdf, but it must come back untouched\n"
    assert strip_metadata(data, "application/pdf") == data


def test_a_png_stays_a_png():
    import io

    from PIL import Image

    from invoiceiq.ingest import strip_metadata

    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), "red").save(buffer, "PNG")
    cleaned = strip_metadata(buffer.getvalue(), "image/png")
    assert Image.open(io.BytesIO(cleaned)).format == "PNG"


def test_an_unreadable_upload_is_returned_rather_than_lost():
    """A file PIL cannot re-encode is one the pipeline rejects anyway; storing
    it unchanged keeps the failure diagnosable."""
    from invoiceiq.ingest import strip_metadata

    junk = b"not an image at all"
    assert strip_metadata(junk, "image/jpeg") == junk


def test_pages_past_the_cap_are_reported_not_silently_dropped(tmp_path, monkeypatch):
    """ingest.max_pages truncated without telling anyone.

    A long document lost its later pages, the line items on them never
    appeared, the totals then failed to reconcile, and the reviewer was told
    the arithmetic was wrong about a document that had only been partly read.
    """
    import pypdfium2 as pdfium
    from pdf_builder import build_pdf

    from invoiceiq.config import get_settings
    from invoiceiq.ingest import load_document

    monkeypatch.setenv("INVOICEIQ_MAX_PAGES", "3")
    get_settings.cache_clear()
    try:
        parts = [
            build_pdf([(40, 50, f"Page {i + 1}", 11)], tmp_path / f"p{i}.pdf") for i in range(5)
        ]
        merged = pdfium.PdfDocument.new()
        for part in parts:
            merged.import_pages(pdfium.PdfDocument(str(part)))
        long_pdf = tmp_path / "long.pdf"
        merged.save(str(long_pdf))

        document = load_document(str(long_pdf))

        assert len(document.pages) == 3
        assert document.pages_dropped == 2
    finally:
        get_settings.cache_clear()


def test_a_document_within_the_cap_reports_nothing_dropped(sample_pdf):
    from invoiceiq.ingest import load_document

    assert load_document(str(sample_pdf)).pages_dropped == 0
