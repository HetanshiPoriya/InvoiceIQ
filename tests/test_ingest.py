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
