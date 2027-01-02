"""Ingestion: a file on disk becomes page images, and words where they're free.

The important decision here is *not to OCR when we don't have to*. A PDF
produced by software (Tally, Zoho, an e-invoice portal) already carries its text
with exact coordinates; reading that layer is both faster and perfectly
accurate. Only scans and photos go through OCR.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from invoiceiq.config import get_settings
from invoiceiq.document import Document, Page, UnreadableDocument, Word

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"
IMAGE_MAGIC: dict[bytes, str] = {
    b"\xff\xd8\xff": "image/jpeg",
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"II*\x00": "image/tiff",
    b"MM\x00*": "image/tiff",
    b"BM": "image/bmp",
}
WEBP_RIFF = (b"RIFF", b"WEBP")


def sniff_mime(data: bytes) -> str | None:
    """Identify a file by magic bytes, never by its extension.

    An uploaded filename is attacker-controlled; the first bytes are not.
    """
    if data.startswith(PDF_MAGIC):
        return "application/pdf"
    for magic, mime in IMAGE_MAGIC.items():
        if data.startswith(magic):
            return mime
    if data[:4] == WEBP_RIFF[0] and data[8:12] == WEBP_RIFF[1]:
        return "image/webp"
    return None


def check_file(filename: str, data: bytes) -> str:
    """Validate an upload. Returns the sniffed MIME type or raises."""
    settings = get_settings()
    if not data:
        raise UnreadableDocument(f"{filename}: file is empty")
    if len(data) > settings.max_file_bytes:
        raise UnreadableDocument(
            f"{filename}: {len(data) / 1e6:.1f} MB exceeds the "
            f"{settings.ingest.max_file_mb} MB limit"
        )
    mime = sniff_mime(data)
    if mime is None:
        raise UnreadableDocument(f"{filename}: not a PDF or a supported image")
    return mime


def file_digest(data: bytes) -> str:
    """SHA-256 of the raw bytes, used for duplicate detection."""
    return hashlib.sha256(data).hexdigest()


def strip_metadata(data: bytes, mime_type: str) -> bytes:
    """Remove EXIF from an uploaded photo before it is written to disk.

    ``_load_image`` already builds the page image from raw pixels, so OCR never
    saw EXIF - but the *stored* source file was the upload byte for byte, GPS
    coordinates and device identity included. An invoice photographed at home
    carries a home address in a field nobody looks at, and deleting the
    document is the only thing that ever removed it.

    Re-encoding a JPEG is lossy, which is the cost of this: the stored copy is
    a high-quality re-encode rather than the original file. The reviewer is
    looking for legible text, not pixel fidelity, and the digest used for
    duplicate detection is taken from the original bytes before this runs.

    PDFs pass through untouched: they carry no EXIF, and rewriting one risks
    the text layer the whole extractor depends on.
    """
    if mime_type == "application/pdf":
        return data

    try:
        import io

        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(data)) as opened:
            # Honour the orientation tag before discarding it, or stripping
            # metadata would silently rotate every portrait photo.
            image = ImageOps.exif_transpose(opened)
            fmt = "PNG" if (opened.format or "").upper() == "PNG" else "JPEG"
            clean = Image.new(image.mode, image.size)
            clean.putdata(list(image.getdata()))

        buffer = io.BytesIO()
        if fmt == "JPEG":
            clean.convert("RGB").save(buffer, format="JPEG", quality=95, subsampling=0)
        else:
            clean.save(buffer, format="PNG")
        return buffer.getvalue()
    except Exception:
        # A file PIL cannot re-encode is one the pipeline will reject anyway.
        # Storing it unchanged keeps the failure diagnosable; it is not worth
        # losing the upload over.
        logger.warning("Could not strip metadata from an upload; storing as received")
        return data


def load_document(path: str | Path, document_id: str = "local") -> Document:
    """Load a PDF or image into pages.

    Digital PDFs come back with ``page.words`` already populated from the text
    layer; scans and photos come back with ``words is None``.
    """
    path = Path(path)
    if not path.exists():
        raise UnreadableDocument(f"{path} does not exist")
    data = path.read_bytes()
    mime = check_file(path.name, data)

    doc = Document(
        document_id=document_id,
        filename=path.name,
        sha256=file_digest(data),
        mime_type=mime,
    )
    if mime == "application/pdf":
        doc.pages, doc.pages_dropped = _load_pdf(path)
    else:
        doc.pages = _load_image(path)
    if not doc.pages:
        raise UnreadableDocument(f"{path.name}: no pages could be rendered")
    return doc


def _load_pdf(path: Path) -> tuple[list[Page], int]:
    """Returns the pages read and the number skipped past max_pages."""
    try:
        import pdfplumber
        import pypdfium2 as pdfium
    except ImportError as exc:  # pragma: no cover - optional extra
        raise UnreadableDocument(
            "PDF support needs the 'pdf' extra: pip install 'invoiceiq[pdf]'"
        ) from exc

    settings = get_settings()
    scale = settings.ingest.render_dpi / 72
    pages: list[Page] = []

    try:
        pdf_render = pdfium.PdfDocument(str(path))
        with pdfplumber.open(str(path)) as pdf:
            total_pages = len(pdf.pages)
            n = min(total_pages, settings.ingest.max_pages)
            if total_pages > n:
                logger.warning(
                    "%s: %d pages, reading the first %d (ingest.max_pages)",
                    path.name,
                    total_pages,
                    n,
                )
            for i in range(n):
                plumber_page = pdf.pages[i]
                image = pdf_render[i].render(scale=scale).to_pil().convert("RGB")
                raw_words = plumber_page.extract_words(keep_blank_chars=False, use_text_flow=True)
                has_text = len(raw_words) > settings.ingest.digital_text_min_words
                page_scale = image.width / max(float(plumber_page.width), 1.0)
                words = (
                    [
                        Word(
                            text=w["text"],
                            bbox=[
                                int(w["x0"] * page_scale),
                                int(w["top"] * page_scale),
                                int(w["x1"] * page_scale),
                                int(w["bottom"] * page_scale),
                            ],
                            conf=1.0,
                            page=i,
                        )
                        for w in raw_words
                    ]
                    if has_text
                    else None
                )
                pages.append(
                    Page(
                        index=i,
                        image=image,
                        width=image.width,
                        height=image.height,
                        words=words,
                        source="text_layer" if has_text else "render",
                    )
                )
    except UnreadableDocument:
        raise
    except Exception as exc:  # corrupt or encrypted PDF
        raise UnreadableDocument(f"{path.name}: could not read PDF ({exc})") from exc
    return pages, max(total_pages - n, 0)


def _load_image(path: Path) -> list[Page]:
    from PIL import Image, ImageOps

    try:
        opened = Image.open(path)
        # Phone cameras record orientation in EXIF rather than rotating pixels;
        # without this a portrait photo arrives sideways and OCR reads nothing.
        img = ImageOps.exif_transpose(opened).convert("RGB")
    except Exception as exc:
        raise UnreadableDocument(f"{path.name}: could not read image ({exc})") from exc

    # Drop every other EXIF tag with it: photos carry GPS coordinates.
    clean = Image.new("RGB", img.size)
    clean.putdata(list(img.getdata()))
    return [
        Page(
            index=0,
            image=clean,
            width=clean.width,
            height=clean.height,
            words=None,
            source="photo",
        )
    ]
