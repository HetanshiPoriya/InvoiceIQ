"""OCR backends, selected by name so experiment E2 is a one-line change."""

from __future__ import annotations

from invoiceiq.config import get_settings
from invoiceiq.ocr.base import NullOcrEngine, OcrEngine
from invoiceiq.ocr.reading_order import (
    group_into_lines,
    sort_reading_order,
    split_line_into_words,
)

__all__ = [
    "OcrEngine",
    "NullOcrEngine",
    "get_ocr_engine",
    "group_into_lines",
    "sort_reading_order",
    "split_line_into_words",
]

_CACHE: dict[str, OcrEngine] = {}


def get_ocr_engine(name: str | None = None) -> OcrEngine:
    """Return a cached OCR backend. Engines are heavy; build each one once."""
    name = (name or get_settings().ocr_engine).lower()
    if name in _CACHE:
        return _CACHE[name]

    if name == "paddle":
        from invoiceiq.ocr.paddle import PaddleOcrEngine

        engine: OcrEngine = PaddleOcrEngine()
    elif name == "tesseract":
        from invoiceiq.ocr.tesseract import TesseractOcrEngine

        engine = TesseractOcrEngine()
    elif name == "doctr":
        from invoiceiq.ocr.doctr import DocTrOcrEngine

        engine = DocTrOcrEngine()
    elif name in {"none", "null"}:
        engine = NullOcrEngine()
    else:
        raise ValueError(f"unknown OCR engine {name!r} (paddle | tesseract | doctr | none)")

    _CACHE[name] = engine
    return engine
