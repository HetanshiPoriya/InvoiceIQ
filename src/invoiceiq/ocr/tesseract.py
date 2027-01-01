"""Tesseract backend - the weak baseline, kept for experiment E2.

Tesseract is noticeably worse than PaddleOCR on phone photos, which is exactly
why it is worth measuring: it quantifies how much of the final accuracy comes
from OCR quality rather than from the layout model.
"""

from __future__ import annotations

from invoiceiq.document import Page, Word
from invoiceiq.ocr.base import OcrEngine
from invoiceiq.ocr.reading_order import sort_reading_order


class TesseractOcrEngine(OcrEngine):
    name = "tesseract"

    def __init__(self, lang: str = "eng", psm: int = 6) -> None:
        self.lang = lang
        self.psm = psm  # 6 = "assume a single uniform block of text"

    def read(self, page: Page) -> list[Word]:
        try:
            import pytesseract
            from pytesseract import Output
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError("Tesseract backend needs: pip install pytesseract") from exc

        data = pytesseract.image_to_data(
            page.image,
            lang=self.lang,
            config=f"--psm {self.psm}",
            output_type=Output.DICT,
        )
        words: list[Word] = []
        for i, text in enumerate(data["text"]):
            if not text or not text.strip():
                continue
            conf = float(data["conf"][i])
            if conf < 0:  # -1 marks layout-only blocks, not recognised text
                continue
            x, y, w, h = (data[k][i] for k in ("left", "top", "width", "height"))
            words.append(
                Word(
                    text=text.strip(),
                    bbox=[int(x), int(y), int(x + w), int(y + h)],
                    conf=conf / 100.0,
                    page=page.index,
                )
            )
        return sort_reading_order(words)
