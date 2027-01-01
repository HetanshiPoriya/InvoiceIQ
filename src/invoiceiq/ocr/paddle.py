"""PaddleOCR backend.

PaddleOCR's result shape has changed between releases (list-of-list in 2.x,
``predict()`` dicts in 3.x), so all of that churn is quarantined in
``_iter_detections``. Pin the version in your environment and adjust there if
you upgrade.
"""

from __future__ import annotations

from collections.abc import Iterator

from invoiceiq.document import Page, Word
from invoiceiq.ocr.base import OcrEngine
from invoiceiq.ocr.reading_order import sort_reading_order, split_line_into_words


class PaddleOcrEngine(OcrEngine):
    name = "paddle"

    def __init__(self, lang: str = "en", **kwargs) -> None:
        self.lang = lang
        self._kwargs = kwargs
        self._ocr = None  # built lazily: loading the models takes seconds

    @property
    def ocr(self):
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:  # pragma: no cover - optional extra
                raise ImportError(
                    "PaddleOCR needs the 'ocr' extra: pip install 'invoiceiq[ocr]'"
                ) from exc
            # Detection + recognition weights download on first use.
            self._ocr = PaddleOCR(lang=self.lang, **self._kwargs)
        return self._ocr

    def read(self, page: Page) -> list[Word]:
        image = self._image_for(page)
        words: list[Word] = []
        for points, text, conf in self._iter_detections(image):
            if not text or not text.strip():
                continue
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            bbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
            # Paddle usually returns whole lines; split them into words so the
            # layout model gets one box per token.
            words.extend(split_line_into_words(text, bbox, float(conf), page.index))
        return sort_reading_order(words)

    def _iter_detections(self, image) -> Iterator[tuple[list, str, float]]:
        """Normalise the several PaddleOCR output shapes into (points, text, conf)."""
        ocr = self.ocr

        if hasattr(ocr, "predict"):  # PaddleOCR >= 3.0
            for result in ocr.predict(image):
                data = result if isinstance(result, dict) else getattr(result, "json", {})
                data = data.get("res", data) if isinstance(data, dict) else {}
                polys = data.get("dt_polys") or data.get("rec_polys") or []
                texts = data.get("rec_texts") or []
                scores = data.get("rec_scores") or []
                for poly, text, score in zip(polys, texts, scores, strict=False):
                    yield [list(p) for p in poly], str(text), float(score)
            return

        raw = ocr.ocr(image, cls=True)  # PaddleOCR 2.x
        for page_result in raw or []:
            for line in page_result or []:
                if not line:
                    continue
                points, payload = line[0], line[1]
                text, score = (
                    (payload[0], payload[1])
                    if isinstance(payload, list | tuple)
                    else (payload, 0.0)
                )
                yield [list(p) for p in points], str(text), float(score)
