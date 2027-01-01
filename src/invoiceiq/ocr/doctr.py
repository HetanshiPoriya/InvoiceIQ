"""docTR backend - a PyTorch alternative to PaddleOCR, for experiment E2.

docTR returns word boxes already (no line splitting needed) with coordinates
relative to the page, so they are scaled back to pixels here.
"""

from __future__ import annotations

from invoiceiq.document import Page, Word
from invoiceiq.ocr.base import OcrEngine
from invoiceiq.ocr.reading_order import sort_reading_order


class DocTrOcrEngine(OcrEngine):
    name = "doctr"

    def __init__(self, det_arch: str = "db_resnet50", reco_arch: str = "crnn_vgg16_bn") -> None:
        self.det_arch = det_arch
        self.reco_arch = reco_arch
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from doctr.models import ocr_predictor
            except ImportError as exc:  # pragma: no cover - optional extra
                raise ImportError("docTR backend needs: pip install python-doctr[torch]") from exc
            self._model = ocr_predictor(
                det_arch=self.det_arch, reco_arch=self.reco_arch, pretrained=True
            )
        return self._model

    def read(self, page: Page) -> list[Word]:
        import numpy as np

        result = self.model([np.array(page.image)])
        words: list[Word] = []
        width, height = page.width, page.height
        for doc_page in result.pages:
            for block in doc_page.blocks:
                for line in block.lines:
                    for word in line.words:
                        (rx1, ry1), (rx2, ry2) = word.geometry  # relative 0-1
                        words.append(
                            Word(
                                text=word.value,
                                bbox=[
                                    int(rx1 * width),
                                    int(ry1 * height),
                                    int(rx2 * width),
                                    int(ry2 * height),
                                ],
                                conf=float(word.confidence),
                                page=page.index,
                            )
                        )
        return sort_reading_order(words)
