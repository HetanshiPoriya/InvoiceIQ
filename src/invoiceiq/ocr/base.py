"""The OCR interface every backend implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

from invoiceiq.document import Page, Word


class OcrEngine(ABC):
    """Turn a page image into words with boxes and confidences."""

    name: str = "base"

    @abstractmethod
    def read(self, page: Page) -> list[Word]:
        """Recognise text on one page, in reading order."""

    def run(self, pages: list[Page]) -> list[Page]:
        """Fill in ``page.words`` for every page that does not have them yet."""
        for page in pages:
            if page.words is None:
                page.words = self.read(page)
                for word in page.words:
                    word.page = page.index
        return pages

    @staticmethod
    def _image_for(page: Page):
        """Prefer the preprocessed BGR array; fall back to the PIL image."""
        if page.image_bgr is not None:
            return page.image_bgr
        from invoiceiq.preprocess import pil_to_bgr

        return pil_to_bgr(page.image)


class NullOcrEngine(OcrEngine):
    """Reads nothing. Used when a page has no text layer and no OCR is installed.

    Returning no words (rather than raising) lets the rest of the pipeline run
    and produce a FAILED/NEEDS_REVIEW document with a clear reason, which is
    more useful than a stack trace in a Celery log.
    """

    name = "null"

    def read(self, page: Page) -> list[Word]:
        return []
