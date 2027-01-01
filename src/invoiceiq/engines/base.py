"""The extraction-engine interface.

Every engine - regex baseline, LayoutLMv3, Donut, a VLM - takes the same input
(pages with words and images) and returns the same ``InvoiceExtraction``. That
uniformity is what makes experiment E1 a fair comparison and lets the engine be
swapped by a single config value.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from invoiceiq.document import Page
from invoiceiq.schema import InvoiceExtraction


class ExtractionEngine(ABC):
    """Pages in, structured invoice out."""

    name: str = "base"
    needs_ocr: bool = True  # Donut reads pixels and needs no words

    @abstractmethod
    def extract(self, pages: list[Page]) -> InvoiceExtraction:
        """Extract fields from an already-loaded, already-OCR'd document."""

    def warmup(self) -> None:  # noqa: B027 - an optional hook, not abstract
        """Load weights ahead of the first request.

        Celery workers call this at startup: model loading takes seconds and
        must not be paid inside a task. Engines with nothing to load (the rules
        baseline) correctly inherit this no-op, so it must not be abstract.
        """

    @property
    def is_available(self) -> bool:
        """Whether this engine can run right now (weights present, deps installed)."""
        return True

    def __repr__(self) -> str:  # pragma: no cover - display helper
        return f"<{type(self).__name__} name={self.name!r}>"


class EngineUnavailable(RuntimeError):
    """The engine cannot run: missing weights or an uninstalled extra."""
