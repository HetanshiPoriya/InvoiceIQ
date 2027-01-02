"""In-memory representation of a document as it moves through the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from PIL.Image import Image


@dataclass(slots=True)
class Word:
    """One OCR (or PDF text-layer) token with its position on the page image."""

    text: str
    bbox: list[int]  # [x1, y1, x2, y2] in page-image pixels
    conf: float = 1.0
    page: int = 0

    @property
    def cx(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def cy(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    def as_dict(self) -> dict[str, Any]:
        return {"text": self.text, "bbox": list(self.bbox), "conf": self.conf, "page": self.page}

    def normalized_bbox(self, width: int, height: int) -> list[int]:
        """Box rescaled to the 0-1000 grid LayoutLM expects."""
        x1, y1, x2, y2 = self.bbox
        scale_x, scale_y = 1000 / max(width, 1), 1000 / max(height, 1)
        box = [
            int(x1 * scale_x),
            int(y1 * scale_y),
            int(x2 * scale_x),
            int(y2 * scale_y),
        ]
        return [min(max(v, 0), 1000) for v in box]


@dataclass(slots=True)
class Page:
    """One rendered page, plus its words once they are known.

    ``words is None`` means "not read yet": the ingester only fills it in for
    digital PDFs, where the text layer gives perfect text and coordinates for
    free. Scans and photos leave it None and the pipeline runs OCR.
    """

    index: int
    image: Image
    width: int
    height: int
    words: list[Word] | None = None
    image_bgr: Any = None  # np.ndarray, set by preprocessing
    original_image: Image | None = None
    source: str = "render"  # render | text_layer | photo
    rotation: float = 0.0
    warped: bool = False

    @property
    def has_text_layer(self) -> bool:
        return self.source == "text_layer"

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words or [])

    def lines(self, tolerance: float = 0.6) -> list[list[Word]]:
        """Words grouped into visual lines, in reading order."""
        from invoiceiq.ocr.reading_order import group_into_lines

        return group_into_lines(self.words or [], tolerance=tolerance)


@dataclass(slots=True)
class Document:
    """A loaded document: pages plus the metadata the pipeline needs."""

    document_id: str
    filename: str
    pages: list[Page] = field(default_factory=list)
    sha256: str | None = None
    mime_type: str | None = None
    # Pages past ingest.max_pages that were not loaded. Dropping them quietly
    # is the worst option: their line items simply never appear, the totals
    # then fail to reconcile, and the reviewer is told the arithmetic is wrong
    # with no hint that part of the document was never read.
    pages_dropped: int = 0

    def __len__(self) -> int:
        return len(self.pages)

    def __iter__(self):
        return iter(self.pages)

    @property
    def all_words(self) -> list[Word]:
        return [w for p in self.pages for w in (p.words or [])]

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.pages)

    @property
    def needs_ocr(self) -> bool:
        return any(p.words is None for p in self.pages)


class UnreadableDocument(Exception):
    """The file cannot be parsed at all - not worth retrying."""
