"""Recovering bounding boxes for values that came without any.

Donut and VLMs generate text directly from the image: they produce
``"total": "3304.00"`` with no idea where on the page that was printed. The
review UI needs a box to highlight, so the value is matched back against the
OCR words by fuzzy string similarity.

This is best-effort by design - a missing box costs a highlight, never a wrong
value.
"""

from __future__ import annotations

import re

from invoiceiq.document import Page, Word
from invoiceiq.schema import ExtractedField, InvoiceExtraction, union_box

_NON_ALNUM = re.compile(r"[^0-9a-z]")


def _key(text: str) -> str:
    return _NON_ALNUM.sub("", text.lower())


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    try:
        from rapidfuzz import fuzz

        return fuzz.ratio(a, b) / 100.0
    except ImportError:  # pragma: no cover - rapidfuzz is a core dep
        from difflib import SequenceMatcher

        return SequenceMatcher(None, a, b).ratio()


def find_value_bbox(
    value: str, words: list[Word], *, min_score: float = 0.82, max_span: int = 8
) -> tuple[list[int] | None, float]:
    """Locate ``value`` among ``words``; returns (bbox, match score).

    Scans every window of up to ``max_span`` consecutive words, since a value
    may have been split ("27AAPFU0939F1ZV" read as two tokens) or joined.
    """
    target = _key(value)
    if not target or not words:
        return None, 0.0

    best_score, best_window = 0.0, None
    for start in range(len(words)):
        joined = ""
        for end in range(start, min(start + max_span, len(words))):
            joined += _key(words[end].text)
            if not joined:
                continue
            # Stop growing the window once it is much longer than the target.
            if len(joined) > len(target) * 2 + 4:
                break
            score = _similarity(joined, target)
            if score > best_score:
                best_score = score
                best_window = (start, end)
            if score == 1.0:
                break
        if best_score == 1.0:
            break

    if best_window is None or best_score < min_score:
        return None, best_score
    start, end = best_window
    boxes = [w.bbox for w in words[start : end + 1] if w.bbox]
    return (union_box(boxes) if boxes else None), best_score


def attach_bboxes(extraction: InvoiceExtraction, pages: list[Page]) -> InvoiceExtraction:
    """Fill in missing boxes on every field by matching against OCR words.

    Mutates and returns ``extraction``. Fields that already carry a box (and
    line items, which are matched the same way) are left untouched.
    """
    words_by_page: list[tuple[int, list[Word]]] = [
        (page.index, page.words or []) for page in pages if page.words
    ]
    if not words_by_page:
        return extraction

    def locate(field: ExtractedField) -> None:
        if field.bbox is not None or not field.value:
            return
        best: tuple[float, int, list[int]] | None = None
        for page_index, words in words_by_page:
            bbox, score = find_value_bbox(field.value, words)
            if bbox is not None and (best is None or score > best[0]):
                best = (score, page_index, bbox)
        if best is not None:
            field.bbox = best[2]
            field.page = best[1]

    for _name, header_field in extraction.header_fields().items():
        locate(header_field)

    for item in extraction.line_items:
        for field in (
            item.description,
            item.hsn_sac,
            item.quantity,
            item.unit_price,
            item.tax_rate,
            item.amount,
        ):
            if field is not None:
                locate(field)

    return extraction
