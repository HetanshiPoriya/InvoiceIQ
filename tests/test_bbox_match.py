"""Recovering bounding boxes for values generated without any.

Donut and VLMs return text with no coordinates, so the review UI has nothing to
highlight until the values are matched back against OCR words.
"""

from __future__ import annotations

from invoiceiq.document import Page, Word
from invoiceiq.postprocess.bbox_match import attach_bboxes, find_value_bbox
from invoiceiq.schema import ExtractedField, InvoiceExtraction


def words(*specs: tuple[str, int]) -> list[Word]:
    return [
        Word(text=text, bbox=[x, 100, x + 10 * len(text), 120], conf=1.0) for text, x in specs
    ]


PAGE_WORDS = words(
    ("SHREE", 40), ("GANESH", 110), ("TRADERS", 200), ("GSTIN:", 40),
    ("27AAPFU0939F1ZV", 120), ("Total", 400), ("3304.00", 480),
)


def test_exact_value_is_located():
    bbox, score = find_value_bbox("3304.00", PAGE_WORDS)
    assert score == 1.0
    assert bbox == [480, 100, 480 + 70, 120]


def test_a_value_split_across_tokens_is_reassembled():
    """The box must span every word the value occupies."""
    bbox, score = find_value_bbox("SHREE GANESH TRADERS", PAGE_WORDS)
    assert score == 1.0
    assert bbox == [40, 100, 200 + 70, 120]


def test_formatting_differences_do_not_prevent_a_match():
    """The generated value rarely matches the printed string character for character."""
    bbox, score = find_value_bbox("Rs 3,304.00", PAGE_WORDS)
    assert bbox is not None
    assert score > 0.8


def test_a_value_that_is_not_on_the_page_is_not_matched():
    bbox, _ = find_value_bbox("9999.99", PAGE_WORDS)
    assert bbox is None


def test_empty_inputs():
    assert find_value_bbox("", PAGE_WORDS) == (None, 0.0)
    assert find_value_bbox("3304.00", []) == (None, 0.0)


def test_attach_bboxes_fills_in_missing_boxes_only():
    """A box the engine already provided must not be overwritten."""

    class FakeImage:
        width, height = 900, 1200

    page = Page(index=0, image=FakeImage(), width=900, height=1200, words=PAGE_WORDS)
    extraction = InvoiceExtraction(
        vendor_name=ExtractedField(value="SHREE GANESH TRADERS", confidence=0.9),
        total=ExtractedField(value="3304.00", confidence=0.9),
        vendor_gstin=ExtractedField(
            value="27AAPFU0939F1ZV", confidence=0.9, bbox=[1, 2, 3, 4]
        ),
    )

    attach_bboxes(extraction, [page])

    assert extraction.vendor_name.bbox is not None
    assert extraction.total.bbox is not None
    assert extraction.vendor_gstin.bbox == [1, 2, 3, 4]


def test_attach_bboxes_is_a_no_op_without_words():
    class FakeImage:
        width, height = 900, 1200

    page = Page(index=0, image=FakeImage(), width=900, height=1200, words=None)
    extraction = InvoiceExtraction(total=ExtractedField(value="3304.00", confidence=0.9))

    attach_bboxes(extraction, [page])
    assert extraction.total.bbox is None
