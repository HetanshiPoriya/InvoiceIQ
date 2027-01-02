"""The training-data preparation, which needs no GPU to be wrong.

The README claims word-level BIO labels are derived from the text layer with
no annotation step. That claim is only worth making if it is checked: a silent
failure here produces a dataset that trains a model to ignore a field, and
nothing downstream would say so until someone had spent GPU hours.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "training"))

from prepare_layoutlm import candidate_values, key, tag_words  # noqa: E402

from invoiceiq.document import Word  # noqa: E402


def words_from(pairs):
    """Build words on one synthetic line, 20px apart."""
    out = []
    x = 40
    for text in pairs:
        width = 10 * len(text)
        out.append(Word(text=text, bbox=[x, 100, x + width, 125]))
        x += width + 7
    return out


@pytest.mark.parametrize(
    ("record", "expected_first"),
    [
        ({"invoice_date": [2025, 1, 18], "invoice_date_display": "18-Jan-2025"}, "18-Jan-2025"),
        ({"invoice_date": [2025, 1, 18]}, "2025-01-18"),
        ({"invoice_date": "2026-12-14"}, "2026-12-14"),
    ],
)
def test_date_candidates_prefer_the_printed_form(record, expected_first):
    assert candidate_values("invoice_date", record)[0] == expected_first


def test_date_candidates_cover_the_common_indian_printed_forms():
    """Real labelled data has no _display field, so the printed forms have to
    be derived from the canonical date or nothing will ever match."""
    candidates = candidate_values("invoice_date", {"invoice_date": "2026-12-14"})
    for form in ("14-12-2026", "14/12/2026", "14-Dec-2026", "14 Dec 2026"):
        assert form in candidates


def test_absent_fields_produce_no_candidates():
    assert candidate_values("due_date", {"due_date": None}) == []
    assert candidate_values("due_date", {}) == []


def test_non_date_fields_are_passed_through_unchanged():
    assert candidate_values("total", {"total": "3304.00"}) == ["3304.00"]


def test_a_printed_date_is_tagged_from_a_canonical_ground_truth():
    """Regression: the matcher looked for "2025-01-18" while the page printed
    "18-Jan-2025", so invoice_date was unlocatable in 40 of 40 documents and
    every training example carried no date label at all."""
    words = words_from(["Date:", "18-Jan-2025"])
    tags = tag_words(words, {"invoice_date": [2025, 1, 18], "invoice_date_display": "18-Jan-2025"})
    assert "B-INVOICE_DATE" in tags
    assert tags[words.index(next(w for w in words if w.text == "18-Jan-2025"))].endswith(
        "INVOICE_DATE"
    )


def test_a_multiword_value_claims_consecutive_words_as_b_then_i():
    words = words_from(["Shree", "Ganesh", "Traders"])
    tags = tag_words(words, {"vendor_name": "Shree Ganesh Traders"})
    assert tags == ["B-VENDOR_NAME", "I-VENDOR_NAME", "I-VENDOR_NAME"]


def test_a_longer_field_claims_its_words_before_a_shorter_one():
    """ "Traders" must not be stolen from the vendor name by another field."""
    words = words_from(["Shree", "Ganesh", "Traders", "27AAPFU0939F1ZV"])
    tags = tag_words(
        words,
        {
            "vendor_name": "Shree Ganesh Traders",
            "vendor_gstin": "27AAPFU0939F1ZV",
        },
    )
    assert tags[:3] == ["B-VENDOR_NAME", "I-VENDOR_NAME", "I-VENDOR_NAME"]
    assert tags[3] == "B-VENDOR_GSTIN"


def test_single_token_money_fields_never_absorb_a_neighbour():
    words = words_from(["Subtotal", "2800.00", "CGST", "252.00"])
    tags = tag_words(words, {"subtotal": "2800.00", "cgst": "252.00"})
    assert tags[1] == "B-SUBTOTAL"
    assert tags[3] == "B-CGST"
    assert not any(t.startswith("I-SUBTOTAL") for t in tags)


def test_negative_round_off_is_tagged():
    words = words_from(["Round", "Off", "-0.40"])
    tags = tag_words(words, {"round_off": "-0.40"})
    assert tags[2] == "B-ROUND_OFF"


def test_key_ignores_punctuation_and_case():
    assert key("Rs. 3,304.00") == key("rs330400")
    assert key("27AAPFU0939F1ZV") == "27aapfu0939f1zv"


def test_tags_are_one_per_word():
    words = words_from(["Invoice", "No:", "SGT/2026/0142"])
    assert len(tag_words(words, {"invoice_number": "SGT/2026/0142"})) == len(words)


class TestDonutTargets:
    """Donut learns to emit the target sequence verbatim, so the target has to
    be something a model can reasonably produce from the page."""

    def test_dates_are_rendered_as_iso_not_a_python_list(self):
        """Regression: the generator stores [2025, 1, 18], which was
        interpolated straight into the target - training the model to emit a
        list repr, brackets and all, for a page reading "18-Jan-2025"."""
        from invoiceiq.engines.donut import DonutEngine

        assert DonutEngine._sequence_value([2025, 1, 18]) == "2025-01-18"
        assert DonutEngine._sequence_value("3304.00") == "3304.00"
        assert DonutEngine._sequence_value([1, 2]) == "[1, 2]"  # not a date: left alone

    def test_sequence_contains_an_iso_date_and_balanced_tags(self):
        from invoiceiq.engines.donut import DonutEngine

        sequence = DonutEngine.to_sequence(
            {
                "vendor_name": "Shree Ganesh Traders",
                "invoice_date": [2026, 12, 14],
                "total": "3304.00",
                "line_items": [{"description": "A4 Paper", "amount": "2500.00"}],
            }
        )

        assert "<s_invoice_date>2026-12-14</s_invoice_date>" in sequence
        assert "[2026" not in sequence
        assert sequence.startswith("<s_invoice>") and sequence.endswith("</s_invoice>")
        for tag in ("s_vendor_name", "s_total", "s_line_items"):
            assert sequence.count(f"<{tag}>") == sequence.count(f"</{tag}>")

    def test_the_emitted_date_parses_back_to_the_original(self):
        from datetime import date

        from invoiceiq.engines.donut import DonutEngine
        from invoiceiq.postprocess.normalize import parse_invoice_date

        rendered = DonutEngine._sequence_value([2026, 12, 14])
        assert parse_invoice_date(rendered) == date(2026, 12, 14)


def test_end_to_end_dataset_preparation(tmp_path):
    """Generate, prepare, and check every labelled field is really findable."""
    pytest.importorskip("jinja2")
    pytest.importorskip("pdfplumber")

    sys.path.insert(0, str(PROJECT_ROOT / "synth"))
    import generate
    from prepare_layoutlm import prepare

    corpus = tmp_path / "corpus"
    generate.generate(count=4, out_dir=corpus, seed=11)

    out = tmp_path / "prepared"
    # limit counts documents; the return counts examples, one per page.
    examples = prepare(corpus, out, limit=4)

    rows = [
        json.loads(line)
        for line in (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(rows) == examples
    assert len({row["document_id"] for row in rows}) == 4

    for row in rows:
        assert len(row["words"]) == len(row["tags"]) == len(row["bboxes"])
        assert all(0 <= v <= 1000 for box in row["bboxes"] for v in box)
        # The header is reprinted on every page, so it is tagged on every page.
        for label in ("VENDOR_NAME", "VENDOR_GSTIN", "INVOICE_NO", "INVOICE_DATE"):
            assert f"B-{label}" in row["tags"], f"{label} missing from {row['id']}"

    # The total sits on the last page only - but it must be tagged there, on
    # every document. Reading page one alone used to leave multi-page invoices
    # with no total at all, teaching the model that they have none.
    by_document: dict[str, list[dict]] = {}
    for row in rows:
        by_document.setdefault(row["document_id"], []).append(row)
    for document_id, pages in by_document.items():
        pages.sort(key=lambda r: r["page"])
        assert [r["page"] for r in pages] == list(range(1, len(pages) + 1))
        assert all(r["page_count"] == len(pages) for r in pages)
        assert "B-TOTAL" in pages[-1]["tags"], f"TOTAL missing from {document_id}"
        # Each page is paired with its own image, not page one's.
        assert len({r["id"] for r in pages}) == len(pages)
