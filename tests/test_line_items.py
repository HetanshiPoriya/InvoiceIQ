"""Clustering item words into table rows."""

from __future__ import annotations

from invoiceiq.document import Word
from invoiceiq.postprocess.bio_grouping import group_entities
from invoiceiq.postprocess.line_items import cluster_rows, extract_line_items, table_columns


def word(text: str, x: int, y: int, height: int = 20) -> Word:
    return Word(text=text, bbox=[x, y, x + 8 * len(text), y + height], conf=1.0)


def row_entities(y: int, description: str, quantity: str, amount: str):
    tokens = [word(description, 40, y), word(quantity, 300, y), word(amount, 480, y)]
    return group_entities(tokens, ["B-ITEM_DESC", "B-ITEM_QTY", "B-ITEM_AMOUNT"])


def test_words_on_the_same_line_become_one_row():
    entities = row_entities(100, "A4 Paper", "10", "2500.00")
    rows = cluster_rows(entities)

    assert len(rows) == 1
    assert len(rows[0]) == 3


def test_separate_lines_become_separate_rows():
    entities = row_entities(100, "A4 Paper", "10", "2500.00") + row_entities(
        140, "Stapler", "2", "300.00"
    )
    rows = cluster_rows(entities)

    assert len(rows) == 2


def test_slight_vertical_jitter_stays_one_row():
    """OCR boxes on one printed line are never pixel-aligned."""
    tokens = [word("A4 Paper", 40, 100), word("10", 300, 104), word("2500.00", 480, 98)]
    entities = group_entities(tokens, ["B-ITEM_DESC", "B-ITEM_QTY", "B-ITEM_AMOUNT"])

    assert len(cluster_rows(entities)) == 1


def test_rows_become_line_items_in_reading_order():
    entities = row_entities(100, "A4 Paper", "10", "2500.00") + row_entities(
        140, "Stapler", "2", "300.00"
    )
    items = extract_line_items(entities)

    assert [i.description.value for i in items] == ["A4 Paper", "Stapler"]
    assert [i.amount.value for i in items] == ["2500.00", "300.00"]
    assert items[0].quantity.value == "10"


def test_description_only_row_continues_the_one_above():
    """A wrapped description is not a new item."""
    entities = row_entities(100, "Annual Maintenance Contract", "1", "5000.00")
    entities += group_entities([word("for FY 2026-27", 40, 130)], ["B-ITEM_DESC"])

    items = extract_line_items(entities)
    assert len(items) == 1
    assert items[0].description.value == "Annual Maintenance Contract for FY 2026-27"


def test_rows_on_different_pages_are_never_merged():
    first = group_entities(
        [word("A4 Paper", 40, 100), word("2500.00", 480, 100)], ["B-ITEM_DESC", "B-ITEM_AMOUNT"]
    )
    second_tokens = [word("Stapler", 40, 100), word("300.00", 480, 100)]
    for token in second_tokens:
        token.page = 1
    second = group_entities(second_tokens, ["B-ITEM_DESC", "B-ITEM_AMOUNT"])

    rows = cluster_rows(first + second)
    assert len(rows) == 2


def test_empty_input():
    assert cluster_rows([]) == []
    assert extract_line_items([]) == []


def test_table_columns_come_from_the_header_row():
    header = [
        word("Description", 40, 200),
        word("HSN", 250, 200),
        word("Qty", 310, 200),
        word("Amount", 480, 200),
    ]
    body = [
        word("A4 Paper Ream 75 GSM", 40, 230),
        word("4802", 250, 230),
        word("2500.00", 480, 230),
    ]

    columns = table_columns(header + body)
    assert columns[:2] == [40, 250]
