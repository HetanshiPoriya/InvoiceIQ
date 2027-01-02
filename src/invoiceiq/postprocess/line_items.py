"""Grouping item-level words into table rows.

LayoutLMv3 knows a word is an ``ITEM_AMOUNT``; it does not know *which row* the
amount belongs to. Rows are recovered geometrically: item words whose vertical
centres sit within roughly half a line height belong to the same row.

Two wrinkles from real invoices:

* **Multi-line descriptions.** A row carrying only a description and no amount
  is a continuation of the row above, not a new item.
* **Multi-page tables.** Rows are clustered per page, then concatenated in page
  order.
"""

from __future__ import annotations

from invoiceiq.config import get_labels
from invoiceiq.document import Word
from invoiceiq.postprocess.bio_grouping import Entity
from invoiceiq.schema import ExtractedField, LineItem, Source

_ITEM_FIELD_BY_LABEL: dict[str, str] = {}


def _item_field_map() -> dict[str, str]:
    global _ITEM_FIELD_BY_LABEL
    if not _ITEM_FIELD_BY_LABEL:
        _ITEM_FIELD_BY_LABEL = {spec["label"]: spec["name"] for spec in get_labels().item_fields}
    return _ITEM_FIELD_BY_LABEL


def _median_height(entities: list[Entity]) -> float:
    heights = sorted(w.height for e in entities for w in e.words if w.height > 0)
    return heights[len(heights) // 2] if heights else 12.0


def cluster_rows(entities: list[Entity], tolerance: float = 0.6) -> list[list[Entity]]:
    """Cluster item entities into rows by vertical position, per page."""
    if not entities:
        return []
    threshold = max(_median_height(entities) * tolerance, 3.0)
    rows: list[list[Entity]] = []

    for entity in sorted(entities, key=lambda e: (e.page, e.cy)):
        for row in rows:
            same_page = row[0].page == entity.page
            if same_page and abs(_row_cy(row) - entity.cy) <= threshold:
                row.append(entity)
                break
        else:
            rows.append([entity])

    for row in rows:
        row.sort(key=lambda e: (e.bbox or [0])[0])
    rows.sort(key=lambda row: (row[0].page, _row_cy(row)))
    return rows


def _row_cy(row: list[Entity]) -> float:
    return sum(e.cy for e in row) / len(row)


def _field_from(entity: Entity, source: Source = Source.MODEL) -> ExtractedField:
    return ExtractedField(
        value=entity.text,
        confidence=entity.confidence,
        bbox=entity.bbox,
        page=entity.page,
        source=source,
    )


def rows_to_line_items(
    rows: list[list[Entity]], *, merge_continuations: bool = True
) -> list[LineItem]:
    """Turn clustered rows into ``LineItem`` objects."""
    field_map = _item_field_map()
    items: list[LineItem] = []

    for row in rows:
        values: dict[str, ExtractedField] = {}
        for entity in row:
            name = field_map.get(entity.label)
            if name is None:
                continue
            if name in values:
                # Same field twice in one row (a wrapped description): append.
                existing = values[name]
                values[name] = ExtractedField(
                    value=f"{existing.value} {entity.text}".strip(),
                    confidence=min(existing.confidence, entity.confidence),
                    bbox=existing.bbox,
                    page=existing.page,
                    source=existing.source,
                )
            else:
                values[name] = _field_from(entity)

        if not values:
            continue

        item = LineItem(
            description=values.get("description", ExtractedField.empty()),
            hsn_sac=values.get("hsn_sac"),
            quantity=values.get("quantity"),
            unit_price=values.get("unit_price"),
            tax_rate=values.get("tax_rate"),
            amount=values.get("amount", ExtractedField.empty()),
        )

        # A description-only row continues the previous item's description.
        is_continuation = (
            merge_continuations
            and items
            and item.description.present
            and not item.amount.present
            and item.quantity is None
            and item.unit_price is None
        )
        if is_continuation:
            previous = items[-1]
            previous.description = ExtractedField(
                value=f"{previous.description.value} {item.description.value}".strip(),
                confidence=min(previous.description.confidence, item.description.confidence),
                bbox=previous.description.bbox,
                page=previous.description.page,
                source=previous.description.source,
            )
            continue

        items.append(item)

    return [i for i in items if not i.is_empty]


def extract_line_items(entities: list[Entity], tolerance: float = 0.6) -> list[LineItem]:
    """Item entities -> line items, in one call."""
    field_map = _item_field_map()
    item_entities = [e for e in entities if e.label in field_map]
    return rows_to_line_items(cluster_rows(item_entities, tolerance))


HEADER_KEYWORDS: tuple[str, ...] = (
    "description",
    "qty",
    "quantity",
    "hsn",
    "sac",
    "amount",
    "particulars",
    "rate",
    "item",
    "unit",
    "value",
    "price",
    "goods",
)


def find_table_header(
    words: list[Word], header_keywords: tuple[str, ...] = HEADER_KEYWORDS
) -> tuple[int, list[Word], list[list[Word]]] | None:
    """Locate the item table's header row.

    A line carrying two or more column words ("Description ... HSN ... Amount")
    is the header. Returns its index, the line, and every line on the page, so
    callers can work relative to it.
    """
    if not words:
        return None
    from invoiceiq.ocr.reading_order import group_into_lines

    lines = group_into_lines(words)
    for index, line in enumerate(lines):
        text = " ".join(w.text.lower() for w in line)
        if sum(keyword in text for keyword in header_keywords) >= 2:
            return index, line, lines
    return None


def table_columns(words: list[Word]) -> list[int]:
    """Left edge of each column, taken from the header row.

    Header positions are far more reliable than token shape for deciding where
    the description ends: a product name legitimately contains digits
    ("A4 Paper Ream 75 GSM"), and only the column geometry knows that the 75
    is still part of the name.
    """
    found = find_table_header(words)
    if found is None:
        return []
    _, header, _ = found
    return sorted(w.bbox[0] for w in header)


#: Header words that name the description column, longest-first so
#: "description of goods" is not matched as "goods" in another column.
DESCRIPTION_KEYWORDS: tuple[str, ...] = (
    "description",
    "particulars",
    "goods",
    "product",
    "item",
)


def table_column_groups(words: list[Word]) -> list[list[Word]]:
    """The header row's words, grouped into the columns they actually form.

    A column heading is often several words ("Description of Goods", "HSN/SAC
    Code"), so one word per column is wrong: it puts a boundary in the middle
    of a heading. Grouping on the measured inter-column gap keeps each heading
    whole.
    """
    from invoiceiq.ocr.reading_order import split_into_columns

    found = find_table_header(words)
    if found is None:
        return []
    _, header, _ = found
    return split_into_columns(header)


def description_span(words: list[Word]) -> tuple[float, float] | None:
    """Horizontal span of the description column, from its own heading.

    The description is not simply "everything left of the second column": a
    great many invoices - including this project's own HTML templates - print a
    serial-number column first, and taking everything left of column two then
    returned the row number as the description and left the product name to be
    parsed as numbers. Find the heading that names the column and run to the
    next heading along.

    ``None`` when no heading names it, which leaves the caller's older
    second-column rule in place.
    """
    groups = table_column_groups(words)
    if not groups:
        return None
    for index, group in enumerate(groups):
        text = " ".join(w.text.lower() for w in group)
        if not any(keyword in text for keyword in DESCRIPTION_KEYWORDS):
            continue
        # Start at the heading word itself, not at the group's left edge. A
        # narrow serial column ("#", "Sr No") sits close enough to the
        # description heading to be grouped with it, and starting at the group
        # would carry the row number into every description.
        heading = next(
            (
                w
                for w in group
                if any(keyword in w.text.lower() for keyword in DESCRIPTION_KEYWORDS)
            ),
            group[0],
        )
        start = float(heading.bbox[0])
        if index + 1 < len(groups):
            return start, float(min(w.bbox[0] for w in groups[index + 1]))
        return start, float("inf")
    return None


def table_region(
    words: list[Word], header_keywords: tuple[str, ...] = HEADER_KEYWORDS
) -> list[int] | None:
    """Rough bounding box of the item table, from its header row.

    Used to discard item-looking words printed outside the table - terms and
    conditions often contain numbers that read like amounts. A proper solution
    is Table Transformer detection; this keyword heuristic covers most layouts
    at no inference cost.
    """
    found = find_table_header(words, header_keywords)
    if found is None:
        return None
    index, line, lines = found
    below = [w for line2 in lines[index:] for w in line2]
    return [
        min(w.bbox[0] for w in below),
        min(w.bbox[1] for w in line),
        max(w.bbox[2] for w in below),
        max(w.bbox[3] for w in below),
    ]
