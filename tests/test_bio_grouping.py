"""BIO tag decoding, including the malformed sequences real models produce."""

from __future__ import annotations

import pytest

from invoiceiq.document import Word
from invoiceiq.postprocess.bio_grouping import (
    best_entity,
    candidates_for,
    group_entities,
    lowest_on_page,
)


def words(*texts: str) -> list[Word]:
    return [
        Word(text=text, bbox=[i * 50, 10, i * 50 + 40, 30], conf=1.0)
        for i, text in enumerate(texts)
    ]


def test_multiword_field_is_reassembled():
    tags = ["B-VENDOR_NAME", "I-VENDOR_NAME", "I-VENDOR_NAME"]
    entities = group_entities(words("Shree", "Ganesh", "Traders"), tags, [0.9, 0.8, 0.95])

    assert len(entities) == 1
    assert entities[0].label == "VENDOR_NAME"
    assert entities[0].text == "Shree Ganesh Traders"
    assert entities[0].bbox == [0, 10, 140, 30]
    assert entities[0].confidence == pytest.approx((0.9 + 0.8 + 0.95) / 3)


def test_b_tag_starts_a_new_entity_even_for_the_same_label():
    """Two adjacent fields of the same type must not merge into one."""
    tags = ["B-ITEM_AMOUNT", "B-ITEM_AMOUNT"]
    entities = group_entities(words("2500.00", "300.00"), tags)

    assert len(entities) == 2


def test_i_tag_without_a_preceding_b_starts_an_entity():
    """Models mislabel the first word; dropping it would lose the field."""
    tags = ["O", "I-TOTAL"]
    entities = group_entities(words("Total", "3304.00"), tags, [0.1, 0.92])

    assert len(entities) == 1
    assert entities[0].label == "TOTAL"
    assert entities[0].text == "3304.00"


def test_label_change_mid_entity_splits_it():
    tags = ["B-VENDOR_NAME", "I-BUYER_NAME"]
    entities = group_entities(words("Shree", "Acme"), tags)

    assert [e.label for e in entities] == ["VENDOR_NAME", "BUYER_NAME"]


def test_bridge_gap_rejoins_a_field_broken_by_one_stray_o():
    tokens = words("Shree", "Ganesh", "Traders")
    tags = ["B-VENDOR_NAME", "O", "I-VENDOR_NAME"]

    strict = group_entities(tokens, tags, bridge_gap=0)
    bridged = group_entities(tokens, tags, bridge_gap=1)

    assert len(strict) == 2
    assert len(bridged) == 1
    assert bridged[0].text == "Shree Ganesh Traders"


def test_empty_and_all_o_sequences():
    assert group_entities([], []) == []
    assert group_entities(words("a", "b"), ["O", "O"]) == []


def test_best_entity_picks_the_most_confident_duplicate():
    tokens = words("2800.00", "3304.00")
    entities = group_entities(tokens, ["B-TOTAL", "B-TOTAL"], [0.55, 0.93])

    assert best_entity(entities, "TOTAL").text == "3304.00"
    assert best_entity(entities, "CGST") is None


def test_candidates_are_ranked_for_constraint_correction():
    tokens = words("2800.00", "3304.00", "504.00")
    entities = group_entities(tokens, ["B-TOTAL"] * 3, [0.55, 0.93, 0.70])

    ranked = candidates_for(entities, "TOTAL", top_k=2)
    assert [e.text for e in ranked] == ["3304.00", "504.00"]


def test_lowest_on_page_breaks_ties_for_the_total():
    """The grand total is the last amount printed on almost every invoice."""
    upper = Word(text="2800.00", bbox=[400, 100, 480, 120])
    lower = Word(text="3304.00", bbox=[400, 400, 480, 420])
    entities = group_entities([upper, lower], ["B-TOTAL", "B-TOTAL"], [0.9, 0.9])

    assert lowest_on_page(entities).text == "3304.00"
