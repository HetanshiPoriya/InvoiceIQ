"""Evaluation metrics: normalised comparison, ANLS, line-item matching."""

from __future__ import annotations

import builtins
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

from metrics import anls, evaluate, match_line_items, normalise  # noqa: E402


def test_values_are_compared_as_a_user_would_compare_them():
    """Rs 3,304.00 and 3304.00 are the same total."""
    assert normalise("total", "Rs 3,304.00") == normalise("total", "3304.00")
    assert normalise("invoice_date", "14-12-2026") == normalise("invoice_date", "2026-12-14")
    assert normalise("vendor_name", "  Shree  Ganesh ") == normalise("vendor_name", "shree ganesh")
    assert normalise("vendor_gstin", "27aapfu0939f1zv") == "27AAPFU0939F1ZV"


def test_blank_values_normalise_to_none():
    for blank in (None, "", "null"):
        assert normalise("total", blank) is None


def test_anls_gives_partial_credit_above_the_threshold():
    assert anls("Shree Ganesh Traders", "Shree Ganesh Traders") == 1.0
    assert 0.8 < anls("Shree Ganesh Tradres", "Shree Ganesh Traders") < 1.0


def test_anls_zeroes_a_value_that_is_mostly_wrong():
    """Half right is wrong; the threshold stops ANLS flattering the model."""
    assert anls("completely different", "Shree Ganesh Traders") == 0.0
    assert anls(None, "Shree Ganesh Traders") == 0.0
    assert anls(None, None) == 1.0


def test_line_items_are_matched_despite_reordering():
    predicted = [
        {"description": "Stapler", "amount": "300.00"},
        {"description": "A4 Paper", "amount": "2500.00"},
    ]
    gold = [
        {"description": "A4 Paper", "amount": "2500.00"},
        {"description": "Stapler", "amount": "300.00"},
    ]

    pairs = dict(match_line_items(predicted, gold))
    assert pairs == {0: 1, 1: 0}


def test_a_missing_row_does_not_misalign_the_rest():
    """The reason Hungarian matching is worth the dependency."""
    predicted = [
        {"description": "A4 Paper", "amount": "2500.00"},
        {"description": "Pen Box", "amount": "150.00"},
    ]
    gold = [
        {"description": "A4 Paper", "amount": "2500.00"},
        {"description": "Stapler", "amount": "300.00"},
        {"description": "Pen Box", "amount": "150.00"},
    ]

    pairs = match_line_items(predicted, gold)
    assert (0, 0) in pairs
    assert (1, 2) in pairs  # Pen Box matched across the gap
    assert (None, 1) in pairs  # Stapler recorded as a miss


def test_empty_sides():
    assert match_line_items([], []) == []
    assert match_line_items([], [{"description": "x"}]) == [(None, 0)]
    assert match_line_items([{"description": "x"}], []) == [(0, None)]


def test_perfect_prediction_scores_one():
    gold = {
        "vendor_gstin": "27AAPFU0939F1ZV",
        "invoice_number": "SGT/2026/0142",
        "invoice_date": "2026-12-14",
        "total": "3304.00",
        "line_items": [{"description": "A4 Paper", "amount": "2500.00"}],
    }
    predicted = dict(gold, total="Rs 3,304.00", validation_passed=True, latency_ms=120)

    result = evaluate([predicted], [gold])
    assert result.document_exact_match == 1.0
    assert result.fields["total"].f1 == 1.0
    assert result.validation_pass_rate == 1.0
    assert result.median_latency_ms == 120


def test_a_wrong_key_field_breaks_document_exact_match():
    gold = {
        "vendor_gstin": "27AAPFU0939F1ZV",
        "invoice_number": "A/1",
        "invoice_date": "2026-12-14",
        "total": "3304.00",
        "line_items": [],
    }
    predicted = dict(gold, total="8304.00")

    result = evaluate([predicted], [gold])
    assert result.document_exact_match == 0.0
    assert result.fields["total"].f1 == 0.0


def test_precision_and_recall_separate_guessing_from_silence():
    """Inventing a value and leaving it blank are different failures."""
    gold = [{"total": "100.00", "line_items": []}, {"total": None, "line_items": []}]
    predicted = [{"total": None, "line_items": []}, {"total": "50.00", "line_items": []}]

    score = evaluate(predicted, gold).fields["total"]
    assert score.false_negative == 1  # missed a real value
    assert score.false_positive == 1  # invented one
    assert score.f1 == 0.0


def test_comparison_table_renders_markdown():
    from metrics import comparison_table

    gold = {"total": "100.00", "line_items": []}
    results = {"rules": evaluate([gold], [gold])}

    table = comparison_table(results)
    assert table.startswith("| Engine |")
    assert "rules" in table


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError):
        evaluate([{"total": "1"}], [])


def block_scipy(monkeypatch):
    """Force ``match_line_items`` down its greedy fallback.

    CI installs the light extras and has no SciPy; a developer machine with the
    ``ml`` extra does. So the two branches each run in exactly one environment
    and neither was ever compared against the other.
    """
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            raise ImportError("scipy blocked for this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


MATCHING_CASES = [
    # (predicted, gold) - reordering, a gap, a rename, and nothing in common.
    (
        [
            {"description": "Stapler", "amount": "300.00"},
            {"description": "A4 Paper", "amount": "2500.00"},
        ],
        [
            {"description": "A4 Paper", "amount": "2500.00"},
            {"description": "Stapler", "amount": "300.00"},
        ],
    ),
    (
        [
            {"description": "A4 Paper", "amount": "2500.00"},
            {"description": "Pen Box", "amount": "150.00"},
        ],
        [
            {"description": "A4 Paper", "amount": "2500.00"},
            {"description": "Stapler", "amount": "300.00"},
            {"description": "Pen Box", "amount": "150.00"},
        ],
    ),
    (
        [{"description": "A4 Papr", "amount": "2500.00"}],
        [{"description": "A4 Paper", "amount": "2500.00"}],
    ),
    (
        [{"description": "Hammer", "amount": "99.00"}],
        [{"description": "Licence renewal", "amount": "4000.00"}],
    ),
    (
        [
            {"description": "Consulting", "amount": "1000.00"},
            {"description": "Consulting", "amount": "2000.00"},
        ],
        [
            {"description": "Consulting", "amount": "2000.00"},
            {"description": "Consulting", "amount": "1000.00"},
        ],
    ),
]


@pytest.mark.parametrize("predicted,gold", MATCHING_CASES)
def test_both_matching_backends_agree(predicted, gold, monkeypatch):
    """Hungarian and the greedy fallback must pair rows the same way.

    Evaluation numbers are reported from whichever machine ran the suite. If
    the two backends disagreed, the same engine would score differently on a
    laptop and in CI, and the comparison table would be meaningless.
    """
    hungarian = sorted(match_line_items(predicted, gold), key=lambda t: (t[0] is None, t))

    block_scipy(monkeypatch)
    greedy = sorted(match_line_items(predicted, gold), key=lambda t: (t[0] is None, t))

    assert hungarian == greedy


def test_the_greedy_fallback_really_ran(monkeypatch):
    """Guard the guard: prove blocking SciPy changes which branch executes."""
    block_scipy(monkeypatch)
    with pytest.raises(ImportError):
        import scipy.optimize  # noqa: F401
