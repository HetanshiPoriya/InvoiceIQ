"""The synthetic generator must produce invoices that pass every rule.

If the generator and the validator disagree, one of them is wrong - and that is
worth finding out *before* training a model on thousands of documents. This
test is how that bug gets caught: it already found one (tax being checked
against the subtotal before discount rather than after).
"""

from __future__ import annotations

import random
import sys
from decimal import Decimal
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "synth"))

from generate import make_invoice, validate_records  # noqa: E402

from invoiceiq.validation.gstin import is_valid_gstin  # noqa: E402
from invoiceiq.validation.words_to_number import words_to_number  # noqa: E402


@pytest.fixture(scope="module")
def invoices():
    rng = random.Random(7)
    return [make_invoice(rng, i) for i in range(120)]


def test_every_generated_invoice_passes_validation(invoices):
    failures = validate_records([invoice.as_record() for invoice in invoices])
    assert failures == [], failures[:3]


def test_generated_gstins_have_valid_checksums(invoices):
    for invoice in invoices:
        assert is_valid_gstin(invoice.fields["vendor_gstin"])
        assert is_valid_gstin(invoice.fields["buyer_gstin"])


def test_tax_type_follows_from_the_two_states(invoices):
    for invoice in invoices:
        fields = invoice.fields
        if fields["interstate"]:
            assert fields["igst"] is not None
            assert fields["cgst"] is None and fields["sgst"] is None
        else:
            assert fields["igst"] is None
            assert fields["cgst"] == fields["sgst"]


def test_line_amounts_add_up_to_the_subtotal(invoices):
    for invoice in invoices:
        line_sum = sum((item.amount for item in invoice.line_items), Decimal("0"))
        assert line_sum == Decimal(invoice.fields["subtotal"])


def test_totals_close_exactly(invoices):
    for invoice in invoices:
        fields = invoice.fields
        expected = (
            Decimal(fields["subtotal"])
            - Decimal(fields["discount"] or "0")
            + Decimal(fields["cgst"] or "0")
            + Decimal(fields["sgst"] or "0")
            + Decimal(fields["igst"] or "0")
            + Decimal(fields["round_off"] or "0")
        )
        assert abs(expected - Decimal(fields["total"])) <= Decimal("0.01")


def test_amount_in_words_matches_the_total(invoices):
    for invoice in invoices:
        parsed = words_to_number(invoice.fields["amount_in_words"])
        assert parsed == Decimal(invoice.fields["total"])


def test_both_tax_branches_are_well_represented(invoices):
    """Training needs both, or the model learns only one tax head."""
    interstate = sum(1 for i in invoices if i.fields["interstate"])
    assert 0.2 < interstate / len(invoices) < 0.8


def test_layout_variety_is_large(invoices):
    """Layout variety matters far more than document count for document AI."""
    sys.path.insert(0, str(PROJECT_ROOT / "synth"))
    from generate import TEMPLATES
    from themes import THEMES

    assert len(TEMPLATES) * len(THEMES) >= 15


def test_generator_is_deterministic_for_a_given_seed():
    """Reproducibility: a reported number must be regenerable."""
    first = make_invoice(random.Random(42), 0).fields
    second = make_invoice(random.Random(42), 0).fields

    assert first["vendor_gstin"] == second["vendor_gstin"]
    assert first["total"] == second["total"]
