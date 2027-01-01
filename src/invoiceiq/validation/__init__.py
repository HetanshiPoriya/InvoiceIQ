"""Validation: GST rules, arithmetic and constraint-based correction."""

from __future__ import annotations

from invoiceiq.config import GstConfig, get_gst_config
from invoiceiq.schema import NormalizedInvoice, ValidationIssue
from invoiceiq.validation.correction import apply_corrections
from invoiceiq.validation.gst_rules import (
    check_dates,
    check_gstins,
    check_required_fields,
    check_state_consistency,
    check_tax_amount,
    check_tax_rates,
    check_tax_type,
)
from invoiceiq.validation.gstin import (
    gstin_checksum,
    is_valid_gstin,
    make_gstin,
    repair_gstin,
    validate_gstin,
)
from invoiceiq.validation.totals import (
    check_amount_in_words,
    check_line_item_math,
    check_round_off,
    check_subtotal,
    check_total,
    expected_total,
)
from invoiceiq.validation.words_to_number import number_to_words, words_to_number

__all__ = [
    "apply_corrections",
    "expected_total",
    "gstin_checksum",
    "is_valid_gstin",
    "make_gstin",
    "number_to_words",
    "repair_gstin",
    "validate",
    "validate_gstin",
    "words_to_number",
]


def validate(
    invoice: NormalizedInvoice, config: GstConfig | None = None
) -> list[ValidationIssue]:
    """Run every rule. ERRORs block auto-approval; WARNINGs are advisory.

    Order is presentation order, roughly "is it there" -> "is it well-formed"
    -> "does it add up", which is how a reviewer reads the list.
    """
    config = config or get_gst_config()
    issues: list[ValidationIssue] = []

    issues += check_required_fields(invoice)
    issues += check_gstins(invoice)
    issues += check_tax_type(invoice, config)
    issues += check_tax_rates(invoice, config)
    issues += check_tax_amount(invoice, config)

    for check in (check_subtotal, check_total, check_round_off, check_amount_in_words):
        issue = check(invoice, config)
        if issue is not None:
            issues.append(issue)

    issues += check_line_item_math(invoice, config)
    issues += check_dates(invoice, config)
    issues += check_state_consistency(invoice)
    return issues
