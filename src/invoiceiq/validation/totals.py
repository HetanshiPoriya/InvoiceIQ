"""Arithmetic checks.

These are the rules that catch a model silently reading the subtotal as the
total. They are deliberately independent of which engine produced the numbers:
validation does not know or care whether a value came from a regex, LayoutLMv3
or a VLM, which is exactly what lets it catch all three.

Every comparison is within a configured tolerance (default +/- Rs 1), because
invoices legitimately round at several points and demanding exactness would
flag correct documents.
"""

from __future__ import annotations

from decimal import Decimal

from invoiceiq.config import GstConfig, get_gst_config
from invoiceiq.schema import NormalizedInvoice, Severity, ValidationIssue

ZERO = Decimal("0")


def _money(value: Decimal | None) -> Decimal:
    return value if value is not None else ZERO


def expected_total(invoice: NormalizedInvoice) -> Decimal | None:
    """subtotal - discount + CGST + SGST + IGST + cess + round-off."""
    if invoice.subtotal is None:
        return None
    return (
        invoice.subtotal
        - _money(invoice.discount)
        + _money(invoice.cgst)
        + _money(invoice.sgst)
        + _money(invoice.igst)
        + _money(invoice.cess)
        + _money(invoice.round_off)
    )


def check_subtotal(
    invoice: NormalizedInvoice, config: GstConfig | None = None
) -> ValidationIssue | None:
    """Line amounts must add up to the subtotal."""
    config = config or get_gst_config()
    amounts = [i.amount for i in invoice.line_items if i.amount is not None]
    if not amounts or invoice.subtotal is None:
        return None
    line_sum = sum(amounts, ZERO)
    difference = abs(line_sum - invoice.subtotal)
    if difference > config.tol("subtotal"):
        return ValidationIssue(
            rule="SUBTOTAL_MISMATCH",
            severity=Severity.ERROR,
            message=(
                f"Line items add up to {line_sum}, but the subtotal reads "
                f"{invoice.subtotal} (off by {difference})"
            ),
            fields=["subtotal", "line_items"],
        )
    return None


def check_total(
    invoice: NormalizedInvoice, config: GstConfig | None = None
) -> ValidationIssue | None:
    """The grand total must equal subtotal - discount + taxes + round-off."""
    config = config or get_gst_config()
    if invoice.total is None or invoice.subtotal is None:
        return None
    expected = expected_total(invoice)
    if expected is None:
        return None
    difference = abs(expected - invoice.total)
    if difference > config.tol("total"):
        return ValidationIssue(
            rule="TOTAL_MISMATCH",
            severity=Severity.ERROR,
            message=(
                f"Computed {expected} from the components, but the invoice total "
                f"reads {invoice.total} (off by {difference})"
            ),
            fields=["subtotal", "discount", "cgst", "sgst", "igst", "cess", "round_off", "total"],
        )
    return None


def check_line_item_math(
    invoice: NormalizedInvoice, config: GstConfig | None = None
) -> list[ValidationIssue]:
    """quantity x unit price should equal the line amount.

    A WARNING, not an ERROR: per-unit discounts and weight-based pricing make
    legitimate exceptions common.
    """
    config = config or get_gst_config()
    tolerance = config.tol("line_item")
    issues: list[ValidationIssue] = []

    for item in invoice.line_items:
        if item.quantity is None or item.unit_price is None or item.amount is None:
            continue
        expected = (item.quantity * item.unit_price).quantize(Decimal("0.01"))
        difference = abs(expected - item.amount)
        if difference > tolerance:
            issues.append(
                ValidationIssue(
                    rule="LINE_ITEM_MATH",
                    severity=Severity.WARNING,
                    message=(
                        f"Row {item.position + 1} ({item.description or 'unnamed'}): "
                        f"{item.quantity} x {item.unit_price} = {expected}, "
                        f"but the amount reads {item.amount}"
                    ),
                    fields=[f"line_items.{item.position}.amount"],
                )
            )
    return issues


def check_round_off(
    invoice: NormalizedInvoice, config: GstConfig | None = None
) -> ValidationIssue | None:
    """A round-off larger than a rupee is almost certainly a misread field."""
    config = config or get_gst_config()
    if invoice.round_off is None:
        return None
    limit = config.tol("round_off")
    if abs(invoice.round_off) >= limit:
        return ValidationIssue(
            rule="ROUND_OFF_TOO_LARGE",
            severity=Severity.WARNING,
            message=f"Round-off of {invoice.round_off} is Rs {limit} or more",
            fields=["round_off"],
        )
    return None


def check_amount_in_words(
    invoice: NormalizedInvoice, config: GstConfig | None = None
) -> ValidationIssue | None:
    """The words must agree with the digits.

    This is the cheapest independent check in the whole system: the invoice
    states its own total twice, so OCR would have to make two consistent errors
    to get past it.
    """
    from invoiceiq.validation.words_to_number import words_to_number

    config = config or get_gst_config()
    if not invoice.amount_in_words or invoice.total is None:
        return None
    parsed = words_to_number(invoice.amount_in_words)
    if parsed is None:
        return None
    if abs(parsed - invoice.total) > config.tol("total"):
        return ValidationIssue(
            rule="AMOUNT_IN_WORDS_MISMATCH",
            severity=Severity.WARNING,
            message=(
                f"Words read as {parsed} ({invoice.amount_in_words!r}), "
                f"but the total is {invoice.total}"
            ),
            fields=["amount_in_words", "total"],
        )
    return None
