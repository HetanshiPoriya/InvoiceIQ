"""Constraint-based correction: let the arithmetic fix the model.

When the totals do not add up, the usual cause is one misread field - the model
picked the subtotal as the total, or OCR turned an 8 into a 3. But the invoice
over-determines itself: subtotal, each tax head and the total are linked by an
equation, and the amount is also printed in words. So instead of sending the
document straight to a human, try the runner-up candidates for each amount
field and keep the combination that satisfies the arithmetic.

Two things keep this honest:

* a correction is applied only when it turns a failing check into a passing
  one, never to make a number "look nicer";
* every change is recorded as a ``Correction`` with a reason, and the field's
  provenance becomes ``rule``, so the review UI can show what was touched.

This is worth several points of document-level exact match, and it is the part
of the system that is easiest to explain: the rules are not just a grader, they
are a solver.
"""

from __future__ import annotations

from decimal import Decimal
from itertools import product

from invoiceiq.config import GstConfig, get_gst_config
from invoiceiq.postprocess.normalize import parse_amount
from invoiceiq.schema import (
    Correction,
    ExtractedField,
    InvoiceExtraction,
    NormalizedInvoice,
    Source,
)
from invoiceiq.validation.gstin import repair_gstin
from invoiceiq.validation.totals import expected_total
from invoiceiq.validation.words_to_number import words_to_number

ZERO = Decimal("0")

#: Amount fields worth re-deciding, in the order their candidates are tried.
CORRECTABLE = ("total", "subtotal", "cgst", "sgst", "igst")


def correct_gstins(extraction: InvoiceExtraction) -> list[Correction]:
    """Repair GSTINs whose checksum fails, where the fix is unambiguous."""
    corrections: list[Correction] = []
    for field_name in ("vendor_gstin", "buyer_gstin"):
        field = getattr(extraction, field_name, None)
        if field is None or not field.value:
            continue
        repaired, changed = repair_gstin(field.value)
        if changed and repaired:
            corrections.append(
                Correction(
                    field=field_name,
                    old_value=field.value,
                    new_value=repaired,
                    reason="GSTIN checksum failed; exactly one OCR-confusion variant is valid",
                    source=Source.RULE,
                )
            )
            field.value = repaired
            field.source = Source.RULE
    return corrections


def correct_total_from_words(
    extraction: InvoiceExtraction, invoice: NormalizedInvoice, config: GstConfig | None = None
) -> list[Correction]:
    """Trust the amount in words when it disagrees with the digits and the
    components agree with the words.

    The words are an independent reading of the same number, so when they match
    the computed total the digits are the thing that is wrong.
    """
    config = config or get_gst_config()
    if not invoice.amount_in_words or invoice.total is None:
        return []
    from_words = words_to_number(invoice.amount_in_words)
    if from_words is None or abs(from_words - invoice.total) <= config.tol("total"):
        return []

    computed = expected_total(invoice)
    if computed is None or abs(computed - from_words) > config.tol("total"):
        return []  # the words do not agree with the components either

    old = extraction.total.value
    extraction.total = ExtractedField(
        value=f"{from_words:.2f}",
        confidence=max(extraction.total.confidence, 0.85),
        bbox=extraction.total.bbox,
        page=extraction.total.page,
        source=Source.RULE,
    )
    return [
        Correction(
            field="total",
            old_value=old,
            new_value=f"{from_words:.2f}",
            reason="Amount in words agrees with the computed total; the printed digits do not",
            source=Source.RULE,
        )
    ]


def _candidate_values(
    field_name: str, extraction: InvoiceExtraction, candidates: dict[str, list[str]]
) -> list[Decimal | None]:
    """Current value first, then alternatives the engine offered."""
    field = getattr(extraction, field_name, None)
    values: list[Decimal | None] = []
    current = parse_amount(field.value) if field is not None else None
    values.append(current)
    for raw in candidates.get(field_name, []):
        parsed = parse_amount(raw)
        if parsed is not None and parsed not in values:
            values.append(parsed)
    return values


def _arithmetic_error(invoice: NormalizedInvoice) -> Decimal:
    """How far the invoice is from adding up. Zero means consistent."""
    error = ZERO
    expected = expected_total(invoice)
    if expected is not None and invoice.total is not None:
        error += abs(expected - invoice.total)
    amounts = [i.amount for i in invoice.line_items if i.amount is not None]
    if amounts and invoice.subtotal is not None:
        error += abs(sum(amounts, ZERO) - invoice.subtotal)
    if invoice.cgst and invoice.sgst:
        error += abs(invoice.cgst - invoice.sgst)
    return error


def _is_plausible(invoice: NormalizedInvoice, config: GstConfig | None = None) -> bool:
    """Reject arithmetically valid but nonsensical invoices.

    An invoice cannot have a negative taxable value or total, and the total
    cannot be less than the taxable value once tax has been added (a discount
    is already netted off the subtotal by the time the total is computed).

    Round-off is bounded, and checking it here matters more than it looks. It
    is the one amount on an invoice with a hard limit - it exists to absorb
    sub-rupee rounding, so it is never more than a rupee or so either way. A
    misread round-off that is actually the grand total from the row below
    otherwise lets the solver "prove" that the real total is wrong and
    overwrite a correctly read value with a fabricated one. Bounding it here
    makes the solver reject that whole branch instead, leaving the real total
    alone and the bad round-off to be flagged by ``ROUND_OFF_TOO_LARGE``.
    """
    config = config or get_gst_config()
    for field_name in ("subtotal", "total", "cgst", "sgst", "igst", "cess"):
        value = getattr(invoice, field_name, None)
        if value is not None and value < ZERO:
            return False
    if invoice.round_off is not None:
        limit = config.tol("round_off") + Decimal("1")
        if abs(invoice.round_off) > limit:
            return False
    if invoice.subtotal is not None and invoice.total is not None:
        discount = invoice.discount or ZERO
        if invoice.total + discount + Decimal("1") < invoice.subtotal:
            return False
    return True


def solve_amounts(
    extraction: InvoiceExtraction,
    invoice: NormalizedInvoice,
    candidates: dict[str, list[str]] | None = None,
    config: GstConfig | None = None,
) -> list[Correction]:
    """Search candidate amounts for the combination that adds up.

    Search space is deliberately tiny - at most the top few candidates for five
    fields - so this costs microseconds, not a second inference pass.
    """
    config = config or get_gst_config()
    candidates = candidates or {}
    baseline_error = _arithmetic_error(invoice)
    if baseline_error <= config.tol("total"):
        return []  # already consistent; leave it alone

    fields = [name for name in CORRECTABLE if getattr(extraction, name, None) is not None]
    options = {name: _candidate_values(name, extraction, candidates) for name in fields}

    # Derive a missing or mismatched total from the components, and vice versa.
    derived_total = expected_total(invoice)
    if derived_total is not None and derived_total not in options.get("total", []):
        options.setdefault("total", []).append(derived_total)
    if invoice.total is not None and invoice.total > ZERO:
        derived_subtotal = (
            invoice.total
            - invoice.tax_total
            + (invoice.discount or ZERO)
            - (invoice.round_off or ZERO)
        )
        if derived_subtotal > ZERO and derived_subtotal not in options.get("subtotal", []):
            options.setdefault("subtotal", []).append(derived_subtotal)

    # Drop impossible candidates. Without this the search happily "solves" the
    # arithmetic with a negative subtotal - consistent, and obvious nonsense.
    options = {
        name: [v for v in values if v is None or v >= ZERO] for name, values in options.items()
    }

    names = [n for n in options if len(options[n]) > 1]
    if not names:
        return []

    def changed_count(assignment: dict[str, Decimal | None]) -> int:
        return sum(
            1
            for name, value in assignment.items()
            if value != _candidate_values(name, extraction, candidates)[0]
        )

    best_error = baseline_error
    best_changes = len(names) + 1
    best_assignment: dict[str, Decimal | None] | None = None

    for combo in product(*(options[name] for name in names)):
        trial = invoice.model_copy(deep=True)
        assignment = dict(zip(names, combo, strict=True))
        for name, value in assignment.items():
            setattr(trial, name, value)
        if not _is_plausible(trial, config):
            continue
        error = _arithmetic_error(trial)
        changes = changed_count(assignment)
        # Fewest edits wins among equally consistent solutions: one misread
        # field is far likelier than three.
        if (error, changes) < (best_error, best_changes):
            best_error, best_changes, best_assignment = error, changes, assignment

    if best_assignment is None or best_error > config.tol("total"):
        return []  # no combination makes the invoice consistent

    corrections: list[Correction] = []
    for name, value in best_assignment.items():
        field = getattr(extraction, name, None)
        if field is None or value is None:
            continue
        new_value = f"{value:.2f}"
        if field.value == new_value:
            continue
        corrections.append(
            Correction(
                field=name,
                old_value=field.value,
                new_value=new_value,
                reason=(
                    f"Arithmetic error fell from {baseline_error} to {best_error} with this value"
                ),
                source=Source.RULE,
            )
        )
        field.value = new_value
        field.source = Source.RULE
        # A rule-derived value is consistent but unverified on the page: cap the
        # confidence so it cannot push a document into auto-approval on its own.
        field.confidence = min(field.confidence, 0.80)

    return corrections


def apply_corrections(
    extraction: InvoiceExtraction,
    invoice: NormalizedInvoice,
    candidates: dict[str, list[str]] | None = None,
    config: GstConfig | None = None,
) -> tuple[NormalizedInvoice, list[Correction]]:
    """Run every correction strategy; returns the re-normalized invoice.

    Ordering matters: GSTINs first (cheap and independent), then the words
    check, then the arithmetic search, which benefits from the other two having
    already settled what they can.
    """
    from invoiceiq.postprocess.normalize import normalize

    config = config or get_gst_config()
    corrections = correct_gstins(extraction)
    if corrections:
        invoice = normalize(extraction)

    corrections += correct_total_from_words(extraction, invoice, config)
    if corrections:
        invoice = normalize(extraction)

    corrections += solve_amounts(extraction, invoice, candidates, config)
    if corrections:
        invoice = normalize(extraction)

    return invoice, corrections
