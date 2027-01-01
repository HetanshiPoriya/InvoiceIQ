"""GST-specific rules: tax type, rates, tax amounts, dates, required fields.

The rule that matters most is the tax type. CGST + SGST is charged when the
supplier and the place of supply are in the same state, IGST when they differ -
and getting it wrong is not a rounding error, it is a compliance problem: input
tax credit claimed under the wrong head has to be reversed. The supplier's
state is the first two digits of their GSTIN, so this is checkable offline.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from invoiceiq.config import GstConfig, get_gst_config
from invoiceiq.schema import NormalizedInvoice, Severity, ValidationIssue
from invoiceiq.validation.gstin import state_code, state_name, validate_gstin

ZERO = Decimal("0")
REQUIRED_FIELDS = ("vendor_gstin", "invoice_number", "invoice_date", "total")


def check_required_fields(invoice: NormalizedInvoice) -> list[ValidationIssue]:
    missing = [name for name in REQUIRED_FIELDS if getattr(invoice, name) in (None, "")]
    if not missing:
        return []
    return [
        ValidationIssue(
            rule="REQUIRED_FIELDS_MISSING",
            severity=Severity.ERROR,
            message=f"Not extracted: {', '.join(missing)}",
            fields=missing,
        )
    ]


def check_gstins(invoice: NormalizedInvoice) -> list[ValidationIssue]:
    """Format, state code and checksum, for both parties."""
    issues: list[ValidationIssue] = []
    for field_name, label in (("vendor_gstin", "Vendor"), ("buyer_gstin", "Buyer")):
        value = getattr(invoice, field_name)
        if not value:
            continue
        for code in validate_gstin(value):
            issues.append(
                ValidationIssue(
                    rule=code,
                    severity=Severity.ERROR,
                    message=f"{label} GSTIN {value!r} failed {code.replace('_', ' ').lower()}",
                    fields=[field_name],
                )
            )
    return issues


def _place_of_supply_code(invoice: NormalizedInvoice) -> str | None:
    """State code for the place of supply, from the text or the buyer's GSTIN."""
    config = get_gst_config()
    text = (invoice.place_of_supply or "").strip()
    if text:
        head = text.split("-")[0].strip()
        if head[:2].isdigit() and head[:2] in config.state_codes:
            return head[:2]
        lowered = text.lower()
        for code, name in config.state_codes.items():
            if name.lower() in lowered or lowered in name.lower():
                return code
    return state_code(invoice.buyer_gstin)


def check_tax_type(
    invoice: NormalizedInvoice, config: GstConfig | None = None
) -> list[ValidationIssue]:
    """Same state -> CGST + SGST with IGST zero; different states -> IGST only."""
    config = config or get_gst_config()
    issues: list[ValidationIssue] = []

    cgst, sgst, igst = (
        invoice.cgst or ZERO,
        invoice.sgst or ZERO,
        invoice.igst or ZERO,
    )
    if cgst == ZERO and sgst == ZERO and igst == ZERO:
        return issues  # an exempt or nil-rated invoice; nothing to cross-check

    if cgst > ZERO and sgst > ZERO and abs(cgst - sgst) > config.tol("cgst_sgst_split", "0.01"):
        issues.append(
            ValidationIssue(
                rule="CGST_SGST_UNEQUAL",
                severity=Severity.ERROR,
                message=f"CGST {cgst} does not equal SGST {sgst}; the split must be half each",
                fields=["cgst", "sgst"],
            )
        )

    if igst > ZERO and (cgst > ZERO or sgst > ZERO):
        issues.append(
            ValidationIssue(
                rule="TAX_TYPE_MIXED",
                severity=Severity.ERROR,
                message="Both IGST and CGST/SGST are charged; an invoice carries one or the other",
                fields=["cgst", "sgst", "igst"],
            )
        )

    vendor_state = state_code(invoice.vendor_gstin)
    supply_state = _place_of_supply_code(invoice)
    if not vendor_state or not supply_state:
        return issues  # cannot tell which head applies

    same_state = vendor_state == supply_state
    vendor_label = state_name(invoice.vendor_gstin) or vendor_state
    supply_label = config.state_name(supply_state) or supply_state

    if same_state and igst > ZERO:
        issues.append(
            ValidationIssue(
                rule="TAX_TYPE_SHOULD_BE_CGST_SGST",
                severity=Severity.ERROR,
                message=(
                    f"Supplier and place of supply are both {vendor_label}, so the invoice "
                    f"should charge CGST + SGST, not IGST of {igst}"
                ),
                fields=["igst", "cgst", "sgst", "place_of_supply"],
            )
        )
    elif not same_state and (cgst > ZERO or sgst > ZERO):
        issues.append(
            ValidationIssue(
                rule="TAX_TYPE_SHOULD_BE_IGST",
                severity=Severity.ERROR,
                message=(
                    f"Supply runs from {vendor_label} to {supply_label}, so the invoice "
                    "should charge IGST, not CGST + SGST"
                ),
                fields=["cgst", "sgst", "igst", "place_of_supply"],
            )
        )
    return issues


def check_tax_rates(
    invoice: NormalizedInvoice, config: GstConfig | None = None
) -> list[ValidationIssue]:
    """Every per-line rate must be one of the configured slabs."""
    config = config or get_gst_config()
    issues: list[ValidationIssue] = []
    for item in invoice.line_items:
        if item.tax_rate is None:
            continue
        if item.tax_rate not in config.rates:
            issues.append(
                ValidationIssue(
                    rule="TAX_RATE_INVALID",
                    severity=Severity.WARNING,
                    message=(
                        f"Row {item.position + 1}: rate {item.tax_rate}% is not a configured "
                        f"GST slab ({', '.join(str(r) for r in config.rates)})"
                    ),
                    fields=[f"line_items.{item.position}.tax_rate"],
                )
            )
    return issues


def check_tax_amount(
    invoice: NormalizedInvoice, config: GstConfig | None = None
) -> list[ValidationIssue]:
    """Total tax should equal the taxable value times the effective rate.

    The effective rate is taken from the line items where they carry one; with
    a single rate across the invoice this is a tight check, and with mixed
    rates it is skipped rather than guessed.
    """
    config = config or get_gst_config()
    # The taxable value is the subtotal *after* any discount shown on the
    # invoice: a trade discount reduces the value on which GST is charged, so
    # comparing the tax against the gross subtotal flags every discounted
    # invoice as wrong.
    if invoice.subtotal is None:
        return []
    taxable = invoice.subtotal - (invoice.discount or ZERO)
    if taxable <= ZERO:
        return []

    rates = {i.tax_rate for i in invoice.line_items if i.tax_rate is not None}
    if len(rates) != 1:
        return []  # mixed or unknown rates: not checkable this way
    rate = rates.pop()

    expected = (taxable * rate / Decimal("100")).quantize(Decimal("0.01"))
    actual = invoice.tax_total
    difference = abs(expected - actual)
    if difference > config.tol("tax_amount"):
        return [
            ValidationIssue(
                rule="TAX_AMOUNT_MISMATCH",
                severity=Severity.ERROR,
                message=(
                    f"{rate}% of the taxable value {taxable} is {expected}, but the "
                    f"invoice charges {actual} in tax (off by {difference})"
                ),
                fields=["cgst", "sgst", "igst", "subtotal", "discount"],
            )
        ]
    return []


def check_dates(
    invoice: NormalizedInvoice, config: GstConfig | None = None, today: date | None = None
) -> list[ValidationIssue]:
    """The invoice date must not be in the future or implausibly old."""
    config = config or get_gst_config()
    if invoice.invoice_date is None:
        return []
    today = today or date.today()
    issues: list[ValidationIssue] = []

    if invoice.invoice_date > today + timedelta(days=config.allow_future_days):
        issues.append(
            ValidationIssue(
                rule="DATE_IN_FUTURE",
                severity=Severity.WARNING,
                message=f"Invoice date {invoice.invoice_date} is in the future",
                fields=["invoice_date"],
            )
        )
    elif (today - invoice.invoice_date).days > config.max_age_days:
        issues.append(
            ValidationIssue(
                rule="DATE_TOO_OLD",
                severity=Severity.WARNING,
                message=(
                    f"Invoice date {invoice.invoice_date} is more than "
                    f"{config.max_age_days // 365} years old"
                ),
                fields=["invoice_date"],
            )
        )

    if invoice.due_date and invoice.due_date < invoice.invoice_date:
        issues.append(
            ValidationIssue(
                rule="DUE_DATE_BEFORE_INVOICE_DATE",
                severity=Severity.WARNING,
                message=f"Due date {invoice.due_date} precedes the invoice date",
                fields=["due_date", "invoice_date"],
            )
        )
    return issues


def check_state_consistency(invoice: NormalizedInvoice) -> list[ValidationIssue]:
    """Flag a place of supply that contradicts the buyer's GSTIN state."""
    buyer_state = state_code(invoice.buyer_gstin)
    text = (invoice.place_of_supply or "").strip()
    if not buyer_state or not text:
        return []
    declared = _place_of_supply_code(invoice)
    if declared and declared != buyer_state:
        config = get_gst_config()
        return [
            ValidationIssue(
                rule="PLACE_OF_SUPPLY_INCONSISTENT",
                severity=Severity.WARNING,
                message=(
                    f"Place of supply reads {config.state_name(declared) or declared}, but the "
                    f"buyer's GSTIN is registered in "
                    f"{config.state_name(buyer_state) or buyer_state}"
                ),
                fields=["place_of_supply", "buyer_gstin"],
            )
        ]
    return []
