"""Raw strings -> typed values.

Money is always ``Decimal``. Floats cannot represent 0.01 exactly, and an
invoice system that adds up taxes in binary floating point will eventually
disagree with the paper by a paisa - which is precisely the thing validation is
supposed to detect.

Dates are parsed day-first: Indian invoices write 03/04/2026 for 3 April.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation

from invoiceiq.config import get_gst_config
from invoiceiq.schema import (
    ExtractedField,
    InvoiceExtraction,
    NormalizedInvoice,
    NormalizedLineItem,
)

TWO_PLACES = Decimal("0.01")

CURRENCY_NOISE = re.compile(r"(₹|rs\.?|inr|/-|\bonly\b)", re.IGNORECASE)
TRAILING_CR_DR = re.compile(r"\s*(cr|dr)\.?$", re.IGNORECASE)
AMOUNT_CHARS = re.compile(r"[^0-9.,\-+()oOlI]")
GSTIN_PATTERN = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")

# OCR confusions that matter inside numbers. Applied only where the character
# class is already known to be numeric.
DIGIT_FIXES = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1"})

MONTHS = (
    "jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|april|"
    "june|july|august|september|october|november|december"
)
DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(\d{1,2})[./\-](\d{1,2})[./\-](\d{2,4})\b"),
    re.compile(rf"\b(\d{{1,2}})[\s./\-]*({MONTHS})[\s./\-,]*(\d{{2,4}})\b", re.IGNORECASE),
    re.compile(rf"\b({MONTHS})[\s./\-]*(\d{{1,2}})[\s./\-,]*(\d{{2,4}})\b", re.IGNORECASE),
    re.compile(r"\b(\d{4})[./\-](\d{1,2})[./\-](\d{1,2})\b"),
)


def parse_amount(raw: str | None) -> Decimal | None:
    """Parse an invoice amount.

    Handles Indian digit grouping ("1,23,456.50"), currency noise
    ("Rs.3304/-", "₹ 3,304.00"), bracketed negatives and the O/0 confusion.
    """
    if raw is None:
        return None
    text = CURRENCY_NOISE.sub("", str(raw)).strip()
    text = TRAILING_CR_DR.sub("", text)
    stripped = text.strip()
    negative = (
        (stripped.startswith("(") and stripped.endswith(")"))
        or stripped.startswith("-")
        # Trailing minus is the accounting convention for a credit, and several
        # Indian billing packages print round-off and discounts that way.
        or stripped.endswith("-")
    )
    text = AMOUNT_CHARS.sub("", text).translate(DIGIT_FIXES)
    text = text.replace("(", "").replace(")", "").replace("+", "").replace("-", "")
    if not text:
        return None

    # Indian grouping (1,23,456.50) and Western grouping (123,456.50) both leave
    # the decimal point intact, so the commas can simply go. The one exception
    # is a comma used as the decimal mark (3304,00), recognisable because there
    # is no dot and the final group is exactly two digits.
    if "." not in text and re.fullmatch(r"\d+,\d{2}", text):
        text = text.replace(",", ".")
    else:
        text = text.replace(",", "")

    if text.count(".") > 1:  # "3.304.00" - a thousands dot
        head, _, tail = text.rpartition(".")
        text = head.replace(".", "") + "." + tail
    if not re.fullmatch(r"\d*\.?\d*", text) or text in {"", "."}:
        return None

    try:
        value = Decimal(text).quantize(TWO_PLACES)
    except InvalidOperation:
        return None
    return -value if negative else value


def parse_quantity(raw: str | None) -> Decimal | None:
    """Quantities keep three decimals (0.500 kg) and may carry a unit suffix."""
    if raw is None:
        return None
    text = re.sub(r"[A-Za-z%]+\.?$", "", str(raw).strip()).strip()
    value = parse_amount(text)
    return value.quantize(Decimal("0.001")) if value is not None else None


def parse_rate(raw: str | None) -> Decimal | None:
    """Tax rate as a percentage: "18%", "18.00", "9 + 9" -> 18."""
    if raw is None:
        return None
    text = str(raw).replace("%", " ").strip()
    parts = [p for p in re.split(r"[+/]", text) if p.strip()]
    if len(parts) > 1:
        values = [parse_amount(p) for p in parts]
        present = [v for v in values if v is not None]
        if len(present) == len(values):
            return sum(present, Decimal("0"))
    return parse_amount(text)


def parse_invoice_date(raw: str | None, dayfirst: bool = True) -> date | None:
    """Parse an invoice date, day-first by default (Indian convention)."""
    if not raw:
        return None
    text = str(raw).strip()
    for pattern in DATE_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        try:
            from dateutil import parser as dparser

            parsed = dparser.parse(match.group(0), dayfirst=dayfirst, fuzzy=True)
        except (ValueError, OverflowError, ImportError):
            continue
        return parsed.date()
    try:
        from dateutil import parser as dparser

        return dparser.parse(text, dayfirst=dayfirst, fuzzy=True).date()
    except Exception:
        return None


def normalize_gstin(raw: str | None) -> str | None:
    """Clean a GSTIN and repair position-specific OCR confusions.

    The format is rigid - 2 digits, 5 letters, 4 digits, 1 letter, 1
    alphanumeric, a literal 'Z', 1 check character - so a character read as "O"
    where a digit belongs is certainly a zero, and vice versa. Fixing those
    before the checksum runs turns many "invalid GSTIN" errors into clean reads.
    """
    if not raw:
        return None
    text = re.sub(r"[^A-Za-z0-9]", "", str(raw)).upper()
    if len(text) != 15:
        return text or None

    to_digit = {
        "O": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "L": "1",
        "S": "5",
        "B": "8",
        "Z": "2",
        "G": "6",
    }
    to_alpha = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G"}
    digit_positions = {0, 1, 7, 8, 9, 10}
    alpha_positions = {2, 3, 4, 5, 6, 11}

    chars = list(text)
    for i, ch in enumerate(chars):
        if i in digit_positions and ch.isalpha():
            chars[i] = to_digit.get(ch, ch)
        elif i in alpha_positions and ch.isdigit():
            chars[i] = to_alpha.get(ch, ch)
    if chars[13] != "Z":
        chars[13] = "Z"  # position 14 is a literal Z in every GSTIN
    return "".join(chars)


def looks_like_gstin(text: str) -> bool:
    return bool(GSTIN_PATTERN.match(re.sub(r"[^A-Z0-9]", "", text.upper())))


def normalize_text(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = " ".join(str(raw).split())
    return text or None


def state_code_of(gstin: str | None) -> str | None:
    return gstin[:2] if gstin and len(gstin) >= 2 and gstin[:2].isdigit() else None


def state_of_gstin(gstin: str | None) -> str | None:
    """State name for a GSTIN's leading state code."""
    return get_gst_config().state_name(state_code_of(gstin))


def _value(field: ExtractedField | None) -> str | None:
    return field.value if field is not None else None


def normalize(extraction: InvoiceExtraction) -> NormalizedInvoice:
    """Project raw extraction onto typed values."""
    items = [
        NormalizedLineItem(
            position=i,
            description=normalize_text(_value(item.description)),
            hsn_sac=(
                re.sub(r"\D", "", _value(item.hsn_sac) or "") or None
                if item.hsn_sac is not None
                else None
            ),
            quantity=parse_quantity(_value(item.quantity)),
            unit_price=parse_amount(_value(item.unit_price)),
            tax_rate=parse_rate(_value(item.tax_rate)),
            amount=parse_amount(_value(item.amount)),
        )
        for i, item in enumerate(extraction.line_items)
        if not item.is_empty
    ]

    return NormalizedInvoice(
        vendor_name=normalize_text(_value(extraction.vendor_name)),
        vendor_gstin=normalize_gstin(_value(extraction.vendor_gstin)),
        vendor_address=normalize_text(_value(extraction.vendor_address)),
        buyer_name=normalize_text(_value(extraction.buyer_name)),
        buyer_gstin=normalize_gstin(_value(extraction.buyer_gstin)),
        invoice_number=normalize_text(_value(extraction.invoice_number)),
        invoice_date=parse_invoice_date(_value(extraction.invoice_date)),
        due_date=parse_invoice_date(_value(extraction.due_date)),
        place_of_supply=normalize_text(_value(extraction.place_of_supply)),
        line_items=items,
        subtotal=parse_amount(_value(extraction.subtotal)),
        discount=parse_amount(_value(extraction.discount)),
        cgst=parse_amount(_value(extraction.cgst)),
        sgst=parse_amount(_value(extraction.sgst)),
        igst=parse_amount(_value(extraction.igst)),
        cess=parse_amount(_value(extraction.cess)),
        round_off=parse_amount(_value(extraction.round_off)),
        total=parse_amount(_value(extraction.total)),
        amount_in_words=normalize_text(_value(extraction.amount_in_words)),
        currency=extraction.currency,
    )
