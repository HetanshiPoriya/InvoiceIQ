"""Assign an expense category to line items and to the invoice as a whole.

Spend reports are only useful if the money is grouped by *what was bought*, not
just by who sold it. The ``category`` columns on ``invoices`` and
``line_items`` exist for that; this module is what fills them.

Two signals are used, deliberately in this order:

* **HSN / SAC code.** These are assigned by the GST Council, printed on
  compliant invoices, and mean the same thing across every vendor - so a code
  match is trusted outright. The longest matching prefix wins, which lets a
  specific service code override its whole chapter.
* **Description keywords.** Used when there is no code, when the code is not
  one we know, or when a prefix is claimed by more than one category (9971
  covers both bank charges and insurance, so the text has to break the tie).

Everything is driven by ``configs/categories.yaml``; no category names are
hard-coded here.
"""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache

from invoiceiq.config import get_categories
from invoiceiq.schema import NormalizedInvoice, NormalizedLineItem

ZERO = Decimal("0")


@lru_cache(maxsize=1)
def _keyword_patterns() -> list[tuple[re.Pattern[str], str]]:
    """Compile each keyword to a word-boundary pattern, longest keyword first.

    Longest-first matters: "annual maintenance" should beat "maintenance
    charges" landing in a different category, and matching on word boundaries
    stops "pen" from firing inside "expenditure".
    """
    config = get_categories()
    pairs: list[tuple[str, str]] = []
    for category, keywords in config.keywords.items():
        pairs.extend((keyword, category) for keyword in keywords)
    pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
    return [
        (re.compile(rf"(?<!\w){re.escape(keyword)}(?!\w)", re.IGNORECASE), category)
        for keyword, category in pairs
    ]


def category_from_hsn(code: str | None) -> str | None:
    """Longest HSN/SAC prefix match, or ``None`` if unknown or ambiguous.

    Ambiguous prefixes (claimed by two categories) return ``None`` so the
    caller falls through to the description, which is the only thing that can
    tell bank charges from insurance when both are billed under 9971.
    """
    if not code:
        return None
    digits = re.sub(r"\D", "", code)
    if not digits:
        return None
    prefixes = get_categories().hsn_prefixes
    for length in range(len(digits), 1, -1):
        owners = prefixes.get(digits[:length])
        if owners and len(owners) == 1:
            return owners[0]
    return None


def category_from_text(text: str | None) -> str | None:
    """First keyword hit in the description, longest keyword first."""
    if not text:
        return None
    for pattern, category in _keyword_patterns():
        if pattern.search(text):
            return category
    return None


def categorize_line(item: NormalizedLineItem) -> str:
    """Category for one line: code first, then description, then the default."""
    return (
        category_from_hsn(item.hsn_sac)
        or category_from_text(item.description)
        or get_categories().default
    )


def categorize_invoice(invoice: NormalizedInvoice) -> NormalizedInvoice:
    """Fill in every line's category and the invoice's own, in place.

    The document category is the one holding the largest share of line value,
    because one invoice is usually one kind of purchase and the spend report
    should attribute it to the biggest thing on it. Ties break towards the
    category that appears on more lines, then alphabetically, so the same
    invoice always lands in the same bucket.

    With no usable line items at all, the vendor name is the last resort -
    "Sharma Transport Co" is a freight bill even when the body did not parse.
    """
    config = get_categories()
    by_value: dict[str, Decimal] = defaultdict(lambda: ZERO)
    by_count: dict[str, int] = defaultdict(int)

    for item in invoice.line_items:
        item.category = categorize_line(item)
        if item.category == config.default:
            continue
        by_value[item.category] += item.amount if item.amount and item.amount > ZERO else ZERO
        by_count[item.category] += 1

    if by_count:
        top = max((by_value[name], by_count[name]) for name in by_count)
        # Alphabetical last step so an exact tie is still deterministic.
        invoice.category = sorted(
            name for name in by_count if (by_value[name], by_count[name]) == top
        )[0]
    else:
        invoice.category = category_from_text(invoice.vendor_name) or config.default
    return invoice
