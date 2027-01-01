"""Vendor memory: reuse what past invoices taught us about a supplier.

The same vendor sends the same template every month, so the second invoice
from a supplier should be easier than the first. This module turns accepted
documents into a small profile per vendor - canonical name, address, place of
supply, invoice-number prefix, usual expense category - and uses it to fill
fields the extractor missed or read with low confidence.

Two rules keep this from doing harm:

* **Only accepted documents teach.** Profiles are built from ``APPROVED`` and
  ``AUTO_APPROVED`` invoices only, so one bad read cannot poison every later
  invoice from that vendor.
* **Memory never overwrites a confident read.** It fills blanks and replaces
  values below the field-review threshold. What is actually on the page always
  wins over what we remember, because vendors do move and rename.

Every change is recorded as a :class:`~invoiceiq.schema.Correction` with
``source=rule``, so the review UI shows it as "filled from vendor history"
rather than pretending the model read it.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from invoiceiq.config import get_settings
from invoiceiq.schema import Correction, ExtractedField, InvoiceResult, Source

# Fields vendor memory is allowed to touch. Deliberately excludes everything
# invoice-specific - numbers, dates and every amount - because those differ on
# every document and a remembered value would be simply wrong.
REMEMBERED_FIELDS = ("vendor_name", "vendor_address", "place_of_supply")

# Name matching has to survive "Shree Ganesh Traders Pvt. Ltd." vs
# "SHREE GANESH TRADERS PVT LTD", so suffixes and punctuation are dropped
# before comparing.
_SUFFIXES = (
    "private limited",
    "pvt ltd",
    "pvt. ltd.",
    "pvt limited",
    "private ltd",
    "limited",
    "ltd",
    "llp",
    "inc",
    "co",
    "company",
    "and sons",
    "& sons",
    "enterprises",
    "enterprise",
)
MIN_NAME_SCORE = 88.0  # rapidfuzz token_sort_ratio; below this, treat as a different vendor


@dataclass
class VendorProfile:
    """What past accepted invoices say about one vendor."""

    gstin: str | None = None
    name: str | None = None
    address: str | None = None
    place_of_supply: str | None = None
    number_prefix: str | None = None
    category: str | None = None
    documents: int = 0
    names_seen: tuple[str, ...] = field(default_factory=tuple)

    def value_for(self, name: str) -> str | None:
        return {
            "vendor_name": self.name,
            "vendor_address": self.address,
            "place_of_supply": self.place_of_supply,
        }.get(name)


def normalize_name(name: str | None) -> str:
    """Lower-case, strip punctuation and drop company-form suffixes."""
    if not name:
        return ""
    text = re.sub(r"[^\w\s&]", " ", name.lower())
    text = re.sub(r"\s+", " ", text).strip()
    for suffix in _SUFFIXES:
        if text.endswith(" " + suffix):
            text = text[: -len(suffix) - 1].strip()
    return text


def _most_common(values: list[str | None]) -> str | None:
    """Most frequent non-empty value; ties go to the most recent.

    ``values`` arrives newest-first, and ``Counter.most_common`` is stable for
    equal counts, so a vendor seen once at each of two addresses resolves to
    the newer one.
    """
    present = [v for v in values if v]
    if not present:
        return None
    return Counter(present).most_common(1)[0][0]


def _common_prefix(numbers: list[str | None]) -> str | None:
    """The shared leading run of an invoice-number series, e.g. ``SGT/2026/``.

    Used as a weak signal only: a new invoice whose number does not start with
    the remembered prefix is worth a human glance, but plenty of vendors
    legitimately change series at a financial year boundary.
    """
    present = [n for n in numbers if n]
    if len(present) < 2:
        return None
    prefix = present[0]
    for number in present[1:]:
        while prefix and not number.startswith(prefix):
            prefix = prefix[:-1]
        if not prefix:
            return None
    # A single character is noise, not a series.
    return prefix if len(prefix) >= 2 else None


def build_profiles(records: list[dict[str, Any]]) -> dict[str, VendorProfile]:
    """Group accepted-invoice rows into one profile per vendor GSTIN.

    Keyed by GSTIN because that is the only vendor identifier that is unique by
    law; rows without one are skipped rather than merged by name, which would
    silently combine two suppliers with similar names.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        gstin = (row.get("vendor_gstin") or "").strip().upper()
        if gstin:
            grouped.setdefault(gstin, []).append(row)

    profiles: dict[str, VendorProfile] = {}
    for gstin, rows in grouped.items():
        names = [r.get("vendor_name") for r in rows]
        profiles[gstin] = VendorProfile(
            gstin=gstin,
            name=_most_common(names),
            address=_most_common([r.get("vendor_address") for r in rows]),
            place_of_supply=_most_common([r.get("place_of_supply") for r in rows]),
            number_prefix=_common_prefix([r.get("invoice_number") for r in rows]),
            category=_most_common([r.get("category") for r in rows]),
            documents=len(rows),
            names_seen=tuple({n for n in names if n}),
        )
    return profiles


def match_profile(
    profiles: dict[str, VendorProfile],
    gstin: str | None,
    name: str | None,
) -> VendorProfile | None:
    """Find the vendor: by GSTIN if we have one, otherwise by fuzzy name.

    GSTIN is exact and authoritative. Falling back to the name lets memory
    recover the GSTIN itself when OCR lost it, which is the case that matters
    most - a missing vendor GSTIN blocks the whole input-tax-credit claim.
    """
    if gstin:
        hit = profiles.get(gstin.strip().upper())
        if hit is not None:
            return hit
    if not name:
        return None

    target = normalize_name(name)
    if not target:
        return None

    try:
        from rapidfuzz import fuzz
    except ModuleNotFoundError:  # pragma: no cover - rapidfuzz is a core dependency
        return next(
            (
                p
                for p in profiles.values()
                if any(normalize_name(n) == target for n in p.names_seen)
            ),
            None,
        )

    best, best_score = None, 0.0
    for profile in profiles.values():
        for seen in profile.names_seen:
            score = fuzz.token_sort_ratio(target, normalize_name(seen))
            if score > best_score:
                best, best_score = profile, score
    return best if best_score >= MIN_NAME_SCORE else None


def apply_vendor_memory(
    result: InvoiceResult,
    profiles: dict[str, VendorProfile],
) -> list[Correction]:
    """Fill gaps in ``result`` from vendor history. Mutates ``result``.

    Returns the corrections applied, which are also appended to
    ``result.corrections`` so the review UI can show where each value came
    from. A confident extraction is never overwritten.
    """
    extraction, invoice = result.extraction, result.normalized
    profile = match_profile(profiles, invoice.vendor_gstin, invoice.vendor_name)
    if profile is None or profile.documents == 0:
        return []

    threshold = get_settings().thresholds.field_review
    applied: list[Correction] = []

    def remember(name: str, value: str, reason: str) -> None:
        before = extraction.field(name)
        extraction.set_field(
            name,
            ExtractedField(
                value=value,
                confidence=max(float(before.confidence if before else 0.0), threshold),
                source=Source.RULE,
                page=before.page if before else 0,
                bbox=before.bbox if before else None,
            ),
        )
        setattr(invoice, name, value)
        correction = Correction(
            field=name,
            old_value=(before.value if before and before.present else None),
            new_value=value,
            reason=f"vendor memory: {reason}",
            source=Source.RULE,
        )
        applied.append(correction)
        result.corrections.append(correction)

    # The GSTIN is the valuable one: without it there is no input tax credit.
    if not invoice.vendor_gstin and profile.gstin:
        remember(
            "vendor_gstin",
            profile.gstin,
            f"{profile.name or 'this vendor'} has used this GSTIN on "
            f"{profile.documents} accepted invoice(s)",
        )

    for name in REMEMBERED_FIELDS:
        known = profile.value_for(name)
        if not known:
            continue
        current = extraction.field(name)
        confident = current is not None and current.present and current.confidence >= threshold
        if confident:
            continue  # what is printed on the page wins
        remember(name, known, f"filled from {profile.documents} accepted invoice(s)")

    return applied
