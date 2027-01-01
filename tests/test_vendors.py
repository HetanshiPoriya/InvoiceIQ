"""Vendor memory: learn from accepted invoices, fill gaps, never overwrite."""

from __future__ import annotations

import pytest

from invoiceiq.schema import (
    ExtractedField,
    InvoiceExtraction,
    InvoiceResult,
    NormalizedInvoice,
    Source,
    Status,
)
from invoiceiq.vendors import (
    apply_vendor_memory,
    build_profiles,
    match_profile,
    normalize_name,
)

GSTIN = "27AAPFU0939F1ZV"


def records(count: int = 3, **overrides):
    base = {
        "vendor_gstin": GSTIN,
        "vendor_name": "Shree Ganesh Traders",
        "vendor_address": "12 MG Road, Pune",
        "place_of_supply": "Maharashtra (27)",
        "invoice_number": "SGT/2026/0142",
        "category": "Office Supplies",
    }
    return [{**base, **overrides} for _ in range(count)]


def make_result(**normalized) -> InvoiceResult:
    return InvoiceResult(
        document_id="doc-1",
        extraction=InvoiceExtraction(),
        normalized=NormalizedInvoice(**normalized),
        issues=[],
        corrections=[],
        overall_confidence=0.4,
        status=Status.NEEDS_REVIEW,
        engine="rules",
        pages=1,
        processing_ms=1,
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Shree Ganesh Traders Pvt. Ltd.", "shree ganesh traders"),
        ("SHREE GANESH TRADERS PVT LTD", "shree ganesh traders"),
        ("Acme Enterprises", "acme"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_name(raw, expected):
    assert normalize_name(raw) == expected


def test_profiles_are_keyed_by_gstin():
    profiles = build_profiles(records())
    assert list(profiles) == [GSTIN]
    assert profiles[GSTIN].documents == 3
    assert profiles[GSTIN].category == "Office Supplies"


def test_rows_without_a_gstin_are_not_merged_by_name():
    """Two suppliers with similar names must never be combined."""
    assert build_profiles(records(2, vendor_gstin=None)) == {}


def test_invoice_number_series_is_learned():
    rows = records(1) + records(1, invoice_number="SGT/2026/0131")
    assert build_profiles(rows)[GSTIN].number_prefix == "SGT/2026/01"


def test_a_single_invoice_is_not_a_series():
    assert build_profiles(records(1))[GSTIN].number_prefix is None


def test_match_by_gstin_then_by_fuzzy_name():
    profiles = build_profiles(records())
    assert match_profile(profiles, GSTIN, None).gstin == GSTIN
    assert match_profile(profiles, None, "SHREE GANESH TRADERS PVT LTD").gstin == GSTIN
    assert match_profile(profiles, None, "Tata Motors Limited") is None
    assert match_profile(profiles, None, None) is None


def test_memory_recovers_a_lost_vendor_gstin():
    """The case that matters most: no GSTIN means no input tax credit."""
    result = make_result(vendor_name="Shree Ganesh Traders")
    applied = apply_vendor_memory(result, build_profiles(records()))

    assert result.normalized.vendor_gstin == GSTIN
    assert result.extraction.vendor_gstin.source is Source.RULE
    assert {c.field for c in applied} >= {"vendor_gstin", "vendor_address"}
    assert all("vendor memory" in c.reason for c in applied)
    assert result.corrections == applied


def test_memory_never_overwrites_a_confident_read():
    """Vendors move and rename: what is printed on the page wins."""
    result = make_result(vendor_name="Shree Ganesh Traders", vendor_address="99 New Street, Nashik")
    result.extraction.set_field(
        "vendor_address",
        ExtractedField(value="99 New Street, Nashik", confidence=0.95, source=Source.MODEL),
    )
    apply_vendor_memory(result, build_profiles(records()))
    assert result.normalized.vendor_address == "99 New Street, Nashik"


def test_memory_replaces_a_low_confidence_read():
    result = make_result(vendor_name="Shree Ganesh Traders", vendor_address="1Z MG Rd")
    result.extraction.set_field(
        "vendor_address", ExtractedField(value="1Z MG Rd", confidence=0.31, source=Source.MODEL)
    )
    apply_vendor_memory(result, build_profiles(records()))
    assert result.normalized.vendor_address == "12 MG Road, Pune"


def test_unknown_vendor_changes_nothing():
    result = make_result(vendor_name="Completely Different Supplier")
    assert apply_vendor_memory(result, build_profiles(records())) == []
    assert result.normalized.vendor_gstin is None


def test_memory_never_touches_invoice_specific_fields():
    """A remembered invoice number or amount would simply be wrong."""
    result = make_result(vendor_name="Shree Ganesh Traders")
    applied = apply_vendor_memory(result, build_profiles(records()))
    touched = {c.field for c in applied}
    assert not touched & {"invoice_number", "invoice_date", "total", "subtotal", "cgst"}


def test_only_accepted_documents_teach(api_client, sample_pdf):
    """An unreviewed extraction must not become vendor memory."""
    upload = api_client.post(
        "/documents", files={"files": ("inv.pdf", sample_pdf.read_bytes(), "application/pdf")}
    )
    document_id = upload.json()["documents"][0]["id"]

    assert api_client.get("/vendors").json() == []

    api_client.put(f"/documents/{document_id}/review", json={"corrections": {}, "approve": True})
    learned = api_client.get("/vendors").json()
    assert len(learned) == 1
    assert learned[0]["gstin"] == GSTIN
    assert learned[0]["documents"] == 1


def test_a_later_invoice_recovers_the_gstin_from_memory(api_client, sample_pdf, tmp_path):
    """The headline claim, end to end: approve one invoice, then upload a later
    one from the same vendor whose GSTIN line did not survive the scan."""
    from pdf_builder import write_invoice_without_vendor_gstin

    first = api_client.post(
        "/documents", files={"files": ("first.pdf", sample_pdf.read_bytes(), "application/pdf")}
    ).json()["documents"][0]["id"]
    api_client.put(f"/documents/{first}/review", json={"corrections": {}, "approve": True})

    damaged = write_invoice_without_vendor_gstin(tmp_path / "second.pdf")
    second = api_client.post(
        "/documents", files={"files": ("second.pdf", damaged.read_bytes(), "application/pdf")}
    ).json()["documents"][0]["id"]

    result = api_client.get(f"/documents/{second}").json()
    assert result["normalized"]["vendor_gstin"] == GSTIN

    reasons = [c["reason"] for c in result["corrections"] if c["field"] == "vendor_gstin"]
    assert reasons and "vendor memory" in reasons[0]
    assert result["extraction"]["vendor_gstin"]["source"] == "rule"


def test_memory_does_not_invent_a_gstin_for_an_unseen_vendor(api_client, tmp_path):
    """With nothing approved, the same damaged invoice must stay incomplete."""
    from pdf_builder import write_invoice_without_vendor_gstin

    damaged = write_invoice_without_vendor_gstin(tmp_path / "second.pdf")
    document_id = api_client.post(
        "/documents", files={"files": ("second.pdf", damaged.read_bytes(), "application/pdf")}
    ).json()["documents"][0]["id"]

    result = api_client.get(f"/documents/{document_id}").json()
    assert result["normalized"]["vendor_gstin"] is None
