"""Storage safety, deletion, and the second layer of duplicate detection."""

from __future__ import annotations

import pytest

from invoiceiq.db import init_db, repo, session_scope
from invoiceiq.schema import Status
from invoiceiq.storage import LocalStorage


def test_storage_rejects_a_path_traversal_id(tmp_path):
    """Document ids reach storage from user input; only plain ids are allowed."""
    storage = LocalStorage(tmp_path)

    for bad_id in ("../escape", "a/b", "..", "with space", ""):
        with pytest.raises(ValueError, match="unsafe document id"):
            storage.save(bad_id, b"%PDF-")


def test_storage_round_trip(tmp_path):
    storage = LocalStorage(tmp_path)
    storage.save("doc-1", b"%PDF-payload", suffix=".pdf")

    assert storage.exists("doc-1")
    assert storage.path("doc-1").read_bytes() == b"%PDF-payload"
    assert storage.usage_bytes() == len(b"%PDF-payload")


def test_delete_removes_the_source_and_every_page_image(tmp_path):
    from PIL import Image

    storage = LocalStorage(tmp_path)
    storage.save("doc-1", b"%PDF-payload", suffix=".pdf")
    storage.save_page_image("doc-1", 0, Image.new("RGB", (10, 10)))
    storage.save_page_image("doc-1", 1, Image.new("RGB", (10, 10)))

    storage.delete("doc-1")

    assert not storage.exists("doc-1")
    with pytest.raises(FileNotFoundError):
        storage.page_image_path("doc-1", 0)
    assert storage.usage_bytes() == 0


def test_missing_document_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalStorage(tmp_path).path("doc-404")


def test_duplicate_detected_by_vendor_gstin_and_invoice_number(isolated_env):
    """A re-scan is a different file but the same invoice."""
    init_db()
    with session_scope() as session:
        document = repo.create_document(session, filename="a.pdf", sha256="a" * 64)
        invoice = repo.models.Invoice(
            document_id=document.id,
            vendor_gstin="27AAPFU0939F1ZV",
            invoice_number="SGT/2026/0142",
        )
        session.add(invoice)

    with session_scope() as session:
        found = repo.find_duplicate_invoice(session, "27AAPFU0939F1ZV", "SGT/2026/0142")
        assert found is not None

        assert repo.find_duplicate_invoice(session, "27AAPFU0939F1ZV", "SGT/2026/0199") is None
        assert repo.find_duplicate_invoice(session, None, "SGT/2026/0142") is None


def test_duplicate_detected_by_file_hash(isolated_env):
    init_db()
    with session_scope() as session:
        repo.create_document(session, filename="a.pdf", sha256="b" * 64)

    with session_scope() as session:
        assert repo.find_by_hash(session, "b" * 64) is not None
        assert repo.find_by_hash(session, "c" * 64) is None


def test_review_records_each_correction_as_training_data(isolated_env):
    init_db()
    with session_scope() as session:
        document = repo.create_document(session, filename="a.pdf", sha256="d" * 64)
        session.add(repo.models.Invoice(document_id=document.id, vendor_name="Shre Ganesh Traders"))
        document_id = document.id

    with session_scope() as session:
        repo.save_review(
            session, document_id, {"vendor_name": "Shree Ganesh Traders"}, "tester", True
        )

    with session_scope() as session:
        reviews = list(repo.review_corrections(session))
        assert len(reviews) == 1
        assert reviews[0].old_value == "Shre Ganesh Traders"
        assert reviews[0].new_value == "Shree Ganesh Traders"
        assert reviews[0].was_wrong is True
        assert repo.get_document(session, document_id).status == str(Status.APPROVED)


def test_review_coerces_edited_strings_to_column_types(isolated_env):
    """The form posts strings; the database needs Decimal and date."""
    from datetime import date
    from decimal import Decimal

    init_db()
    with session_scope() as session:
        document = repo.create_document(session, filename="a.pdf", sha256="e" * 64)
        session.add(repo.models.Invoice(document_id=document.id))
        document_id = document.id

    with session_scope() as session:
        repo.save_review(
            session, document_id, {"total": "Rs 3,304.00", "invoice_date": "14-12-2026"}
        )

    with session_scope() as session:
        invoice = repo.get_document(session, document_id).invoice
        assert invoice.total == Decimal("3304.00")
        assert invoice.invoice_date == date(2026, 12, 14)


def test_an_unchanged_field_is_not_recorded_as_a_correction(isolated_env):
    init_db()
    with session_scope() as session:
        document = repo.create_document(session, filename="a.pdf", sha256="f" * 64)
        session.add(repo.models.Invoice(document_id=document.id, vendor_name="Acme"))
        document_id = document.id

    with session_scope() as session:
        repo.save_review(session, document_id, {"vendor_name": "Acme"})

    with session_scope() as session:
        assert list(repo.review_corrections(session)) == []


def test_automatic_corrections_survive_the_round_trip(isolated_env, broken_pdf):
    """A reviewer opening a stored document must be able to see that the total
    was recovered from the amount in words rather than read off the page."""
    from invoiceiq.db import init_db, repo, session_scope
    from invoiceiq.pipeline import process_document

    init_db()
    result = process_document(broken_pdf, document_id="doc-corrections")
    assert result.corrections, "the broken fixture should trigger the solver"

    with session_scope() as session:
        repo.create_document(
            session,
            document_id="doc-corrections",
            filename="broken.pdf",
            sha256="f" * 64,
            mime_type="application/pdf",
            size_bytes=1,
        )
        repo.save_result(session, result)

    with session_scope() as session:
        reloaded = repo.to_result(repo.get_document(session, "doc-corrections"))

    assert [c.field for c in reloaded.corrections] == [c.field for c in result.corrections]
    assert [c.new_value for c in reloaded.corrections] == [c.new_value for c in result.corrections]
    assert all(c.reason for c in reloaded.corrections)


def test_every_persisted_invoice_column_is_replayed(isolated_env, sample_pdf):
    """persist_result and to_result must agree on the field list.

    They were two hand-maintained tuples, and they had already drifted:
    ``currency`` was written to its column but missing from the replay, so a
    stored invoice came back carrying the "INR" default rather than the value
    that was read. Nothing sets a non-INR currency yet, which is the only
    reason it never showed up. Asserting against the column list means the next
    field added to one side cannot quietly skip the other.
    """
    from invoiceiq.db import models
    from invoiceiq.db.repo import REPLAYED_INVOICE_FIELDS
    from invoiceiq.schema import NormalizedInvoice

    columns = set(models.Invoice.__table__.columns.keys())
    schema_fields = set(NormalizedInvoice.model_fields)

    # Every field the schema and the table share must be in the round-trip list.
    shared = columns & schema_fields
    missing = shared - set(REPLAYED_INVOICE_FIELDS) - {"line_items"}
    assert not missing, f"persisted but never replayed: {sorted(missing)}"

    # And nothing in the list may be absent from either side.
    assert set(REPLAYED_INVOICE_FIELDS) <= columns
    assert set(REPLAYED_INVOICE_FIELDS) <= schema_fields


def test_currency_survives_the_round_trip(isolated_env, sample_pdf):
    """The specific value that was being lost."""
    from invoiceiq.db import init_db, repo, session_scope
    from invoiceiq.pipeline import process_document

    init_db()
    result = process_document(sample_pdf, document_id="doc-currency")
    result.normalized.currency = "USD"

    with session_scope() as session:
        repo.create_document(
            session,
            document_id="doc-currency",
            filename="sample.pdf",
            sha256="c" * 64,
            mime_type="application/pdf",
            size_bytes=1,
        )
        repo.save_result(session, result)

    with session_scope() as session:
        reloaded = repo.to_result(repo.get_document(session, "doc-currency"))

    assert reloaded.normalized.currency == "USD"
