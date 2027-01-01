"""The processing job itself, with no Celery dependency.

Keeping this separate from ``tasks.py`` is what lets the whole system run with
nothing but Python: ``INVOICEIQ_EAGER=true`` imports this module and calls
``run_pipeline`` directly, while the Celery task in ``tasks.py`` is a thin
wrapper around the same function. One code path, whether or not a broker is
running - so "it worked in eager mode" means it will work in the worker.
"""

from __future__ import annotations

import logging

from invoiceiq.db import repo, session_scope
from invoiceiq.document import UnreadableDocument
from invoiceiq.engines import EngineUnavailable
from invoiceiq.schema import Status
from invoiceiq.storage import get_storage

logger = logging.getLogger(__name__)


def run_pipeline(document_id: str, engine: str | None = None) -> Status:
    """Process one stored document and save the result.

    Plain function, no Celery: the task wraps it, and ``INVOICEIQ_EAGER=true``
    calls it directly. One code path, whether or not a broker is running.
    """
    storage = get_storage()

    with session_scope() as session:
        repo.set_status(session, document_id, Status.PROCESSING)

    try:
        path = storage.path(document_id)
    except (FileNotFoundError, ValueError) as exc:
        with session_scope() as session:
            repo.set_failed(session, document_id, f"stored file missing: {exc}")
        return Status.FAILED

    try:
        from invoiceiq.pipeline import process_document

        result = process_document(path, document_id=document_id, engine_name=engine)
    except (UnreadableDocument, EngineUnavailable) as exc:
        # Not retryable: a corrupt file or a missing checkpoint will fail again.
        logger.warning("Document %s cannot be processed: %s", document_id, exc)
        with session_scope() as session:
            repo.set_failed(session, document_id, str(exc))
        return Status.FAILED

    with session_scope() as session:
        # Vendor memory first: it can recover a vendor GSTIN that OCR lost, and
        # duplicate detection below keys on exactly that field.
        _apply_vendor_memory(session, result)

        # A re-scan of paper already in the system is a different file but the
        # same invoice: flag it rather than silently recording it twice.
        duplicate = repo.find_duplicate_invoice(
            session, result.normalized.vendor_gstin, result.normalized.invoice_number
        )
        if duplicate is not None and duplicate.document_id != document_id:
            from invoiceiq.schema import Severity, ValidationIssue

            result.issues.append(
                ValidationIssue(
                    rule="DUPLICATE_INVOICE",
                    severity=Severity.ERROR,
                    message=(
                        f"Vendor {result.normalized.vendor_gstin} already has invoice "
                        f"{result.normalized.invoice_number} on file "
                        f"(document {duplicate.document_id})"
                    ),
                    fields=["vendor_gstin", "invoice_number"],
                )
            )
            result.status = Status.NEEDS_REVIEW
            document = session.get(repo.models.Document, document_id)
            if document is not None:
                document.duplicate_of = duplicate.document_id

        repo.save_result(session, result)

    _cache_page_images(document_id, path)
    return result.status


def _cache_page_images(document_id: str, path) -> None:
    """Render pages once so the review UI can fetch them as plain PNGs.

    Without this the API would re-render the PDF on every page view, which on a
    multi-page scan is slower than the extraction was.
    """
    storage = get_storage()
    try:
        from invoiceiq.ingest import load_document

        document = load_document(path, document_id=document_id)
        for page in document.pages:
            storage.save_page_image(document_id, page.index, page.image)
    except Exception as exc:  # caching is best-effort
        logger.debug("Could not cache page images for %s: %s", document_id, exc)


def _apply_vendor_memory(session, result) -> None:
    """Fill vendor gaps from accepted history, then re-validate.

    Re-validating matters: if memory supplies a vendor GSTIN the extractor
    missed, the ``MISSING_VENDOR_GSTIN`` issue raised during the pipeline is
    no longer true, and the document should not keep being held for a problem
    that has been solved. Scoring is re-run for the same reason.

    Best-effort: a failure here must not cost us the extraction itself.
    """
    try:
        from invoiceiq.scoring import decide_status
        from invoiceiq.validation import validate
        from invoiceiq.vendors import apply_vendor_memory, build_profiles

        profiles = build_profiles(repo.vendor_records(session))
        if not profiles:
            return
        if not apply_vendor_memory(result, profiles):
            return

        result.issues = validate(result.normalized)
        result.overall_confidence, result.status = decide_status(
            result.extraction, result.issues
        )
    except Exception as exc:  # pragma: no cover - memory is an optimisation
        logger.debug("Vendor memory skipped for %s: %s", result.document_id, exc)
