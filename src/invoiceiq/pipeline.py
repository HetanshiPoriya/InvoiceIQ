"""The processing pipeline: a file on disk becomes a validated ``InvoiceResult``.

    ingest -> preprocess -> OCR -> extract -> post-process -> validate
           -> correct -> score -> status

Each stage is a separate, testable function, and the whole thing is synchronous
and engine-agnostic: the Celery task is a thin wrapper around
``process_document``, and so is the CLI and the Model Lab page in the UI.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

from invoiceiq.categorize import categorize_invoice
from invoiceiq.config import get_settings
from invoiceiq.document import Document, UnreadableDocument
from invoiceiq.engines import EngineUnavailable, get_engine
from invoiceiq.ingest import load_document
from invoiceiq.ocr import get_ocr_engine
from invoiceiq.postprocess.bbox_match import attach_bboxes
from invoiceiq.postprocess.normalize import normalize
from invoiceiq.preprocess import preprocess
from invoiceiq.schema import Correction, InvoiceResult, Severity, Status, ValidationIssue
from invoiceiq.scoring import decide_status, needs_vlm_fallback
from invoiceiq.validation import apply_corrections, validate


def read_document(path: str | Path, document_id: str = "local") -> Document:
    """Load, preprocess and OCR a file, ready for any engine."""
    document = load_document(path, document_id=document_id)
    document.pages = preprocess(document.pages)
    if document.needs_ocr:
        get_ocr_engine().run(document.pages)
    return document


def process_document(
    path: str | Path,
    document_id: str = "local",
    engine_name: str | None = None,
    *,
    correct: bool = True,
    fallback: bool | None = None,
) -> InvoiceResult:
    """Run the full pipeline over one file.

    ``correct`` enables constraint-based correction (experiment E4 toggles it
    to measure what the rules recover). ``fallback`` re-runs a very
    low-confidence document through the VLM engine; left as ``None`` it follows
    ``vlm.fallback`` in settings, which is off by default because the fallback
    sends the document off the machine.
    """
    settings = get_settings()
    engine_name = engine_name or settings.engine
    started = time.perf_counter()

    document = read_document(path, document_id=document_id)
    engine = get_engine(engine_name)

    # OCR produced nothing: say so plainly rather than returning empty fields
    # that look like a model failure.
    if engine.needs_ocr and not document.all_words:
        raise UnreadableDocument(
            "No text could be read from this document. If it is a photo, check "
            "that it is in focus and that an OCR backend is installed."
        )

    extraction = engine.extract(document.pages)

    # Donut and VLM return values with no coordinates; recover them so the
    # review UI can still highlight the fields on the page.
    if not engine.needs_ocr and document.all_words:
        extraction = attach_bboxes(extraction, document.pages)

    invoice = normalize(extraction)
    corrections: list[Correction] = []
    if correct:
        invoice, corrections = apply_corrections(extraction, invoice)

    # After correction, so the spend category follows the corrected amounts.
    categorize_invoice(invoice)

    issues = validate(invoice)
    if document.pages_dropped:
        # A WARNING, not an ERROR: the pages that were read may well hold a
        # complete invoice. But if the totals do not reconcile, this is the
        # first thing the reviewer should see, rather than being told the
        # arithmetic is wrong about a document that was only partly read.
        issues.append(
            ValidationIssue(
                rule="PAGES_TRUNCATED",
                severity=Severity.WARNING,
                message=(
                    f"Only the first {len(document.pages)} pages were read; "
                    f"{document.pages_dropped} more were skipped "
                    f"(ingest.max_pages). Line items on them are missing."
                ),
                fields=["line_items"],
            )
        )
    confidence, status = decide_status(extraction, issues)

    use_fallback = fallback if fallback is not None else settings.vlm_fallback_enabled
    if use_fallback and engine_name != "vlm" and needs_vlm_fallback(confidence):
        try:
            fallback_result = process_document(
                path, document_id, engine_name="vlm", correct=correct, fallback=False
            )
            if fallback_result.overall_confidence > confidence:
                fallback_result.processing_ms = int((time.perf_counter() - started) * 1000)
                fallback_result.engine = f"{engine_name}+vlm"
                return fallback_result
        except EngineUnavailable:
            pass  # no API key or no extra installed: keep the original result

    return InvoiceResult(
        document_id=document_id,
        extraction=extraction,
        normalized=invoice,
        issues=issues,
        corrections=corrections,
        overall_confidence=confidence,
        status=status,
        engine=engine_name,
        ocr_engine=settings.ocr_engine if engine.needs_ocr else None,
        pages=len(document.pages),
        processing_ms=int((time.perf_counter() - started) * 1000),
        processed_at=datetime.now(UTC),
    )


def compare_engines(
    path: str | Path,
    engines: list[str] | None = None,
    document_id: str = "local",
) -> dict[str, InvoiceResult | str]:
    """Run several engines over the same document.

    Backs the Model Lab page and experiment E1. The document is loaded and
    OCR'd once and the pages are reused, so the comparison measures extraction
    rather than OCR - except for Donut and the VLM, which do not use the words
    at all.
    """
    from invoiceiq.engines import ENGINE_NAMES

    engines = engines or list(ENGINE_NAMES)
    results: dict[str, InvoiceResult | str] = {}
    for name in engines:
        try:
            results[name] = process_document(path, document_id, engine_name=name)
        except (EngineUnavailable, UnreadableDocument) as exc:
            results[name] = str(exc)
    return results


def failed_result(document_id: str, engine_name: str, error: str) -> InvoiceResult:
    """A result object for a document that could not be processed."""
    from invoiceiq.schema import InvoiceExtraction, NormalizedInvoice, Severity, ValidationIssue

    return InvoiceResult(
        document_id=document_id,
        extraction=InvoiceExtraction(),
        normalized=NormalizedInvoice(),
        issues=[
            ValidationIssue(
                rule="PROCESSING_FAILED", severity=Severity.ERROR, message=error, fields=[]
            )
        ],
        overall_confidence=0.0,
        status=Status.FAILED,
        engine=engine_name,
        processed_at=datetime.now(UTC),
    )
