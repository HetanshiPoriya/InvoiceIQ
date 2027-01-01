"""Repository: every database access the rest of the app needs.

Keeping queries here means the API, the Celery task and the Streamlit app all
read and write through the same code, and none of them build SQL.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from invoiceiq.db import models
from invoiceiq.schema import (
    DocumentSummary,
    InvoiceExtraction,
    InvoiceResult,
    NormalizedInvoice,
    NormalizedLineItem,
    Severity,
    Status,
)


def new_document_id() -> str:
    return str(uuid.uuid4())


# -- writes -------------------------------------------------------------------


def create_document(
    session: Session,
    *,
    filename: str,
    sha256: str,
    mime_type: str | None = None,
    size_bytes: int | None = None,
    status: Status = Status.QUEUED,
    document_id: str | None = None,
) -> models.Document:
    document = models.Document(
        id=document_id or new_document_id(),
        filename=filename,
        sha256=sha256,
        mime_type=mime_type,
        size_bytes=size_bytes,
        status=str(status),
    )
    session.add(document)
    session.flush()
    return document


def find_by_hash(session: Session, sha256: str) -> models.Document | None:
    return session.scalar(select(models.Document).where(models.Document.sha256 == sha256))


def find_duplicate_invoice(
    session: Session, vendor_gstin: str | None, invoice_number: str | None
) -> models.Invoice | None:
    """An invoice already recorded under the same vendor GSTIN and number.

    The second half of duplicate detection: a re-scan of the same paper is a
    different file with a different hash, but the same invoice.
    """
    if not vendor_gstin or not invoice_number:
        return None
    return session.scalar(
        select(models.Invoice).where(
            models.Invoice.vendor_gstin == vendor_gstin,
            models.Invoice.invoice_number == invoice_number,
        )
    )


def set_status(session: Session, document_id: str, status: Status) -> None:
    document = session.get(models.Document, document_id)
    if document is not None:
        document.status = str(status)


def set_failed(session: Session, document_id: str, error: str) -> None:
    document = session.get(models.Document, document_id)
    if document is not None:
        document.status = str(Status.FAILED)
        document.error = error[:2000]
        document.processed_at = datetime.now(UTC)


def save_result(session: Session, result: InvoiceResult) -> models.Document:
    """Persist a pipeline result, replacing anything already stored."""
    document = session.get(models.Document, result.document_id)
    if document is None:
        raise KeyError(f"unknown document {result.document_id}")

    document.status = str(result.status)
    document.engine = result.engine
    document.ocr_engine = result.ocr_engine
    document.confidence = result.overall_confidence
    document.pages = result.pages
    document.processing_ms = result.processing_ms
    document.processed_at = result.processed_at or datetime.now(UTC)
    document.error = None

    # Re-processing with another engine replaces the previous extraction
    # wholesale rather than merging it, so a stale field can never survive.
    for row in list(document.line_items):
        session.delete(row)
    for row in list(document.issues):
        session.delete(row)
    session.flush()

    invoice = document.invoice
    if invoice is None:
        invoice = models.Invoice(document_id=document.id)
        session.add(invoice)

    normalized = result.normalized
    for attr in (
        "vendor_name",
        "vendor_gstin",
        "vendor_address",
        "buyer_name",
        "buyer_gstin",
        "invoice_number",
        "invoice_date",
        "due_date",
        "place_of_supply",
        "subtotal",
        "discount",
        "cgst",
        "sgst",
        "igst",
        "cess",
        "round_off",
        "total",
        "amount_in_words",
        "currency",
        "category",
    ):
        setattr(invoice, attr, getattr(normalized, attr))
    invoice.raw_extraction = result.extraction.model_dump(mode="json")
    invoice.auto_corrections = [c.model_dump(mode="json") for c in result.corrections]

    for item in normalized.line_items:
        session.add(
            models.LineItem(
                document_id=document.id,
                position=item.position,
                description=item.description,
                hsn_sac=item.hsn_sac,
                quantity=item.quantity,
                unit_price=item.unit_price,
                tax_rate=item.tax_rate,
                amount=item.amount,
                category=item.category,
            )
        )

    for issue in result.issues:
        session.add(
            models.ValidationIssue(
                document_id=document.id,
                rule=issue.rule,
                severity=str(issue.severity),
                message=issue.message,
                fields=list(issue.fields),
            )
        )

    session.flush()
    return document


def save_review(
    session: Session,
    document_id: str,
    corrections: dict[str, str | None],
    reviewer: str | None = None,
    approve: bool = True,
) -> models.Document:
    """Apply human corrections and record each one as training data."""
    document = session.get(models.Document, document_id)
    if document is None:
        raise KeyError(f"unknown document {document_id}")
    invoice = document.invoice
    if invoice is None:
        invoice = models.Invoice(document_id=document.id)
        session.add(invoice)
        session.flush()

    for field, new_value in corrections.items():
        if not hasattr(invoice, field):
            continue
        old_value = getattr(invoice, field)
        coerced = _coerce(field, new_value)
        if str(old_value) == str(coerced):
            continue
        session.add(
            models.Review(
                document_id=document.id,
                field=field,
                old_value=None if old_value is None else str(old_value),
                new_value=None if coerced is None else str(coerced),
                reviewer=reviewer,
                was_wrong=True,
            )
        )
        setattr(invoice, field, coerced)

    document.status = str(Status.APPROVED if approve else Status.REJECTED)
    session.flush()
    return document


def _coerce(field: str, value: str | None):
    """Cast an edited string to the column's type."""
    if value is None or value == "":
        return None
    from invoiceiq.postprocess.normalize import parse_amount, parse_invoice_date

    if field in {"subtotal", "discount", "cgst", "sgst", "igst", "cess", "round_off", "total"}:
        return parse_amount(value)
    if field in {"invoice_date", "due_date"}:
        return parse_invoice_date(value)
    return value


def delete_document(session: Session, document_id: str) -> bool:
    document = session.get(models.Document, document_id)
    if document is None:
        return False
    session.delete(document)
    return True


# -- reads --------------------------------------------------------------------


def get_document(session: Session, document_id: str) -> models.Document | None:
    return session.scalar(
        select(models.Document)
        .where(models.Document.id == document_id)
        .options(
            selectinload(models.Document.invoice),
            selectinload(models.Document.line_items),
            selectinload(models.Document.issues),
            selectinload(models.Document.reviews),
        )
    )


def list_documents(
    session: Session,
    *,
    status: str | None = None,
    vendor: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[DocumentSummary]:
    query = (
        select(models.Document)
        .options(selectinload(models.Document.invoice), selectinload(models.Document.issues))
        .order_by(models.Document.uploaded_at.desc())
    )
    if status:
        query = query.where(models.Document.status == status)
    if vendor or date_from or date_to:
        query = query.join(models.Invoice, isouter=True)
        if vendor:
            query = query.where(models.Invoice.vendor_name.ilike(f"%{vendor}%"))
        if date_from:
            query = query.where(models.Invoice.invoice_date >= date_from)
        if date_to:
            query = query.where(models.Invoice.invoice_date <= date_to)

    documents = session.scalars(query.limit(limit).offset(offset)).all()
    return [to_summary(d) for d in documents]


def count_documents(session: Session, status: str | None = None) -> int:
    query = select(func.count()).select_from(models.Document)
    if status:
        query = query.where(models.Document.status == status)
    return session.scalar(query) or 0


def to_summary(document: models.Document) -> DocumentSummary:
    invoice = document.invoice
    return DocumentSummary(
        id=document.id,
        filename=document.filename,
        status=Status(document.status),
        engine=document.engine,
        confidence=document.confidence,
        pages=document.pages,
        processing_ms=document.processing_ms,
        vendor_name=invoice.vendor_name if invoice else None,
        vendor_gstin=invoice.vendor_gstin if invoice else None,
        invoice_number=invoice.invoice_number if invoice else None,
        invoice_date=invoice.invoice_date if invoice else None,
        total=invoice.total if invoice else None,
        issue_count=len(document.issues),
        error_count=sum(1 for i in document.issues if i.severity == str(Severity.ERROR)),
        duplicate_of=document.duplicate_of,
        uploaded_at=document.uploaded_at,
        error=document.error,
    )


def to_result(document: models.Document) -> InvoiceResult:
    """Rebuild an ``InvoiceResult`` from stored rows.

    The raw extraction is replayed from JSON so the review UI gets the original
    confidences and boxes, while the typed values come from the columns - which
    is what makes human corrections visible here.
    """
    from invoiceiq.schema import Correction
    from invoiceiq.schema import ValidationIssue as SchemaIssue

    invoice = document.invoice
    extraction = (
        InvoiceExtraction.model_validate(invoice.raw_extraction)
        if invoice is not None and invoice.raw_extraction
        else InvoiceExtraction()
    )

    normalized = NormalizedInvoice(
        **{
            attr: getattr(invoice, attr, None)
            for attr in (
                "vendor_name",
                "vendor_gstin",
                "vendor_address",
                "buyer_name",
                "buyer_gstin",
                "invoice_number",
                "invoice_date",
                "due_date",
                "place_of_supply",
                "subtotal",
                "discount",
                "cgst",
                "sgst",
                "igst",
                "cess",
                "round_off",
                "total",
                "amount_in_words",
                "category",
            )
        }
        if invoice is not None
        else {},
        line_items=[
            NormalizedLineItem(
                position=item.position,
                description=item.description,
                hsn_sac=item.hsn_sac,
                quantity=item.quantity,
                unit_price=item.unit_price,
                tax_rate=item.tax_rate,
                amount=item.amount,
                category=item.category,
            )
            for item in sorted(document.line_items, key=lambda i: i.position)
        ],
    )

    return InvoiceResult(
        document_id=document.id,
        extraction=extraction,
        normalized=normalized,
        issues=[
            SchemaIssue(
                rule=i.rule,
                severity=Severity(i.severity),
                message=i.message,
                fields=list(i.fields or []),
            )
            for i in document.issues
        ],
        corrections=[
            Correction.model_validate(c)
            for c in ((invoice.auto_corrections if invoice is not None else None) or [])
        ],
        overall_confidence=document.confidence or 0.0,
        status=Status(document.status),
        engine=document.engine or "rules",
        ocr_engine=document.ocr_engine,
        pages=document.pages or 1,
        processing_ms=document.processing_ms or 0,
        processed_at=document.processed_at,
    )


def reportable_results(
    session: Session, date_from: date | None = None, date_to: date | None = None
) -> list[InvoiceResult]:
    """Approved and auto-approved documents, for export and statistics."""
    statuses = [str(Status.AUTO_APPROVED), str(Status.APPROVED)]
    query = (
        select(models.Document)
        .where(models.Document.status.in_(statuses))
        .options(
            selectinload(models.Document.invoice),
            selectinload(models.Document.line_items),
            selectinload(models.Document.issues),
        )
        .order_by(models.Document.uploaded_at.desc())
    )
    if date_from or date_to:
        query = query.join(models.Invoice)
        if date_from:
            query = query.where(models.Invoice.invoice_date >= date_from)
        if date_to:
            query = query.where(models.Invoice.invoice_date <= date_to)
    return [to_result(d) for d in session.scalars(query).all()]


# -- statistics ----------------------------------------------------------------


def spend_by(
    session: Session,
    group_by: str = "vendor",
    date_from: date | None = None,
    date_to: date | None = None,
) -> list[dict[str, Any]]:
    """Spend grouped by vendor, month or category."""
    statuses = [str(Status.AUTO_APPROVED), str(Status.APPROVED)]
    if group_by == "vendor":
        key = models.Invoice.vendor_name
    elif group_by == "category":
        key = models.Invoice.category
    else:
        key = models.Invoice.invoice_date  # grouped into months below

    query = (
        select(
            key.label("key"),
            func.sum(models.Invoice.total).label("total"),
            func.sum(models.Invoice.subtotal).label("taxable"),
            func.count(models.Invoice.document_id).label("invoices"),
        )
        .join(models.Document, models.Document.id == models.Invoice.document_id)
        .where(models.Document.status.in_(statuses))
        .group_by(key)
    )
    if date_from:
        query = query.where(models.Invoice.invoice_date >= date_from)
    if date_to:
        query = query.where(models.Invoice.invoice_date <= date_to)

    rows = session.execute(query).all()
    if group_by == "month":
        # Group in Python so the same code works on SQLite and Postgres, whose
        # date-truncation functions differ.
        buckets: dict[str, dict[str, Any]] = {}
        for row in rows:
            month = row.key.strftime("%Y-%m") if row.key else "unknown"
            bucket = buckets.setdefault(
                month, {"key": month, "total": Decimal("0"), "taxable": Decimal("0"), "invoices": 0}
            )
            bucket["total"] += row.total or Decimal("0")
            bucket["taxable"] += row.taxable or Decimal("0")
            bucket["invoices"] += row.invoices
        return [buckets[m] for m in sorted(buckets)]

    return [
        {
            "key": row.key or "unknown",
            "total": row.total or Decimal("0"),
            "taxable": row.taxable or Decimal("0"),
            "invoices": row.invoices,
        }
        for row in sorted(rows, key=lambda r: -(r.total or Decimal("0")))
    ]


def gst_summary(session: Session, month: str | None = None) -> list[dict[str, Any]]:
    """Per-month taxable value, tax by head and ITC available."""
    results = reportable_results(session)
    buckets: dict[str, dict[str, Any]] = {}

    for result in results:
        invoice = result.normalized
        key = invoice.invoice_date.strftime("%Y-%m") if invoice.invoice_date else "unknown"
        if month and key != month:
            continue
        bucket = buckets.setdefault(
            key,
            {
                "month": key,
                "invoices": 0,
                "taxable": Decimal("0"),
                "cgst": Decimal("0"),
                "sgst": Decimal("0"),
                "igst": Decimal("0"),
                "cess": Decimal("0"),
                "total": Decimal("0"),
                "itc_available": Decimal("0"),
            },
        )
        bucket["invoices"] += 1
        for field in ("cgst", "sgst", "igst", "cess", "total"):
            value = getattr(invoice, field, None)
            if value is not None:
                bucket[field if field != "total" else "total"] += value
        if invoice.subtotal is not None:
            bucket["taxable"] += invoice.subtotal
        bucket["itc_available"] = bucket["cgst"] + bucket["sgst"] + bucket["igst"] + bucket["cess"]

    return [buckets[k] for k in sorted(buckets)]


def issue_counts(session: Session) -> list[dict[str, Any]]:
    """Which validation rules fire most - the failure-mode chart."""
    rows = session.execute(
        select(
            models.ValidationIssue.rule,
            models.ValidationIssue.severity,
            func.count().label("count"),
        ).group_by(models.ValidationIssue.rule, models.ValidationIssue.severity)
    ).all()
    return sorted(
        [{"rule": r.rule, "severity": r.severity, "count": r.count} for r in rows],
        key=lambda r: -r["count"],
    )


def status_counts(session: Session) -> dict[str, int]:
    rows = session.execute(
        select(models.Document.status, func.count()).group_by(models.Document.status)
    ).all()
    return {status: count for status, count in rows}


def review_corrections(session: Session, limit: int = 1000) -> Sequence[models.Review]:
    """Human corrections, newest first - the active-learning training set."""
    return session.scalars(
        select(models.Review).order_by(models.Review.reviewed_at.desc()).limit(limit)
    ).all()


def vendor_records(session: Session, limit: int = 500) -> list[dict[str, Any]]:
    """What is known about each vendor from documents a human has accepted.

    Only ``APPROVED`` and ``AUTO_APPROVED`` documents are included: vendor
    memory is used to fill gaps in new extractions, so seeding it from
    unreviewed guesses would let one bad read poison every later invoice from
    that vendor. Newest first, so a vendor who has moved address is
    represented by the current one.
    """
    statuses = [str(Status.AUTO_APPROVED), str(Status.APPROVED)]
    rows = session.execute(
        select(
            models.Invoice.vendor_gstin,
            models.Invoice.vendor_name,
            models.Invoice.vendor_address,
            models.Invoice.place_of_supply,
            models.Invoice.invoice_number,
            models.Invoice.category,
            models.Document.uploaded_at,
        )
        .join(models.Document, models.Document.id == models.Invoice.document_id)
        .where(models.Document.status.in_(statuses))
        .order_by(models.Document.uploaded_at.desc())
        .limit(limit)
    ).all()
    return [
        {
            "vendor_gstin": row.vendor_gstin,
            "vendor_name": row.vendor_name,
            "vendor_address": row.vendor_address,
            "place_of_supply": row.place_of_supply,
            "invoice_number": row.invoice_number,
            "category": row.category,
        }
        for row in rows
    ]


def totals(
    session: Session,
    date_from: date | None = None,
    date_to: date | None = None,
    vendor: str | None = None,
    category: str | None = None,
) -> dict[str, Any]:
    """Aggregate figures for an arbitrary slice, for the question answerer.

    Only accepted documents are counted: these are the numbers someone would
    put in a report, and an unreviewed guess has no business in one. Input tax
    credit equals the GST charged, which is only claimable when the vendor
    GSTIN is present - so that is counted separately rather than assumed.
    """
    statuses = [str(Status.AUTO_APPROVED), str(Status.APPROVED)]
    tax_sum = (
        func.coalesce(func.sum(models.Invoice.cgst), 0)
        + func.coalesce(func.sum(models.Invoice.sgst), 0)
        + func.coalesce(func.sum(models.Invoice.igst), 0)
        + func.coalesce(func.sum(models.Invoice.cess), 0)
    )
    query = (
        select(
            func.coalesce(func.sum(models.Invoice.total), 0).label("total"),
            func.coalesce(func.sum(models.Invoice.subtotal), 0).label("taxable"),
            tax_sum.label("tax"),
            func.count(models.Invoice.document_id).label("invoices"),
        )
        .join(models.Document, models.Document.id == models.Invoice.document_id)
        .where(models.Document.status.in_(statuses))
    )
    if date_from:
        query = query.where(models.Invoice.invoice_date >= date_from)
    if date_to:
        query = query.where(models.Invoice.invoice_date <= date_to)
    if vendor:
        query = query.where(models.Invoice.vendor_name == vendor)
    if category:
        query = query.where(models.Invoice.category == category)

    row = session.execute(query).one()

    # ITC needs a vendor GSTIN on the invoice; without it the credit cannot be
    # claimed however much tax was charged.
    itc_query = query.where(models.Invoice.vendor_gstin.is_not(None))
    itc = session.execute(itc_query).one()

    return {
        "total": Decimal(str(row.total or 0)),
        "taxable": Decimal(str(row.taxable or 0)),
        "tax": Decimal(str(row.tax or 0)),
        "itc": Decimal(str(itc.tax or 0)),
        "invoices": int(row.invoices or 0),
    }


def vendor_names(session: Session) -> list[str]:
    """Distinct vendor names on accepted documents, for matching questions."""
    statuses = [str(Status.AUTO_APPROVED), str(Status.APPROVED)]
    rows = session.execute(
        select(models.Invoice.vendor_name)
        .join(models.Document, models.Document.id == models.Invoice.document_id)
        .where(models.Document.status.in_(statuses))
        .where(models.Invoice.vendor_name.is_not(None))
        .distinct()
    ).all()
    return [row.vendor_name for row in rows if row.vendor_name]


def correction_stats(session: Session) -> list[dict[str, Any]]:
    """Which fields humans correct most often - where to spend labelling effort.

    Only ``was_wrong`` rows count: a reviewer confirming a correct value is a
    useful signal that the model is fine, not evidence that the field is hard.
    """
    rows = session.execute(
        select(
            models.Review.field,
            func.count(models.Review.id).label("corrections"),
            func.count(func.distinct(models.Review.document_id)).label("documents"),
        )
        .where(models.Review.was_wrong.is_(True))
        .group_by(models.Review.field)
        .order_by(func.count(models.Review.id).desc())
    ).all()
    return [
        {"field": row.field, "corrections": row.corrections, "documents": row.documents}
        for row in rows
    ]
