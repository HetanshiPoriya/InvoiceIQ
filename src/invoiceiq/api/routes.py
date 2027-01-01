"""REST endpoints."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, Response
from sqlalchemy.orm import Session

from invoiceiq import __version__
from invoiceiq.api import schemas
from invoiceiq.api.deps import db_session, dispatch_processing, storage
from invoiceiq.config import get_settings
from invoiceiq.db import repo
from invoiceiq.document import UnreadableDocument
from invoiceiq.engines import ENGINE_NAMES, available_engines
from invoiceiq.ingest import check_file, file_digest
from invoiceiq.schema import InvoiceResult, Status
from invoiceiq.storage import LocalStorage

router = APIRouter()


@router.get("/health", response_model=schemas.HealthResponse, tags=["system"])
def health(session: Session = Depends(db_session)) -> schemas.HealthResponse:
    """Liveness plus what is actually loaded - which engines can run right now."""
    settings = get_settings()
    try:
        documents = repo.count_documents(session)
        database_ok = True
    except Exception:
        documents, database_ok = 0, False
    return schemas.HealthResponse(
        status="ok" if database_ok else "degraded",
        version=__version__,
        engine=settings.engine,
        ocr_engine=settings.ocr_engine,
        engines_available=available_engines(),
        database=database_ok,
        queue="eager" if settings.eager else "celery",
        documents=documents,
    )


@router.post(
    "/documents",
    response_model=schemas.UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["documents"],
)
async def upload_documents(
    files: list[UploadFile],
    engine: str | None = Query(None, description=f"one of: {', '.join(ENGINE_NAMES)}"),
    session: Session = Depends(db_session),
    store: LocalStorage = Depends(storage),
) -> schemas.UploadResponse:
    """Accept one or more files and start processing.

    Returns 202 immediately: inference takes seconds per page, so the client
    polls ``GET /documents/{id}``. Identical files are detected by SHA-256 and
    return the existing document instead of processing twice.
    """
    if engine and engine not in ENGINE_NAMES:
        raise HTTPException(400, f"unknown engine {engine!r}")

    uploaded: list[schemas.UploadedDocument] = []
    for upload in files:
        data = await upload.read()
        filename = upload.filename or "upload"
        try:
            mime_type = check_file(filename, data)
        except UnreadableDocument as exc:
            raise HTTPException(400, str(exc)) from exc

        digest = file_digest(data)
        existing = repo.find_by_hash(session, digest)
        if existing is not None:
            uploaded.append(
                schemas.UploadedDocument(
                    id=existing.id,
                    filename=filename,
                    status=Status(existing.status),
                    duplicate=True,
                    duplicate_of=existing.id,
                )
            )
            continue

        document = repo.create_document(
            session,
            filename=filename,
            sha256=digest,
            mime_type=mime_type,
            size_bytes=len(data),
        )
        suffix = ".pdf" if mime_type == "application/pdf" else ".img"
        store.save(document.id, data, suffix=suffix)
        session.commit()

        dispatch_processing(document.id, engine)
        session.refresh(document)
        uploaded.append(
            schemas.UploadedDocument(
                id=document.id, filename=filename, status=Status(document.status)
            )
        )

    return schemas.UploadResponse(documents=uploaded)


@router.get("/documents", response_model=schemas.DocumentListResponse, tags=["documents"])
def list_documents(
    status_filter: str | None = Query(None, alias="status"),
    vendor: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    session: Session = Depends(db_session),
) -> schemas.DocumentListResponse:
    documents = repo.list_documents(
        session,
        status=status_filter,
        vendor=vendor,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        offset=offset,
    )
    return schemas.DocumentListResponse(
        documents=documents,
        total=repo.count_documents(session, status_filter),
        limit=limit,
        offset=offset,
    )


@router.get("/documents/{document_id}", response_model=InvoiceResult, tags=["documents"])
def get_document(document_id: str, session: Session = Depends(db_session)) -> InvoiceResult:
    document = repo.get_document(session, document_id)
    if document is None:
        raise HTTPException(404, f"no document {document_id}")
    return repo.to_result(document)


@router.get("/documents/{document_id}/pages/{page}/image", tags=["documents"])
def get_page_image(
    document_id: str,
    page: int,
    session: Session = Depends(db_session),
    store: LocalStorage = Depends(storage),
) -> FileResponse:
    """A rendered page, for the review UI's field highlighting."""
    if repo.get_document(session, document_id) is None:
        raise HTTPException(404, f"no document {document_id}")
    try:
        path = store.page_image_path(document_id, page)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(404, f"no cached image for page {page}") from exc
    return FileResponse(path, media_type="image/png")


@router.put(
    "/documents/{document_id}/review", response_model=schemas.ReviewResponse, tags=["review"]
)
def review_document(
    document_id: str,
    body: schemas.ReviewRequest,
    session: Session = Depends(db_session),
) -> schemas.ReviewResponse:
    """Save human corrections and approve or reject.

    Each change is also written to ``reviews`` - that table is the training set
    the system builds for itself out of its own mistakes.
    """
    try:
        document = repo.save_review(
            session, document_id, body.corrections, body.reviewer, body.approve
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    return schemas.ReviewResponse(
        document_id=document.id,
        status=Status(document.status),
        corrections_applied=len(document.reviews),
    )


@router.post(
    "/documents/{document_id}/reprocess", response_model=schemas.ReprocessResponse, tags=["documents"]
)
def reprocess_document(
    document_id: str,
    engine: str = Query("rules"),
    session: Session = Depends(db_session),
) -> schemas.ReprocessResponse:
    """Re-run a stored document through another engine."""
    if engine not in ENGINE_NAMES:
        raise HTTPException(400, f"unknown engine {engine!r}")
    document = repo.get_document(session, document_id)
    if document is None:
        raise HTTPException(404, f"no document {document_id}")

    repo.set_status(session, document_id, Status.QUEUED)
    session.commit()
    queued = dispatch_processing(document_id, engine)
    session.expire_all()
    refreshed = repo.get_document(session, document_id)
    return schemas.ReprocessResponse(
        document_id=document_id,
        engine=engine,
        status=Status(refreshed.status) if refreshed else Status.QUEUED,
        queued=queued,
    )


@router.get("/documents/{document_id}/compare", response_model=schemas.ComparisonResponse, tags=["documents"])
def compare_document(
    document_id: str,
    engines: str = Query("rules", description="comma-separated engine names"),
    session: Session = Depends(db_session),
    store: LocalStorage = Depends(storage),
) -> schemas.ComparisonResponse:
    """Run several engines over one document and return every result.

    Backs the Model Lab page: the same invoice, side by side, with confidence
    and timing per engine.
    """
    from invoiceiq.pipeline import compare_engines

    if repo.get_document(session, document_id) is None:
        raise HTTPException(404, f"no document {document_id}")
    names = [n.strip() for n in engines.split(",") if n.strip()]
    unknown = [n for n in names if n not in ENGINE_NAMES]
    if unknown:
        raise HTTPException(400, f"unknown engines: {', '.join(unknown)}")

    outcomes = compare_engines(store.path(document_id), names, document_id=document_id)
    return schemas.ComparisonResponse(
        document_id=document_id,
        results={k: v for k, v in outcomes.items() if isinstance(v, InvoiceResult)},
        errors={k: v for k, v in outcomes.items() if isinstance(v, str)},
    )


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["documents"])
def delete_document(
    document_id: str,
    session: Session = Depends(db_session),
    store: LocalStorage = Depends(storage),
) -> Response:
    """Delete the document: database rows, source file and rendered pages.

    Real deletion, not a flag. These files hold business and personal data.
    """
    if not repo.delete_document(session, document_id):
        raise HTTPException(404, f"no document {document_id}")
    store.delete(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/export", tags=["export"])
def export(
    export_format: str = Query("xlsx", alias="format", pattern="^(xlsx|csv|items_csv|tally|json)$"),
    date_from: date | None = None,
    date_to: date | None = None,
    session: Session = Depends(db_session),
) -> Response:
    """Export approved invoices as Excel, CSV, Tally CSV or JSON."""
    from invoiceiq.export import (
        export_to_bytes,
        invoices_csv,
        line_items_csv,
        results_json,
        tally_csv,
    )

    results = repo.reportable_results(session, date_from, date_to)

    if export_format == "xlsx":
        return Response(
            content=export_to_bytes(results),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="invoiceiq_export.xlsx"'},
        )
    if export_format == "json":
        return Response(content=results_json(results), media_type="application/json")

    body = {
        "csv": invoices_csv,
        "items_csv": line_items_csv,
        "tally": tally_csv,
    }[export_format](results)
    name = {"csv": "invoices", "items_csv": "line_items", "tally": "tally_purchases"}[export_format]
    return Response(
        content=body,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{name}.csv"'},
    )


@router.get("/stats/spend", response_model=list[schemas.SpendRow], tags=["stats"])
def spend_stats(
    group_by: str = Query("vendor", pattern="^(vendor|month|category)$"),
    date_from: date | None = None,
    date_to: date | None = None,
    session: Session = Depends(db_session),
) -> list[schemas.SpendRow]:
    rows = repo.spend_by(session, group_by, date_from, date_to)
    return [schemas.SpendRow(**row) for row in rows]


@router.get("/stats/gst", response_model=list[schemas.GstSummaryRow], tags=["stats"])
def gst_stats(
    month: str | None = Query(None, pattern=r"^\d{4}-\d{2}$"),
    session: Session = Depends(db_session),
) -> list[schemas.GstSummaryRow]:
    """Per-month GST summary, including input tax credit available."""
    return [schemas.GstSummaryRow(**row) for row in repo.gst_summary(session, month)]


@router.get("/stats/issues", response_model=list[schemas.IssueCount], tags=["stats"])
def issue_stats(session: Session = Depends(db_session)) -> list[schemas.IssueCount]:
    """Which validation rules fire most often."""
    return [schemas.IssueCount(**row) for row in repo.issue_counts(session)]


@router.get("/stats/statuses", tags=["stats"])
def status_stats(session: Session = Depends(db_session)) -> JSONResponse:
    """Document counts per status - the auto-approve rate lives here."""
    counts = repo.status_counts(session)
    total = sum(counts.values())
    auto = counts.get(str(Status.AUTO_APPROVED), 0)
    return JSONResponse(
        {
            "counts": counts,
            "total": total,
            "auto_approve_rate": round(auto / total, 4) if total else 0.0,
        }
    )
