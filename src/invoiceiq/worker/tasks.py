"""Celery tasks: thin wrappers around :mod:`invoiceiq.worker.runner`."""

from __future__ import annotations

import logging

from invoiceiq.db import repo, session_scope
from invoiceiq.schema import Status
from invoiceiq.worker.celery_app import celery_app
from invoiceiq.worker.runner import run_pipeline

logger = logging.getLogger(__name__)

__all__ = [
    "process_document_task",
    "export_reviews_task",
    "fetch_email_task",
    "run_pipeline",
]


@celery_app.task(bind=True, max_retries=2, acks_late=True, name="invoiceiq.process_document")
def process_document_task(self, document_id: str, engine: str | None = None) -> str:
    """Celery entry point.

    Unexpected failures retry with a delay (a transient OOM, a model file still
    being written); expected ones are handled in ``run_pipeline`` and never
    retried.
    """
    try:
        return str(run_pipeline(document_id, engine))
    except Exception as exc:
        logger.exception("Unexpected failure processing %s", document_id)
        if self.request.retries >= self.max_retries:
            with session_scope() as session:
                repo.set_failed(session, document_id, f"failed after retries: {exc}")
            return str(Status.FAILED)
        raise self.retry(exc=exc, countdown=10) from exc


@celery_app.task(name="invoiceiq.export_reviews")
def export_reviews_task(path: str = "data/real/review_corrections.jsonl") -> int:
    """Dump human corrections as training data for the next fine-tune.

    This closes the active-learning loop: the documents the model got wrong,
    with the right answers, in the format the training scripts read.
    """
    import json
    from pathlib import Path

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with session_scope() as session, out_path.open("w", encoding="utf-8") as fh:
        for review in repo.review_corrections(session, limit=100_000):
            fh.write(
                json.dumps(
                    {
                        "document_id": review.document_id,
                        "field": review.field,
                        "old_value": review.old_value,
                        "new_value": review.new_value,
                        "reviewed_at": review.reviewed_at.isoformat()
                        if review.reviewed_at
                        else None,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1

    logger.info("Wrote %d review corrections to %s", written, out_path)
    return written


@celery_app.task(name="invoiceiq.fetch_email")
def fetch_email_task(limit: int = 50, engine: str | None = None) -> dict:
    """Poll the configured mailbox for invoice attachments.

    Meant to be run on a beat schedule. Returns the report as a dict so the
    result backend carries something worth reading, and never raises on a
    missing configuration - an unconfigured mailbox is a deployment choice,
    not a failure to retry.
    """
    from invoiceiq.mailbox import poll_once

    try:
        report = poll_once(engine=engine, limit=limit)
    except RuntimeError as exc:
        logger.info("Email ingestion is not configured: %s", exc)
        return {"ingested": 0, "configured": False}

    logger.info(
        "Email ingestion: %d message(s), %d ingested, %d duplicate(s), %d rejected",
        report.messages_seen,
        report.ingested,
        len(report.duplicates),
        len(report.rejected),
    )
    return {**report.as_dict(), "configured": True}
