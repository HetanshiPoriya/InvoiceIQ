"""Shared FastAPI dependencies."""

from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy.orm import Session

from invoiceiq.config import Settings, get_settings
from invoiceiq.db.session import get_db
from invoiceiq.storage import LocalStorage, get_storage


def db_session() -> Iterator[Session]:
    yield from get_db()


def storage() -> LocalStorage:
    return get_storage()


def settings() -> Settings:
    return get_settings()


def dispatch_processing(document_id: str, engine: str | None = None) -> bool:
    """Queue a document, or process it inline when running without Celery.

    ``INVOICEIQ_EAGER=true`` (the default) keeps the whole system runnable with
    nothing but Python - no Redis, no worker - which matters for a reviewer who
    wants to try it in one command. Set it to false in Docker, where the worker
    is running.
    """
    if get_settings().eager:
        from invoiceiq.worker.runner import run_pipeline

        run_pipeline(document_id, engine)
        return False

    from invoiceiq.worker.tasks import process_document_task

    process_document_task.delay(document_id, engine)
    return True
