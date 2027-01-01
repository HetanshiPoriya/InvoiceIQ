"""Background processing.

``runner`` holds the job and imports no Celery; ``tasks`` and ``celery_app``
are imported lazily so that a light install (no Celery, no Redis) can still run
the pipeline in eager mode.
"""

from invoiceiq.worker.runner import run_pipeline

__all__ = ["run_pipeline"]


def __getattr__(name: str):  # pragma: no cover - lazy, Celery is optional
    if name == "celery_app":
        from invoiceiq.worker.celery_app import celery_app

        return celery_app
    if name in {"process_document_task", "export_reviews_task"}:
        from invoiceiq.worker import tasks

        return getattr(tasks, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
