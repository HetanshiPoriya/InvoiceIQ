"""Celery application.

    celery -A invoiceiq.worker.celery_app worker --loglevel=info --concurrency=2

Why a queue at all: inference takes 1-5 seconds per page, so doing it inside
the HTTP request would block the API and time out on a batch upload. With a
queue the API answers in milliseconds and throughput scales by adding workers.
"""

from __future__ import annotations

import logging

from celery import Celery
from celery.signals import worker_process_init

from invoiceiq.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

celery_app = Celery(
    "invoiceiq",
    broker=settings.broker_url,
    backend=settings.result_backend,
    include=["invoiceiq.worker.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    # Re-queue a task if the worker dies mid-document rather than losing it.
    task_acks_late=True,
    worker_prefetch_multiplier=1,  # long tasks: do not hoard the queue
    task_track_started=True,
    task_time_limit=600,
    task_soft_time_limit=540,
    result_expires=86400,
    broker_connection_retry_on_startup=True,
)


@worker_process_init.connect
def warm_up_models(**_kwargs) -> None:
    """Load the configured engine once per worker process.

    Model loading costs seconds. Paying it at startup instead of inside the
    first task is the difference between a 1-second document and a 20-second
    one, and it surfaces a missing checkpoint immediately rather than on the
    first upload.
    """
    from invoiceiq.db import init_db
    from invoiceiq.engines import get_engine

    init_db()
    try:
        engine = get_engine()
        engine.warmup()
        logger.info("Worker ready with engine %s", engine.name)
    except Exception as exc:  # a worker with no weights can still run `rules`
        logger.warning("Could not warm up engine %s: %s", settings.engine, exc)
