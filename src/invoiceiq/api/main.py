"""FastAPI application.

    uvicorn invoiceiq.api.main:app --reload

Interactive docs at /docs.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from invoiceiq import __version__
from invoiceiq.api.routes import router
from invoiceiq.config import get_settings
from invoiceiq.db import init_db
from invoiceiq.document import UnreadableDocument
from invoiceiq.engines import EngineUnavailable

logger = logging.getLogger("invoiceiq.api")

DESCRIPTION = """
Extract structured, validated data from Indian GST invoices and receipts.

Upload a PDF or a photo; the pipeline reads it, extracts the fields, checks the
GST arithmetic and either auto-approves the document or sends it to human
review. Exports to Excel, CSV, a Tally-compatible register, or JSON.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    init_db()
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "InvoiceIQ %s ready (engine=%s, ocr=%s, queue=%s)",
        __version__,
        settings.engine,
        settings.ocr_engine,
        "eager" if settings.eager else "celery",
    )
    yield


app = FastAPI(
    title="InvoiceIQ",
    description=DESCRIPTION,
    version=__version__,
    lifespan=lifespan,
)

# Wide open because this runs locally next to a Streamlit app. Narrow it to the
# UI's origin before putting it anywhere public.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.exception_handler(UnreadableDocument)
async def unreadable_handler(request: Request, exc: UnreadableDocument) -> JSONResponse:
    """A file we cannot parse is the client's problem, not a server error."""
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(EngineUnavailable)
async def engine_unavailable_handler(request: Request, exc: EngineUnavailable) -> JSONResponse:
    """Missing weights or an uninstalled extra: say which, and how to fix it."""
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/", tags=["system"])
async def root() -> dict[str, str]:
    return {"name": "InvoiceIQ", "version": __version__, "docs": "/docs"}
