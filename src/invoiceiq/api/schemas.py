"""Request and response bodies for the API."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from invoiceiq.schema import DocumentSummary, InvoiceResult, Status


class UploadedDocument(BaseModel):
    id: str
    filename: str
    status: Status
    duplicate: bool = False
    duplicate_of: str | None = None


class UploadResponse(BaseModel):
    documents: list[UploadedDocument]


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummary]
    total: int
    limit: int
    offset: int


class ReviewRequest(BaseModel):
    """Human corrections, keyed by field name.

    Values arrive as strings exactly as typed in the UI and are coerced
    server-side, so the review form never has to know about Decimal or dates.
    """

    model_config = ConfigDict(extra="forbid")

    corrections: dict[str, str | None] = Field(default_factory=dict)
    reviewer: str | None = None
    approve: bool = True


class ReviewResponse(BaseModel):
    document_id: str
    status: Status
    corrections_applied: int


class SpendRow(BaseModel):
    key: str
    total: Decimal
    taxable: Decimal
    invoices: int


class GstSummaryRow(BaseModel):
    month: str
    invoices: int
    taxable: Decimal
    cgst: Decimal
    sgst: Decimal
    igst: Decimal
    cess: Decimal
    total: Decimal
    itc_available: Decimal


class IssueCount(BaseModel):
    rule: str
    severity: str
    count: int


class HealthResponse(BaseModel):
    status: str
    version: str
    engine: str
    ocr_engine: str
    engines_available: dict[str, bool]
    database: bool
    queue: str
    documents: int
    # The review UI highlights low-confidence fields, so it needs the same
    # cut-offs the scorer used rather than hard-coded copies of them.
    thresholds: dict[str, float]


class ReprocessResponse(BaseModel):
    document_id: str
    engine: str
    status: Status
    queued: bool


class ComparisonResponse(BaseModel):
    document_id: str
    results: dict[str, InvoiceResult]
    errors: dict[str, str] = Field(default_factory=dict)


class ExportQuery(BaseModel):
    format: str = "xlsx"
    date_from: date | None = None
    date_to: date | None = None


class AskResponse(BaseModel):
    """A plain-English question, what it was understood to mean, and the answer."""

    question: str
    understood: bool
    metric: str
    answer: str
    rows: list[dict[str, Any]] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict)
    suggestions: list[str] = Field(default_factory=list)


class VendorProfileRow(BaseModel):
    """What vendor memory knows about one supplier."""

    gstin: str | None = None
    name: str | None = None
    address: str | None = None
    place_of_supply: str | None = None
    number_prefix: str | None = None
    category: str | None = None
    documents: int = 0


class CorrectionStat(BaseModel):
    """How often reviewers correct one field - the labelling priority list."""

    field: str
    corrections: int
    documents: int
