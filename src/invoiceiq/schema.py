"""The output schema, defined once and used everywhere.

The same models back the API responses, the validation rules, the Excel export
and the evaluation harness, so a field can never drift between layers.

Two layers on purpose:

* ``InvoiceExtraction`` - what the *model* said: strings, each with a
  confidence, a bounding box and a provenance tag. Nothing is coerced here, so
  the review UI can show exactly what was read off the page.
* ``NormalizedInvoice`` - what the values *mean*: ``Decimal`` money and real
  ``date`` objects. Validation and export work on this layer only.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Source(StrEnum):
    """Where a field's value came from. Survives into the database."""

    MODEL = "model"
    RULE = "rule"
    VLM = "vlm"
    HUMAN = "human"


class Severity(StrEnum):
    ERROR = "ERROR"
    WARNING = "WARNING"


class Status(StrEnum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    AUTO_APPROVED = "AUTO_APPROVED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"

    @property
    def is_terminal(self) -> bool:
        return self in {Status.APPROVED, Status.REJECTED, Status.FAILED}

    @property
    def is_reportable(self) -> bool:
        """Included in exports and spend/GST statistics."""
        return self in {Status.AUTO_APPROVED, Status.APPROVED}


class ExtractedField(BaseModel):
    """One value as read off the page."""

    model_config = ConfigDict(extra="forbid")

    value: str | None = None
    confidence: float = 0.0
    bbox: list[int] | None = None  # [x1, y1, x2, y2] in page-image pixels
    page: int = 0
    source: Source = Source.MODEL

    @field_validator("confidence")
    @classmethod
    def _clamp_confidence(cls, v: float) -> float:
        return min(1.0, max(0.0, float(v)))

    @field_validator("value")
    @classmethod
    def _strip(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = " ".join(v.split())
        return v or None

    @field_validator("bbox")
    @classmethod
    def _check_bbox(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return None
        if len(v) != 4:
            raise ValueError("bbox must be [x1, y1, x2, y2]")
        x1, y1, x2, y2 = (int(n) for n in v)
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]

    @property
    def present(self) -> bool:
        return bool(self.value)

    @classmethod
    def empty(cls) -> ExtractedField:
        return cls(value=None, confidence=0.0)

    @classmethod
    def from_words(
        cls, words: list[dict[str, Any]], source: Source = Source.MODEL
    ) -> ExtractedField:
        """Merge consecutive OCR words into one field (text joined, boxes unioned)."""
        if not words:
            return cls.empty()
        boxes = [w["bbox"] for w in words if w.get("bbox")]
        return cls(
            value=" ".join(str(w["text"]) for w in words),
            confidence=sum(float(w.get("conf", 0.0)) for w in words) / len(words),
            bbox=union_box(boxes) if boxes else None,
            page=int(words[0].get("page", 0)),
            source=source,
        )


def union_box(boxes: list[list[int]]) -> list[int]:
    """Smallest box containing all of ``boxes``."""
    xs1, ys1, xs2, ys2 = zip(*boxes, strict=True)
    return [min(xs1), min(ys1), max(xs2), max(ys2)]


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: ExtractedField = Field(default_factory=ExtractedField.empty)
    hsn_sac: ExtractedField | None = None
    quantity: ExtractedField | None = None
    unit_price: ExtractedField | None = None
    tax_rate: ExtractedField | None = None
    amount: ExtractedField = Field(default_factory=ExtractedField.empty)

    @property
    def is_empty(self) -> bool:
        return not self.description.present and not self.amount.present


class InvoiceExtraction(BaseModel):
    """Raw model output for one document."""

    model_config = ConfigDict(extra="forbid")

    vendor_name: ExtractedField = Field(default_factory=ExtractedField.empty)
    vendor_gstin: ExtractedField = Field(default_factory=ExtractedField.empty)
    vendor_address: ExtractedField | None = None
    buyer_name: ExtractedField | None = None
    buyer_gstin: ExtractedField | None = None
    invoice_number: ExtractedField = Field(default_factory=ExtractedField.empty)
    invoice_date: ExtractedField = Field(default_factory=ExtractedField.empty)
    due_date: ExtractedField | None = None
    place_of_supply: ExtractedField | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: ExtractedField | None = None
    discount: ExtractedField | None = None
    cgst: ExtractedField | None = None
    sgst: ExtractedField | None = None
    igst: ExtractedField | None = None
    cess: ExtractedField | None = None
    round_off: ExtractedField | None = None
    total: ExtractedField = Field(default_factory=ExtractedField.empty)
    amount_in_words: ExtractedField | None = None
    currency: str = "INR"

    def field(self, name: str) -> ExtractedField | None:
        return getattr(self, name, None)

    def header_fields(self) -> dict[str, ExtractedField]:
        """All single-value fields that carry a value, keyed by field name."""
        out: dict[str, ExtractedField] = {}
        for name, value in self:
            if isinstance(value, ExtractedField):
                out[name] = value
        return out

    def set_field(self, name: str, field: ExtractedField) -> None:
        if name not in type(self).model_fields:
            raise KeyError(f"unknown field {name!r}")
        setattr(self, name, field)


class NormalizedLineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position: int = 0
    description: str | None = None
    hsn_sac: str | None = None
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    tax_rate: Decimal | None = None
    amount: Decimal | None = None
    category: str | None = None


class NormalizedInvoice(BaseModel):
    """Typed values. Money is ``Decimal``; dates are ``date``."""

    model_config = ConfigDict(extra="forbid")

    vendor_name: str | None = None
    vendor_gstin: str | None = None
    vendor_address: str | None = None
    buyer_name: str | None = None
    buyer_gstin: str | None = None
    invoice_number: str | None = None
    invoice_date: date | None = None
    due_date: date | None = None
    place_of_supply: str | None = None
    line_items: list[NormalizedLineItem] = Field(default_factory=list)
    subtotal: Decimal | None = None
    discount: Decimal | None = None
    cgst: Decimal | None = None
    sgst: Decimal | None = None
    igst: Decimal | None = None
    cess: Decimal | None = None
    round_off: Decimal | None = None
    total: Decimal | None = None
    amount_in_words: str | None = None
    currency: str = "INR"
    category: str | None = None  # filled by invoiceiq.categorize

    @property
    def tax_total(self) -> Decimal:
        return sum(
            (v for v in (self.cgst, self.sgst, self.igst, self.cess) if v is not None),
            Decimal("0"),
        )

    @property
    def is_interstate(self) -> bool:
        """IGST present and non-zero => treated as an inter-state supply."""
        return bool(self.igst and self.igst > 0)


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule: str
    severity: Severity
    message: str
    fields: list[str] = Field(default_factory=list)

    def __str__(self) -> str:  # pragma: no cover - display helper
        return f"[{self.severity}] {self.rule}: {self.message}"


class Correction(BaseModel):
    """A value changed after extraction, by a rule or by a human."""

    model_config = ConfigDict(extra="forbid")

    field: str
    old_value: str | None
    new_value: str | None
    reason: str
    source: Source = Source.RULE


class InvoiceResult(BaseModel):
    """Everything the pipeline produced for one document."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    extraction: InvoiceExtraction
    normalized: NormalizedInvoice
    issues: list[ValidationIssue] = Field(default_factory=list)
    corrections: list[Correction] = Field(default_factory=list)
    overall_confidence: float = 0.0
    status: Status = Status.NEEDS_REVIEW
    engine: str = "rules"
    ocr_engine: str | None = None
    pages: int = 1
    processing_ms: int = 0
    processed_at: datetime | None = None

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity is Severity.ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity is Severity.WARNING]

    @property
    def validation_passed(self) -> bool:
        return not self.errors


class DocumentSummary(BaseModel):
    """Row in the inbox table."""

    model_config = ConfigDict(extra="forbid")

    id: str
    filename: str
    status: Status
    engine: str | None = None
    confidence: float | None = None
    pages: int | None = None
    processing_ms: int | None = None
    vendor_name: str | None = None
    vendor_gstin: str | None = None
    invoice_number: str | None = None
    invoice_date: date | None = None
    total: Decimal | None = None
    issue_count: int = 0
    error_count: int = 0
    duplicate_of: str | None = None
    uploaded_at: datetime | None = None
    error: str | None = None
