"""SQLAlchemy tables.

The design keeps three things apart on purpose:

* ``documents`` - the *file* and its processing state
* ``invoices`` - the *normalized* values, typed, one row per document
* ``raw_extraction`` (JSON on ``invoices``) - the full model output, with every
  confidence and bounding box

The typed columns are what gets queried and summed; the JSON is what the review
UI replays and what a future retraining run reads. Throwing the raw output away
after writing the clean row would make the active-learning loop impossible.

``reviews`` is the training data the system generates for itself: every human
correction, with the value before and after.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    # Unique so the same file cannot be processed twice. Dedupe by content, not
    # by name: the same invoice arrives as scan.pdf, scan(1).pdf and IMG_4821.jpg.
    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    mime_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    pages: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(20), index=True)
    engine: Mapped[str | None] = mapped_column(String(24), nullable=True)
    ocr_engine: Mapped[str | None] = mapped_column(String(24), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    processing_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    duplicate_of: Mapped[str | None] = mapped_column(String(36), nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    invoice: Mapped[Invoice | None] = relationship(
        back_populates="document", cascade="all, delete-orphan", uselist=False
    )
    line_items: Mapped[list[LineItem]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    issues: Mapped[list[ValidationIssue]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    reviews: Mapped[list[Review]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )

    __table_args__ = (Index("ix_documents_status_uploaded", "status", "uploaded_at"),)


class Invoice(Base):
    __tablename__ = "invoices"

    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    vendor_name: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    vendor_gstin: Mapped[str | None] = mapped_column(String(15), nullable=True, index=True)
    vendor_address: Mapped[str | None] = mapped_column(Text, nullable=True)
    buyer_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    buyer_gstin: Mapped[str | None] = mapped_column(String(15), nullable=True)
    invoice_number: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    invoice_date: Mapped[date | None] = mapped_column(Date, nullable=True, index=True)
    due_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    place_of_supply: Mapped[str | None] = mapped_column(String(64), nullable=True)
    subtotal: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    discount: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    cgst: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    sgst: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    igst: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    cess: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    round_off: Mapped[Decimal | None] = mapped_column(Numeric(8, 2), nullable=True)
    total: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    amount_in_words: Mapped[str | None] = mapped_column(Text, nullable=True)
    currency: Mapped[str] = mapped_column(String(3), default="INR")
    category: Mapped[str | None] = mapped_column(String(50), nullable=True)
    # Full model output: confidences, boxes, provenance. Replayed by the review
    # UI and read by retraining.
    raw_extraction: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # Corrections applied automatically - by the constraint solver or vendor
    # memory - with the reason for each. Without these a reviewer opening a
    # stored document cannot tell that its total was recovered from the amount
    # in words rather than read off the page, which is exactly the provenance
    # they need to judge it.
    auto_corrections: Mapped[list | None] = mapped_column(JSON, nullable=True)

    document: Mapped[Document] = relationship(back_populates="invoice")

    __table_args__ = (
        # Indexed, deliberately NOT unique. "A vendor cannot issue the same
        # invoice number twice" is true of the world but false of this table: a
        # re-scan of paper already on file is a second, legitimate *document*
        # recording the same invoice, and the system's job is to flag it for a
        # human, not to refuse it.
        #
        # As a UNIQUE constraint this made that impossible. run_pipeline
        # detected the duplicate, attached a DUPLICATE_INVOICE error, set
        # duplicate_of and forced review - and then crashed on INSERT, leaving
        # the document stuck in PROCESSING and the reviewer with nothing to
        # look at. Duplicate detection lives in the application layer, where it
        # can explain itself; the index is here to keep that lookup fast.
        Index("ix_invoices_vendor_invoice_number", "vendor_gstin", "invoice_number"),
    )


class LineItem(Base):
    __tablename__ = "line_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    position: Mapped[int] = mapped_column(Integer)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    hsn_sac: Mapped[str | None] = mapped_column(String(10), nullable=True)
    quantity: Mapped[Decimal | None] = mapped_column(Numeric(12, 3), nullable=True)
    unit_price: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    tax_rate: Mapped[Decimal | None] = mapped_column(Numeric(5, 2), nullable=True)
    amount: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    category: Mapped[str | None] = mapped_column(String(50), nullable=True)

    document: Mapped[Document] = relationship(back_populates="line_items")


class ValidationIssue(Base):
    __tablename__ = "validation_issues"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    rule: Mapped[str] = mapped_column(String(48), index=True)
    severity: Mapped[str] = mapped_column(String(10))
    message: Mapped[str] = mapped_column(Text)
    fields: Mapped[list | None] = mapped_column(JSON, nullable=True)

    document: Mapped[Document] = relationship(back_populates="issues")


class Review(Base):
    """A human correction. Also the next training example."""

    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    field: Mapped[str] = mapped_column(String(64))
    old_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    new_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewer: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Distinguishes "the model was wrong" from "the model was right" - only the
    # former is useful as a training signal.
    was_wrong: Mapped[bool] = mapped_column(Boolean, default=True)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    document: Mapped[Document] = relationship(back_populates="reviews")
