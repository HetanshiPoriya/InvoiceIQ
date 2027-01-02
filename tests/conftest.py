"""Shared fixtures.

Every test runs against a temporary database and storage directory, so the
suite never touches a developer's real data and tests cannot see each other's
documents.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Point the database, storage and queue at a temporary, eager setup."""
    monkeypatch.setenv("INVOICEIQ_DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("INVOICEIQ_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("INVOICEIQ_EAGER", "true")
    monkeypatch.setenv("INVOICEIQ_ENGINE", "rules")
    # The suite must pass on the light install, which has no OCR backend. Every
    # test so far uploaded PDFs, which take the text-layer shortcut and never
    # reach OCR - so the paddle default went unnoticed until a test uploaded a
    # photo and got "PaddleOCR needs the 'ocr' extra" instead of its assertion.
    monkeypatch.setenv("INVOICEIQ_OCR_ENGINE", "none")

    from invoiceiq import config, storage
    from invoiceiq.db import session

    config.get_settings.cache_clear()
    session._reset_for_tests()
    storage._STORAGE = None

    yield tmp_path

    config.get_settings.cache_clear()
    session._reset_for_tests()
    storage._STORAGE = None


@pytest.fixture
def sample_pdf(tmp_path):
    """A digital PDF with a text layer and a correct GST invoice on it."""
    from pdf_builder import write_sample_invoice

    return write_sample_invoice(tmp_path / "sample_invoice.pdf")


@pytest.fixture
def broken_pdf(tmp_path):
    """The same invoice with a wrong grand total."""
    from pdf_builder import write_broken_invoice

    return write_broken_invoice(tmp_path / "broken_invoice.pdf")


@pytest.fixture
def api_client(isolated_env):
    from fastapi.testclient import TestClient

    from invoiceiq.api.main import app

    with TestClient(app) as client:
        yield client


@pytest.fixture
def good_invoice():
    """An arithmetically perfect normalized invoice, for rule tests."""
    from datetime import date
    from decimal import Decimal

    from invoiceiq.schema import NormalizedInvoice, NormalizedLineItem
    from invoiceiq.validation.words_to_number import number_to_words

    return NormalizedInvoice(
        vendor_name="Shree Ganesh Traders",
        vendor_gstin="27AAPFU0939F1ZV",
        buyer_gstin="27AACCA1234F1Z8",
        invoice_number="SGT/2026/0142",
        invoice_date=date(2026, 12, 14),
        place_of_supply="Maharashtra",
        line_items=[
            NormalizedLineItem(
                position=0,
                description="A4 Paper",
                quantity=Decimal("10"),
                unit_price=Decimal("250.00"),
                tax_rate=Decimal("18"),
                amount=Decimal("2500.00"),
            ),
            NormalizedLineItem(
                position=1,
                description="Stapler",
                quantity=Decimal("2"),
                unit_price=Decimal("150.00"),
                tax_rate=Decimal("18"),
                amount=Decimal("300.00"),
            ),
        ],
        subtotal=Decimal("2800.00"),
        cgst=Decimal("252.00"),
        sgst=Decimal("252.00"),
        igst=Decimal("0.00"),
        total=Decimal("3304.00"),
        amount_in_words=number_to_words(Decimal("3304.00")),
    )
