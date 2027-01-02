"""The reporting and active-learning endpoints."""

from __future__ import annotations

import pytest


def approve(api_client, sample_pdf, **corrections):
    upload = api_client.post(
        "/documents", files={"files": ("inv.pdf", sample_pdf.read_bytes(), "application/pdf")}
    )
    document_id = upload.json()["documents"][0]["id"]
    api_client.put(
        f"/documents/{document_id}/review",
        json={"corrections": corrections, "approve": True},
    )
    return document_id


def test_health_publishes_the_thresholds_the_ui_highlights_against(api_client):
    """Regression: the review UI read a key /health never returned, so a
    configured INVOICEIQ_FIELD_REVIEW was silently ignored."""
    thresholds = api_client.get("/health").json()["thresholds"]
    assert set(thresholds) == {"auto_approve", "field_review", "vlm_fallback"}
    assert all(0.0 <= value <= 1.0 for value in thresholds.values())


def test_health_reflects_a_configured_threshold(api_client, monkeypatch):
    from invoiceiq import config

    monkeypatch.setenv("INVOICEIQ_FIELD_REVIEW", "0.55")
    config.get_settings.cache_clear()
    try:
        assert api_client.get("/health").json()["thresholds"]["field_review"] == 0.55
    finally:
        config.get_settings.cache_clear()


def test_spend_by_category_is_populated(api_client, sample_pdf):
    """The category column exists and the dashboard groups by it, so something
    has to fill it."""
    approve(api_client, sample_pdf)
    rows = api_client.get("/stats/spend", params={"group_by": "category"}).json()
    assert [row["key"] for row in rows] == ["Office Supplies"]
    assert rows[0]["invoices"] == 1


def test_correction_stats_rank_the_fields_humans_fix(api_client, sample_pdf):
    approve(api_client, sample_pdf, vendor_address="12 MG Road, Pune 411001")
    rows = api_client.get("/stats/corrections").json()
    assert rows and rows[0]["field"] == "vendor_address"
    assert rows[0]["corrections"] == 1


def test_training_data_is_downloadable_jsonl(api_client, sample_pdf):
    import json

    approve(api_client, sample_pdf, vendor_address="12 MG Road, Pune 411001")
    response = api_client.get("/training-data")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert "attachment" in response.headers["content-disposition"]

    records = [json.loads(line) for line in response.text.splitlines() if line]
    assert len(records) == 1
    assert records[0]["field"] == "vendor_address"
    assert records[0]["new_value"] == "12 MG Road, Pune 411001"


def test_training_data_is_empty_but_valid_with_no_reviews(api_client):
    response = api_client.get("/training-data")
    assert response.status_code == 200
    assert response.text == ""


def test_vendors_endpoint_is_empty_before_anything_is_approved(api_client):
    assert api_client.get("/vendors").json() == []


def test_ask_rejects_an_empty_question(api_client):
    assert api_client.get("/ask", params={"q": ""}).status_code == 422


@pytest.mark.parametrize(
    "question",
    [
        "total spend in 2026-27",
        "spend in 2026-13",
        "spend in 0000-01",
        "spend in 9999-99",
        "itc for FY 0000",
        "?!@#$%^&*()",
        "SELECT * FROM invoices",
    ],
)
def test_ask_never_returns_a_server_error(api_client, question):
    """A question it cannot make sense of must come back as an answer saying
    so, not as a 500.

    "spend in 2026-27" is a financial year written the way people write it, and
    it used to raise "month must be in 1..12" straight out of the endpoint.
    """
    response = api_client.get("/ask", params={"q": question})
    assert response.status_code < 500, response.text
