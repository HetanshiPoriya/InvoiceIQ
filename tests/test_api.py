"""API: upload, poll, review, export, delete."""

from __future__ import annotations


def upload(client, path, name="invoice.pdf"):
    with open(path, "rb") as fh:
        return client.post("/documents", files={"files": (name, fh.read(), "application/pdf")})


def test_health_reports_what_is_loaded(api_client):
    payload = api_client.get("/health").json()

    assert payload["status"] == "ok"
    assert payload["database"] is True
    assert payload["engine"] == "rules"
    assert payload["engines_available"]["rules"] is True


def test_upload_returns_202_and_a_document_id(api_client, sample_pdf):
    response = upload(api_client, sample_pdf)

    assert response.status_code == 202
    document = response.json()["documents"][0]
    assert document["id"]
    assert document["duplicate"] is False


def test_uploaded_document_is_processed_and_fetchable(api_client, sample_pdf):
    document_id = upload(api_client, sample_pdf).json()["documents"][0]["id"]

    result = api_client.get(f"/documents/{document_id}").json()
    assert result["status"] in {"AUTO_APPROVED", "NEEDS_REVIEW"}
    assert result["normalized"]["total"] == "3304.00"
    assert result["normalized"]["vendor_gstin"] == "27AAPFU0939F1ZV"
    assert len(result["normalized"]["line_items"]) == 2


def test_the_same_file_twice_is_flagged_as_a_duplicate(api_client, sample_pdf):
    """Dedupe by content hash, so a renamed copy is still the same scan."""
    first = upload(api_client, sample_pdf, "invoice.pdf").json()["documents"][0]
    second = upload(api_client, sample_pdf, "invoice_copy.pdf").json()["documents"][0]

    assert second["duplicate"] is True
    assert second["duplicate_of"] == first["id"]
    assert api_client.get("/documents").json()["total"] == 1


def test_invalid_file_type_is_rejected(api_client):
    response = api_client.post(
        "/documents", files={"files": ("notes.txt", b"hello", "text/plain")}
    )

    assert response.status_code == 400
    assert "not a PDF" in response.json()["detail"]


def test_unknown_document_returns_404(api_client):
    assert api_client.get("/documents/does-not-exist").status_code == 404


def test_unknown_engine_is_rejected(api_client, sample_pdf):
    with open(sample_pdf, "rb") as fh:
        response = api_client.post(
            "/documents",
            files={"files": ("invoice.pdf", fh.read(), "application/pdf")},
            params={"engine": "magic"},
        )

    assert response.status_code == 400


def test_page_image_is_served_for_the_review_ui(api_client, sample_pdf):
    document_id = upload(api_client, sample_pdf).json()["documents"][0]["id"]

    response = api_client.get(f"/documents/{document_id}/pages/0/image")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"


def test_review_applies_corrections_and_records_them(api_client, sample_pdf):
    """Corrections are both applied and kept: they are the next training set."""
    document_id = upload(api_client, sample_pdf).json()["documents"][0]["id"]

    response = api_client.put(
        f"/documents/{document_id}/review",
        json={
            "corrections": {"vendor_name": "Shree Ganesh Traders"},
            "reviewer": "tester",
            "approve": True,
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "APPROVED"
    assert response.json()["corrections_applied"] == 1

    result = api_client.get(f"/documents/{document_id}").json()
    assert result["normalized"]["vendor_name"] == "Shree Ganesh Traders"


def test_rejecting_a_document_sets_its_status(api_client, sample_pdf):
    document_id = upload(api_client, sample_pdf).json()["documents"][0]["id"]

    response = api_client.put(
        f"/documents/{document_id}/review", json={"corrections": {}, "approve": False}
    )
    assert response.json()["status"] == "REJECTED"


def test_documents_can_be_filtered_by_status(api_client, sample_pdf):
    upload(api_client, sample_pdf)

    listed = api_client.get("/documents", params={"status": "NEEDS_REVIEW"}).json()
    assert all(d["status"] == "NEEDS_REVIEW" for d in listed["documents"])


def test_stats_reflect_approved_documents_only(api_client, sample_pdf):
    document_id = upload(api_client, sample_pdf).json()["documents"][0]["id"]

    # Before approval, nothing is reportable.
    assert api_client.get("/stats/spend", params={"group_by": "vendor"}).json() == []

    api_client.put(f"/documents/{document_id}/review", json={"corrections": {}, "approve": True})

    spend = api_client.get("/stats/spend", params={"group_by": "vendor"}).json()
    assert len(spend) == 1
    assert spend[0]["total"] == "3304.00"

    gst = api_client.get("/stats/gst").json()
    assert gst[0]["month"] == "2026-12"
    # ITC available is the tax actually paid to the supplier: 252 + 252.
    assert gst[0]["itc_available"] == "504.00"


def test_excel_export_is_a_real_workbook(api_client, sample_pdf):
    document_id = upload(api_client, sample_pdf).json()["documents"][0]["id"]
    api_client.put(f"/documents/{document_id}/review", json={"corrections": {}, "approve": True})

    response = api_client.get("/export", params={"format": "xlsx"})
    assert response.status_code == 200
    assert response.content[:2] == b"PK"  # xlsx is a zip archive

    import io

    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(response.content))
    assert workbook.sheetnames == ["Invoices", "Line Items", "GST Summary"]

    invoices = workbook["Invoices"]
    headers = [cell.value for cell in invoices[1]]
    total_column = headers.index("Total") + 1
    total_cell = invoices.cell(row=2, column=total_column)
    # Numbers must be numbers, or the accountant cannot sum the column.
    assert isinstance(total_cell.value, int | float)
    assert float(total_cell.value) == 3304.0


def test_tally_export_uses_tally_column_names(api_client, sample_pdf):
    document_id = upload(api_client, sample_pdf).json()["documents"][0]["id"]
    api_client.put(f"/documents/{document_id}/review", json={"corrections": {}, "approve": True})

    body = api_client.get("/export", params={"format": "tally"}).text
    assert "Supplier GSTIN/UIN" in body
    assert "14-12-2026" in body  # Tally reads DD-MM-YYYY


def test_delete_removes_the_document_and_its_files(api_client, sample_pdf):
    """Deletion must be real: these files hold business and personal data."""
    document_id = upload(api_client, sample_pdf).json()["documents"][0]["id"]

    from invoiceiq.storage import get_storage

    storage = get_storage()
    assert storage.exists(document_id)

    assert api_client.delete(f"/documents/{document_id}").status_code == 204
    assert api_client.get(f"/documents/{document_id}").status_code == 404
    assert not storage.exists(document_id)
