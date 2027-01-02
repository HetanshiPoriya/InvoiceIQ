"""API: upload, poll, review, export, delete."""

from __future__ import annotations

from invoiceiq.schema import Status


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
    response = api_client.post("/documents", files={"files": ("notes.txt", b"hello", "text/plain")})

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


def test_a_rescan_of_the_same_invoice_is_flagged_not_refused(api_client, sample_pdf, broken_pdf):
    """Regression, found by running the app rather than the suite.

    A re-scan of paper already on file is a *different file* recording the
    *same invoice* - the case the existing duplicate test never covered,
    because it re-uploads the identical bytes and SHA-256 catches those before
    they reach the database.

    ``invoices`` carried a UNIQUE constraint on (vendor_gstin, invoice_number).
    The pipeline detected the duplicate, attached the error, set duplicate_of
    and forced review - and then crashed on INSERT, leaving the document stuck
    in PROCESSING and the reviewer with nothing to look at.
    """
    first = api_client.post(
        "/documents", files={"files": ("good.pdf", sample_pdf.read_bytes(), "application/pdf")}
    ).json()["documents"][0]["id"]

    response = api_client.post(
        "/documents", files={"files": ("rescan.pdf", broken_pdf.read_bytes(), "application/pdf")}
    )
    assert response.status_code == 202
    second = response.json()["documents"][0]["id"]
    assert second != first

    stored = api_client.get(f"/documents/{second}").json()
    assert stored["status"] == str(Status.NEEDS_REVIEW)
    rules = {issue["rule"] for issue in stored["issues"]}
    assert "DUPLICATE_INVOICE" in rules
    assert any(
        issue["severity"] == "ERROR"
        for issue in stored["issues"]
        if issue["rule"] == "DUPLICATE_INVOICE"
    )

    # Both documents are on file, and the second points at the first.
    listed = {d["id"]: d for d in api_client.get("/documents").json()["documents"]}
    assert len(listed) == 2
    assert listed[second]["duplicate_of"] == first
    assert listed[second]["status"] != "PROCESSING"


def test_a_duplicate_invoice_never_auto_approves(api_client, sample_pdf, broken_pdf):
    """A duplicate is an ERROR, and an ERROR must block auto-approval."""
    api_client.post(
        "/documents", files={"files": ("good.pdf", sample_pdf.read_bytes(), "application/pdf")}
    )
    second = api_client.post(
        "/documents", files={"files": ("rescan.pdf", broken_pdf.read_bytes(), "application/pdf")}
    ).json()["documents"][0]["id"]

    assert api_client.get(f"/documents/{second}").json()["status"] != str(Status.AUTO_APPROVED)


def test_an_uploaded_photo_is_stored_without_its_gps_coordinates(api_client):
    """The end-to-end version: the gap was in what reached the disk.

    ``_load_image`` always built the page image from raw pixels, so OCR never
    saw EXIF and every unit test passed. What was stored under the document id
    was the upload verbatim - an invoice photographed at home kept a home
    address in a field nobody reads.
    """
    import io

    from PIL import Image
    from PIL.TiffImagePlugin import IFDRational

    from invoiceiq.storage import get_storage

    img = Image.new("RGB", (80, 60), "white")
    exif = img.getexif()
    exif[0x010F] = "TestPhone"
    gps = exif.get_ifd(0x8825)
    gps[1] = "N"
    gps[2] = (IFDRational(19), IFDRational(4), IFDRational(0))
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", exif=exif)
    raw = buffer.getvalue()
    assert b"TestPhone" in raw, "fixture must carry the tag we are testing for"

    response = api_client.post("/documents", files={"files": ("holiday.jpg", raw, "image/jpeg")})
    assert response.status_code == 202
    document_id = response.json()["documents"][0]["id"]

    stored = get_storage().path(document_id)
    stored_bytes = stored.read_bytes()
    assert b"TestPhone" not in stored_bytes
    assert not dict(Image.open(stored).getexif().get_ifd(0x8825))
    assert Image.open(stored).size == (80, 60), "the photo itself must survive"
