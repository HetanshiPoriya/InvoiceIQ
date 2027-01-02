"""Email ingestion, driven by an in-memory mailbox.

No account, no credentials and no network: everything that touches a server is
behind the Mailbox protocol, which is the point of having it.
"""

from __future__ import annotations

from email.message import EmailMessage

import pytest

from invoiceiq.mailbox import (
    MAX_ATTACHMENTS_PER_MESSAGE,
    extract_attachments,
    ingest_mailbox,
)


class FakeMailbox:
    """An in-memory Mailbox. Records what was marked seen."""

    def __init__(self, messages):
        self.messages = list(enumerate(messages))
        self.seen: list[str] = []

    def fetch_unseen(self, limit=50):
        return [(str(uid), msg) for uid, msg in self.messages[:limit]]

    def mark_seen(self, uid):
        self.seen.append(uid)


def message_with(attachments, subject="Invoice for December", body="Please find attached."):
    """An ordinary email: a text body plus zero or more attachments."""
    message = EmailMessage()
    message["From"] = "accounts@vendor.example"
    message["Subject"] = subject
    message["Message-ID"] = f"<{subject.replace(' ', '-')}@vendor.example>"
    message.set_content(body)
    for filename, data, (maintype, subtype) in attachments:
        message.add_attachment(data, maintype=maintype, subtype=subtype, filename=filename)
    return message


def pdf_bytes(sample_pdf):
    return sample_pdf.read_bytes()


def test_extract_skips_the_body_and_takes_the_attachment(sample_pdf):
    message = message_with([("invoice.pdf", pdf_bytes(sample_pdf), ("application", "pdf"))])
    found = extract_attachments(message, uid="1")

    assert [a.filename for a in found] == ["invoice.pdf"]
    assert found[0].sender == "accounts@vendor.example"
    assert found[0].subject == "Invoice for December"


def test_a_message_with_no_attachments_yields_nothing():
    assert extract_attachments(message_with([]), uid="1") == []


def test_attachment_count_is_capped(sample_pdf):
    """One sender must not be able to turn a single poll into thousands of
    documents."""
    data = pdf_bytes(sample_pdf)
    many = [(f"invoice_{i}.pdf", data, ("application", "pdf")) for i in range(25)]
    found = extract_attachments(message_with(many), uid="1")
    assert len(found) == MAX_ATTACHMENTS_PER_MESSAGE


def test_ingest_submits_an_invoice_and_marks_the_message_seen(api_client, sample_pdf):
    """End to end through the same path an upload takes."""
    from invoiceiq.db import session_scope
    from invoiceiq.storage import get_storage

    mailbox = FakeMailbox(
        [message_with([("invoice.pdf", pdf_bytes(sample_pdf), ("application", "pdf"))])]
    )
    with session_scope() as session:
        report = ingest_mailbox(mailbox, session, get_storage())

    assert report.messages_seen == 1
    assert report.ingested == 1
    assert mailbox.seen == ["0"]

    listed = api_client.get("/documents").json()["documents"]
    assert [d["filename"] for d in listed] == ["invoice.pdf"]


def test_the_same_invoice_twice_is_deduplicated(api_client, sample_pdf):
    """Re-sent mail and "reply all" both mean the same PDF arrives twice."""
    from invoiceiq.db import session_scope
    from invoiceiq.storage import get_storage

    data = pdf_bytes(sample_pdf)
    mailbox = FakeMailbox(
        [
            message_with([("invoice.pdf", data, ("application", "pdf"))], subject="Invoice"),
            message_with(
                [("invoice-copy.pdf", data, ("application", "pdf"))], subject="Fwd Invoice"
            ),
        ]
    )
    with session_scope() as session:
        report = ingest_mailbox(mailbox, session, get_storage())

    assert report.ingested == 1
    assert len(report.duplicates) == 1
    assert len(api_client.get("/documents").json()["documents"]) == 1


def test_non_documents_are_rejected_not_crashed_on(api_client, sample_pdf):
    """Logos and signature images are attached to perfectly ordinary mail, and
    must not stop the invoice in the same message from being ingested."""
    from invoiceiq.db import session_scope
    from invoiceiq.storage import get_storage

    mailbox = FakeMailbox(
        [
            message_with(
                [
                    ("signature.txt", b"-- \nRegards, Accounts", ("text", "plain")),
                    ("invoice.pdf", pdf_bytes(sample_pdf), ("application", "pdf")),
                ]
            )
        ]
    )
    with session_scope() as session:
        report = ingest_mailbox(mailbox, session, get_storage())

    assert report.ingested == 1
    assert [name for name, _ in report.rejected] == ["signature.txt"]


def test_a_mislabelled_pdf_is_still_accepted(api_client, sample_pdf):
    """Senders routinely label PDFs as octet-stream; the magic bytes decide."""
    from invoiceiq.db import session_scope
    from invoiceiq.storage import get_storage

    mailbox = FakeMailbox(
        [message_with([("invoice.dat", pdf_bytes(sample_pdf), ("application", "octet-stream"))])]
    )
    with session_scope() as session:
        report = ingest_mailbox(mailbox, session, get_storage())

    assert report.ingested == 1


def test_an_executable_named_like_an_invoice_is_rejected(api_client):
    """The filename is not evidence of anything."""
    from invoiceiq.db import session_scope
    from invoiceiq.storage import get_storage

    mailbox = FakeMailbox(
        [message_with([("invoice.pdf", b"MZ\x90\x00" + b"\x00" * 200, ("application", "pdf"))])]
    )
    with session_scope() as session:
        report = ingest_mailbox(mailbox, session, get_storage())

    assert report.ingested == 0
    assert report.rejected and "not a PDF" in report.rejected[0][1]


def test_oversized_attachments_are_rejected(api_client, monkeypatch):
    from invoiceiq import config
    from invoiceiq.db import session_scope
    from invoiceiq.storage import get_storage

    monkeypatch.setenv("INVOICEIQ_MAX_FILE_MB", "1")
    config.get_settings.cache_clear()
    try:
        oversized = b"%PDF-1.4\n" + b"0" * (2 * 1024 * 1024)
        mailbox = FakeMailbox([message_with([("big.pdf", oversized, ("application", "pdf"))])])
        with session_scope() as session:
            report = ingest_mailbox(mailbox, session, get_storage())
        assert report.ingested == 0
        assert "exceeds" in report.rejected[0][1]
    finally:
        config.get_settings.cache_clear()


def test_imap_refuses_to_start_without_credentials(monkeypatch):
    """Failing loudly beats silently polling nothing."""
    from invoiceiq.mailbox import ImapMailbox

    for name in ("HOST", "USER", "PASSWORD"):
        monkeypatch.delenv(f"INVOICEIQ_IMAP_{name}", raising=False)
    with pytest.raises(RuntimeError, match="IMAP is not configured"):
        ImapMailbox()


def test_report_serialises_for_the_cli_and_api():
    from invoiceiq.mailbox import IngestReport

    report = IngestReport(messages_seen=2, attachments_found=3)
    report.accepted.append("doc-1")
    report.rejected.append(("logo.png", "not a PDF or a supported image"))
    payload = report.as_dict()

    assert payload["ingested"] == 1
    assert payload["rejected"] == [
        {"filename": "logo.png", "reason": "not a PDF or a supported image"}
    ]


def test_attachment_filename_never_reaches_the_filesystem(api_client, sample_pdf):
    """A path-traversal filename must not escape the storage directory."""
    from invoiceiq.db import session_scope
    from invoiceiq.storage import get_storage

    nasty = "../../../../etc/passwd.pdf"
    mailbox = FakeMailbox([message_with([(nasty, pdf_bytes(sample_pdf), ("application", "pdf"))])])
    store = get_storage()
    with session_scope() as session:
        report = ingest_mailbox(mailbox, session, store)

    assert report.ingested == 1
    stored = store.path(report.accepted[0]).resolve()
    assert stored.name == "source.pdf"
    assert store.root.resolve() in stored.parents


def test_an_emailed_photo_is_stored_without_its_gps_coordinates(api_client):
    """An emailed photo carries the same EXIF an uploaded one does, and went
    down a separate storage call that had the same gap."""
    import io

    from PIL import Image
    from PIL.TiffImagePlugin import IFDRational

    from invoiceiq.db import session_scope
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
    assert b"TestPhone" in raw

    mailbox = FakeMailbox([message_with([("bill.jpg", raw, ("image", "jpeg"))])])
    store = get_storage()
    with session_scope() as session:
        report = ingest_mailbox(mailbox, session, store)

    assert report.ingested == 1
    stored = store.path(report.accepted[0])
    assert b"TestPhone" not in stored.read_bytes()
    assert not dict(Image.open(stored).getexif().get_ifd(0x8825))
