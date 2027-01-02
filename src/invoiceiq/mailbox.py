"""Ingest invoices that arrive as email attachments.

Most invoices are emailed, not uploaded, so a system that only accepts uploads
makes someone download and re-upload every bill. This module closes that gap:
it reads unseen messages from an IMAP mailbox, takes the attachments that are
really PDFs or images, and submits them through exactly the same path an
upload takes - magic-byte check, SHA-256 dedupe, storage, queue.

Everything that touches the network sits behind the :class:`Mailbox` protocol,
so the ingestion logic is tested against an in-memory fake and needs no
account, no credentials and no network in CI. ``ImapMailbox`` is the only
part that talks to a server, and it is deliberately thin.

Security, because an inbox is the least trusted input a system has:

* **Attachments are never trusted by filename.** The MIME type the sender
  declares and the extension they chose are both ignored; ``check_file``
  sniffs the magic bytes, as it does for uploads.
* **Nothing is executed, expanded or followed.** No archives are unpacked, no
  links in the body are fetched, no HTML is rendered.
* **Bounded work per run.** Caps on messages per run and attachments per
  message stop one malicious or broken sender from filling the disk.
* **Mail is marked seen, never deleted.** The mailbox is somebody's record;
  this reads it and leaves it intact.
* **Credentials come from the environment only.** They are never written to
  config files in the repository.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from email.message import Message
from typing import TYPE_CHECKING, Any, Protocol

from invoiceiq.config import get_settings
from invoiceiq.document import UnreadableDocument
from invoiceiq.ingest import check_file, file_digest, strip_metadata

if TYPE_CHECKING:  # imaplib is imported lazily in ImapMailbox.__enter__
    import imaplib

logger = logging.getLogger(__name__)

#: Caps per run. An inbox is unbounded and a single sender should not be able
#: to turn one poll into thousands of documents.
MAX_MESSAGES = 50
MAX_ATTACHMENTS_PER_MESSAGE = 10


@dataclass
class Attachment:
    """One candidate file lifted off a message."""

    filename: str
    data: bytes
    message_id: str = ""
    sender: str = ""
    subject: str = ""


@dataclass
class IngestReport:
    """What one poll did, in enough detail to explain itself."""

    messages_seen: int = 0
    attachments_found: int = 0
    accepted: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)

    @property
    def ingested(self) -> int:
        return len(self.accepted)

    def as_dict(self) -> dict[str, Any]:
        return {
            "messages_seen": self.messages_seen,
            "attachments_found": self.attachments_found,
            "ingested": self.ingested,
            "accepted": list(self.accepted),
            "duplicates": list(self.duplicates),
            "rejected": [{"filename": name, "reason": why} for name, why in self.rejected],
        }


class Mailbox(Protocol):
    """The only thing that touches a mail server.

    Narrow on purpose: everything else in this module works against this, so
    the tests drive a fake and never open a socket.
    """

    def fetch_unseen(self, limit: int = MAX_MESSAGES) -> list[tuple[str, Message]]:
        """Return up to ``limit`` unread messages as ``(uid, message)``."""
        ...

    def mark_seen(self, uid: str) -> None:
        """Mark one message read, so the next poll skips it."""
        ...


def extract_attachments(
    message: Message,
    uid: str = "",
    max_attachments: int = MAX_ATTACHMENTS_PER_MESSAGE,
) -> list[Attachment]:
    """Pull candidate files out of one message.

    Inline parts with no filename are skipped - those are signatures, tracking
    pixels and the HTML body, not invoices. The declared content type is not
    consulted at all: senders routinely mislabel PDFs as
    ``application/octet-stream``, and a sender who labels something correctly
    has still told us nothing we should rely on.
    """
    sender = str(message.get("From", ""))
    subject = str(message.get("Subject", ""))
    found: list[Attachment] = []

    for part in message.walk():
        if part.is_multipart():
            continue
        filename = part.get_filename()
        if not filename:
            continue
        disposition = str(part.get("Content-Disposition", "")).lower()
        if "attachment" not in disposition and "inline" not in disposition:
            continue
        try:
            payload = part.get_payload(decode=True)
        except Exception as exc:  # a malformed part must not stop the run
            logger.warning("Undecodable attachment %r in %s: %s", filename, uid, exc)
            continue
        # decode=True yields bytes for a leaf part and None for a multipart one;
        # anything else means this is not an attachment we can store.
        if not isinstance(payload, bytes) or not payload:
            continue
        data = payload

        found.append(
            Attachment(
                # The name is kept for display only. It never reaches the
                # filesystem: storage writes to "source.pdf" under a random id.
                filename=filename,
                data=data,
                message_id=str(message.get("Message-ID", uid)),
                sender=sender,
                subject=subject,
            )
        )
        if len(found) >= max_attachments:
            logger.info(
                "Message %s has more than %d attachments; rest ignored", uid, max_attachments
            )
            break
    return found


def ingest_attachment(attachment: Attachment, session, store, engine: str | None = None):
    """Submit one attachment through the upload path.

    Returns ``(document_id, is_duplicate)``, or raises ``UnreadableDocument``
    if it is not a document we can read - which is the normal outcome for the
    signature images and logos attached to perfectly ordinary mail.
    """
    from invoiceiq.api.deps import dispatch_processing
    from invoiceiq.db import repo

    mime_type = check_file(attachment.filename, attachment.data)

    digest = file_digest(attachment.data)
    existing = repo.find_by_hash(session, digest)
    if existing is not None:
        return existing.id, True

    document = repo.create_document(
        session,
        filename=attachment.filename,
        sha256=digest,
        mime_type=mime_type,
        size_bytes=len(attachment.data),
    )
    suffix = ".pdf" if mime_type == "application/pdf" else ".img"
    # An emailed photo carries the same EXIF an uploaded one does.
    store.save(document.id, strip_metadata(attachment.data, mime_type), suffix=suffix)
    session.commit()

    dispatch_processing(document.id, engine)
    return document.id, False


def ingest_mailbox(
    mailbox: Mailbox,
    session,
    store,
    engine: str | None = None,
    limit: int = MAX_MESSAGES,
) -> IngestReport:
    """Poll ``mailbox`` once and submit every invoice attachment it finds.

    A message is marked seen only after its attachments have been handled, so
    a crash mid-run means the message is retried rather than lost. Because
    submission is deduplicated by SHA-256, retrying costs nothing.
    """
    report = IngestReport()

    for uid, message in mailbox.fetch_unseen(limit=limit):
        report.messages_seen += 1
        attachments = extract_attachments(message, uid)
        report.attachments_found += len(attachments)

        for attachment in attachments:
            try:
                document_id, duplicate = ingest_attachment(attachment, session, store, engine)
            except UnreadableDocument as exc:
                # Expected and common: logos, signatures, calendar invites.
                report.rejected.append((attachment.filename, str(exc)))
                continue
            except Exception as exc:  # one bad attachment must not end the run
                logger.exception("Failed to ingest %r", attachment.filename)
                report.rejected.append((attachment.filename, f"error: {exc}"))
                continue

            if duplicate:
                report.duplicates.append(document_id)
            else:
                report.accepted.append(document_id)

        mailbox.mark_seen(uid)

    return report


class ImapMailbox:
    """A real IMAP mailbox. The only code here that opens a socket.

    Credentials are read from the environment (``INVOICEIQ_IMAP_*``) and never
    from a config file in the repository. TLS is required: ``imaplib.IMAP4``
    without it would put the password on the wire in clear text.
    """

    def __init__(
        self,
        host: str | None = None,
        user: str | None = None,
        password: str | None = None,
        folder: str = "INBOX",
        port: int = 993,
    ) -> None:
        import os

        self.host = host or os.environ.get("INVOICEIQ_IMAP_HOST", "")
        self.user = user or os.environ.get("INVOICEIQ_IMAP_USER", "")
        self.password = password or os.environ.get("INVOICEIQ_IMAP_PASSWORD", "")
        self.folder = folder or os.environ.get("INVOICEIQ_IMAP_FOLDER", "INBOX")
        self.port = int(os.environ.get("INVOICEIQ_IMAP_PORT", port))
        self._connection: imaplib.IMAP4_SSL | None = None

        if not (self.host and self.user and self.password):
            raise RuntimeError(
                "IMAP is not configured. Set INVOICEIQ_IMAP_HOST, "
                "INVOICEIQ_IMAP_USER and INVOICEIQ_IMAP_PASSWORD. Use an app "
                "password, not your account password."
            )

    def __enter__(self) -> ImapMailbox:
        import imaplib

        self._connection = imaplib.IMAP4_SSL(self.host, self.port)
        self._connection.login(self.user, self.password)
        self._connection.select(self.folder)
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._connection is not None:
            try:
                self._connection.close()
                self._connection.logout()
            finally:
                self._connection = None

    def fetch_unseen(self, limit: int = MAX_MESSAGES) -> list[tuple[str, Message]]:
        import email

        if self._connection is None:
            raise RuntimeError("use ImapMailbox as a context manager")

        status, data = self._connection.search(None, "UNSEEN")
        if status != "OK" or not data or not data[0]:
            return []

        messages: list[tuple[str, Message]] = []
        for uid in data[0].split()[:limit]:
            # BODY.PEEK leaves the message unread: this class decides when a
            # message is seen, in ingest_mailbox, after its attachments are
            # handled - not as a side effect of reading it.
            status, payload = self._connection.fetch(uid, "(BODY.PEEK[])")
            if status != "OK" or not payload or not isinstance(payload[0], tuple):
                continue
            messages.append((uid.decode(), email.message_from_bytes(payload[0][1])))
        return messages

    def mark_seen(self, uid: str) -> None:
        if self._connection is not None:
            self._connection.store(uid, "+FLAGS", "\\Seen")


def poll_once(engine: str | None = None, limit: int = MAX_MESSAGES) -> IngestReport:
    """Open the configured mailbox, ingest one batch, close it."""
    from invoiceiq.db import session_scope
    from invoiceiq.storage import get_storage

    settings = get_settings()
    store = get_storage()
    with ImapMailbox() as mailbox, session_scope() as session:
        return ingest_mailbox(mailbox, session, store, engine or settings.engine, limit)
