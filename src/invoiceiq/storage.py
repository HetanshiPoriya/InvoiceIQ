"""File storage for uploaded documents.

Files are stored under a random document id, never the user's filename: an
uploaded name can contain path separators, and trusting it is how a service
ends up writing outside its own directory. The original name is kept in the
database for display only.

Local disk here; the same interface maps onto S3/MinIO by swapping the class.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from invoiceiq.config import get_settings


class LocalStorage:
    """Store documents and rendered page images on local disk."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root or get_settings().storage_dir)

    def _document_dir(self, document_id: str) -> Path:
        safe = self._safe_id(document_id)
        return self.root / safe[:2] / safe  # shard by prefix to keep directories small

    @staticmethod
    def _safe_id(document_id: str) -> str:
        """Reject anything that is not a plain identifier."""
        safe = "".join(c for c in document_id if c.isalnum() or c in "-_")
        if not safe or safe != document_id:
            raise ValueError(f"unsafe document id {document_id!r}")
        return safe

    def save(self, document_id: str, data: bytes, suffix: str = "") -> Path:
        directory = self._document_dir(document_id)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"source{suffix}"
        path.write_bytes(data)
        return path

    def path(self, document_id: str) -> Path:
        """Path of the stored source file."""
        directory = self._document_dir(document_id)
        candidates = sorted(directory.glob("source*"))
        if not candidates:
            raise FileNotFoundError(f"no stored file for document {document_id}")
        return candidates[0]

    def exists(self, document_id: str) -> bool:
        try:
            self.path(document_id)
        except (FileNotFoundError, ValueError):
            return False
        return True

    def save_page_image(self, document_id: str, page: int, image) -> Path:
        """Cache a rendered page so the review UI need not re-render the PDF."""
        directory = self._document_dir(document_id) / "pages"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"page_{page:03d}.png"
        image.save(path, format="PNG")
        return path

    def page_image_path(self, document_id: str, page: int) -> Path:
        path = self._document_dir(document_id) / "pages" / f"page_{page:03d}.png"
        if not path.exists():
            raise FileNotFoundError(f"no cached image for page {page} of {document_id}")
        return path

    def delete(self, document_id: str) -> None:
        """Remove the source file and every rendered page.

        Deletion has to be real: an invoice carries business and personal data,
        and DELETE /documents/{id} promising more than it does would be the
        worst kind of bug in this system.
        """
        directory = self._document_dir(document_id)
        if directory.exists():
            shutil.rmtree(directory, ignore_errors=True)

    def usage_bytes(self) -> int:
        if not self.root.exists():
            return 0
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())


_STORAGE: LocalStorage | None = None


def get_storage() -> LocalStorage:
    global _STORAGE
    if _STORAGE is None:
        _STORAGE = LocalStorage()
    return _STORAGE
