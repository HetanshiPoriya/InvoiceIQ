"""InvoiceIQ: invoice and receipt extraction with Document AI.

Public entry points:
    from invoiceiq import process_document, get_settings
    from invoiceiq.schema import InvoiceResult
"""

from invoiceiq.config import get_gst_config, get_labels, get_settings

__version__ = "0.1.0"
__all__ = ["__version__", "get_settings", "get_gst_config", "get_labels", "process_document"]


def __getattr__(name: str):  # pragma: no cover - thin lazy re-export
    # Imported lazily so that `import invoiceiq` stays cheap and does not pull
    # in the pipeline (and therefore Pillow/OpenCV) unless it is actually used.
    if name == "process_document":
        from invoiceiq.pipeline import process_document

        return process_document
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
