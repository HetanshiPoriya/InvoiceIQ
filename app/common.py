"""Shared helpers for the Streamlit pages: API access and field highlighting."""

from __future__ import annotations

import os
from typing import Any

import streamlit as st

API_URL = os.environ.get("INVOICEIQ_API_URL", "http://localhost:8000").rstrip("/")

STATUS_BADGES = {
    "AUTO_APPROVED": ("Auto-approved", "#16a34a"),
    "APPROVED": ("Approved", "#0d9488"),
    "NEEDS_REVIEW": ("Needs review", "#f59e0b"),
    "QUEUED": ("Queued", "#6b7280"),
    "PROCESSING": ("Processing", "#3b82f6"),
    "REJECTED": ("Rejected", "#dc2626"),
    "FAILED": ("Failed", "#991b1b"),
}

HEADER_FIELDS = (
    "vendor_name",
    "vendor_gstin",
    "vendor_address",
    "buyer_name",
    "buyer_gstin",
    "invoice_number",
    "invoice_date",
    "due_date",
    "place_of_supply",
    "subtotal",
    "discount",
    "cgst",
    "sgst",
    "igst",
    "cess",
    "round_off",
    "total",
    "amount_in_words",
)
MONEY_FIELDS = ("subtotal", "discount", "cgst", "sgst", "igst", "cess", "round_off", "total")


def api_get(path: str, **params) -> Any:
    import requests

    response = requests.get(f"{API_URL}{path}", params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def api_get_bytes(path: str, **params) -> bytes:
    import requests

    response = requests.get(f"{API_URL}{path}", params=params, timeout=120)
    response.raise_for_status()
    return response.content


def api_post_files(path: str, files: list, **params) -> Any:
    import requests

    response = requests.post(
        f"{API_URL}{path}",
        files=[
            ("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in files
        ],
        params=params,
        timeout=300,
    )
    response.raise_for_status()
    return response.json()


def api_put(path: str, payload: dict) -> Any:
    import requests

    response = requests.put(f"{API_URL}{path}", json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


def api_post(path: str, **params) -> Any:
    import requests

    response = requests.post(f"{API_URL}{path}", params=params, timeout=300)
    response.raise_for_status()
    return response.json()


def api_delete(path: str) -> int:
    import requests

    return requests.delete(f"{API_URL}{path}", timeout=60).status_code


def check_api() -> dict | None:
    """Show a clear message instead of a traceback when the API is not up."""
    try:
        return api_get("/health")
    except Exception as exc:
        st.error(
            f"Cannot reach the API at {API_URL} ({exc}).\n\n"
            "Start it with: `uvicorn invoiceiq.api.main:app --reload`"
        )
        return None


def status_badge(status: str) -> str:
    label, colour = STATUS_BADGES.get(status, (status, "#6b7280"))
    return (
        f"<span style='background:{colour};color:#fff;padding:2px 8px;"
        f"border-radius:10px;font-size:0.78rem;white-space:nowrap'>{label}</span>"
    )


def confidence_colour(
    confidence: float, review_threshold: float = 0.70, approve_threshold: float = 0.90
) -> str:
    if confidence >= approve_threshold:
        return "#16a34a"
    if confidence >= review_threshold:
        return "#f59e0b"
    return "#dc2626"


def field_colour(name: str) -> str:
    """Per-field highlight colour, mirroring configs/labels.yaml."""
    palette = {
        "vendor_name": "#2563eb",
        "vendor_gstin": "#1d4ed8",
        "vendor_address": "#60a5fa",
        "buyer_name": "#7c3aed",
        "buyer_gstin": "#9333ea",
        "invoice_number": "#db2777",
        "invoice_date": "#e11d48",
        "place_of_supply": "#f59e0b",
        "subtotal": "#0d9488",
        "cgst": "#059669",
        "sgst": "#10b981",
        "igst": "#34d399",
        "total": "#16a34a",
    }
    return palette.get(name, "#f59e0b")


def draw_fields(
    image, extraction: dict, flagged: set[str] | None = None, review_threshold: float = 0.70
):
    """Draw a labelled box over every extracted field.

    Low-confidence fields are drawn in red, so a reviewer can see at a glance
    *where* on the page the doubt is rather than hunting through a form.
    """
    from PIL import ImageDraw

    flagged = flagged or set()
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)

    def box(name: str, field: dict) -> None:
        bbox = field.get("bbox")
        if not bbox:
            return
        confidence = float(field.get("confidence") or 0)
        colour = (
            "#dc2626" if (confidence < review_threshold or name in flagged) else field_colour(name)
        )
        draw.rectangle(bbox, outline=colour, width=3)
        label = f"{name} {confidence:.2f}"
        text_y = max(bbox[1] - 15, 0)
        draw.rectangle([bbox[0], text_y, bbox[0] + 8 * len(label), text_y + 14], fill=colour)
        draw.text((bbox[0] + 3, text_y + 1), label, fill="#ffffff")

    for name, field in extraction.items():
        if isinstance(field, dict) and "confidence" in field:
            box(name, field)
    for index, item in enumerate(extraction.get("line_items") or []):
        for key, field in item.items():
            if isinstance(field, dict) and field.get("bbox"):
                box(f"{index + 1}.{key}", field)

    return canvas


def money(value: Any) -> str:
    if value in (None, ""):
        return "-"
    try:
        return f"₹{float(value):,.2f}"
    except (TypeError, ValueError):
        return str(value)


def page_header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.caption(subtitle)
