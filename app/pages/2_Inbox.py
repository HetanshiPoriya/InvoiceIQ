"""Inbox: every document with its status, confidence and issue count."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import api_get, check_api, money, page_header, status_badge  # noqa: E402

st.set_page_config(page_title="Inbox - InvoiceIQ", page_icon="📥", layout="wide")
page_header("Inbox", "Auto-approved documents need nothing; the rest need a look.")

if not check_api():
    st.stop()

STATUSES = ("", "NEEDS_REVIEW", "AUTO_APPROVED", "APPROVED", "REJECTED", "FAILED", "QUEUED")

left, middle, right = st.columns([2, 2, 1])
status_filter = left.selectbox("Status", STATUSES, format_func=lambda s: s or "All")
vendor = middle.text_input("Vendor contains")
limit = right.number_input("Rows", 10, 500, 100, step=10)

params: dict = {"limit": int(limit)}
if status_filter:
    params["status"] = status_filter
if vendor:
    params["vendor"] = vendor

payload = api_get("/documents", **params)
documents = payload["documents"]

if not documents:
    st.info("Nothing here yet. Upload some invoices first.")
    st.stop()

counts: dict[str, int] = {}
for document in documents:
    counts[document["status"]] = counts.get(document["status"], 0) + 1
st.markdown(
    " ".join(f"{status_badge(s)} {c}" for s, c in sorted(counts.items())),
    unsafe_allow_html=True,
)

st.dataframe(
    [
        {
            "Status": d["status"],
            "File": d["filename"],
            "Vendor": d["vendor_name"] or "-",
            "GSTIN": d["vendor_gstin"] or "-",
            "Invoice no": d["invoice_number"] or "-",
            "Date": d["invoice_date"] or "-",
            "Total": money(d["total"]),
            "Conf": round(d["confidence"] or 0, 2),
            "Errors": d["error_count"],
            "Issues": d["issue_count"],
            "ms": d["processing_ms"],
            "id": d["id"],
        }
        for d in documents
    ],
    width="stretch",
    hide_index=True,
)

st.caption(f"{payload['total']} document(s) in total.")

selected = st.selectbox(
    "Open in Review",
    [d["id"] for d in documents],
    format_func=lambda i: next(
        f"{d['filename']} - {d['status']}" for d in documents if d["id"] == i
    ),
)
if st.button("Review this document", type="primary"):
    st.session_state["review_document_id"] = selected
    st.switch_page("pages/3_Review.py")
