"""Invoices: the approved data, searchable, with export buttons."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import api_get, api_get_bytes, check_api, money, page_header  # noqa: E402

st.set_page_config(page_title="Invoices - InvoiceIQ", page_icon="📊", layout="wide")
page_header("Invoices", "Approved and auto-approved documents only.")

if not check_api():
    st.stop()

left, middle, right = st.columns(3)
vendor = left.text_input("Vendor contains")
date_from = middle.date_input("From", value=None, format="DD/MM/YYYY")
date_to = right.date_input("To", value=None, format="DD/MM/YYYY")

params: dict = {"limit": 500}
if vendor:
    params["vendor"] = vendor
if isinstance(date_from, date):
    params["date_from"] = date_from.isoformat()
if isinstance(date_to, date):
    params["date_to"] = date_to.isoformat()

documents = [
    d
    for d in api_get("/documents", **params)["documents"]
    if d["status"] in {"APPROVED", "AUTO_APPROVED"}
]

if not documents:
    st.info("No approved invoices yet - approve some in Review.")
    st.stop()

total = sum(float(d["total"] or 0) for d in documents)
metric_left, metric_mid, metric_right = st.columns(3)
metric_left.metric("Invoices", len(documents))
metric_mid.metric("Total value", money(total))
metric_right.metric("Vendors", len({d["vendor_gstin"] for d in documents if d["vendor_gstin"]}))

st.dataframe(
    [
        {
            "Date": d["invoice_date"] or "-",
            "Vendor": d["vendor_name"] or "-",
            "GSTIN": d["vendor_gstin"] or "-",
            "Invoice no": d["invoice_number"] or "-",
            "Total": money(d["total"]),
            "Status": d["status"],
        }
        for d in documents
    ],
    width="stretch",
    hide_index=True,
)

st.subheader("Export")
export_params = {k: v for k, v in params.items() if k.startswith("date_")}

columns = st.columns(4)
EXPORTS = (
    (
        "Excel (.xlsx)",
        "xlsx",
        "invoiceiq_export.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ),
    ("Invoices CSV", "csv", "invoices.csv", "text/csv"),
    ("Line items CSV", "items_csv", "line_items.csv", "text/csv"),
    ("Tally CSV", "tally", "tally_purchases.csv", "text/csv"),
)
for column, (label, fmt, filename, mime) in zip(columns, EXPORTS, strict=True):
    with column:
        if st.button(label):
            st.session_state[f"export_{fmt}"] = api_get_bytes(
                "/export", format=fmt, **export_params
            )
        if st.session_state.get(f"export_{fmt}"):
            st.download_button(
                f"Download {filename}",
                st.session_state[f"export_{fmt}"],
                file_name=filename,
                mime=mime,
                key=f"dl_{fmt}",
            )
