"""Upload page: drag in files, choose an engine, watch them process."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import api_get, api_post_files, check_api, money, page_header, status_badge  # noqa: E402

st.set_page_config(page_title="Upload - InvoiceIQ", page_icon="📤", layout="wide")
page_header("Upload", "PDFs or photos. Multi-page PDFs and batches are fine.")

health = check_api()
if not health:
    st.stop()

engines = [name for name, ready in health["engines_available"].items() if ready]
engine = st.selectbox(
    "Extraction engine",
    engines,
    index=engines.index(health["engine"]) if health["engine"] in engines else 0,
    help="Only engines with a loadable checkpoint are listed.",
)

files = st.file_uploader(
    "Invoices",
    type=["pdf", "png", "jpg", "jpeg", "webp", "tif", "tiff"],
    accept_multiple_files=True,
)

if files and st.button(f"Process {len(files)} file(s)", type="primary"):
    with st.spinner("Uploading..."):
        response = api_post_files("/documents", files, engine=engine)
    uploaded = response["documents"]

    st.success(f"Accepted {len(uploaded)} file(s).")
    progress = st.progress(0.0)
    rows = st.empty()

    # Processing is asynchronous, so poll until every document leaves the queue.
    pending = {d["id"] for d in uploaded if not d["duplicate"]}
    deadline = time.time() + 300
    while pending and time.time() < deadline:
        done = set()
        for document_id in pending:
            try:
                result = api_get(f"/documents/{document_id}")
            except Exception:
                continue
            if result["status"] not in {"QUEUED", "PROCESSING"}:
                done.add(document_id)
        pending -= done
        progress.progress(1 - len(pending) / max(len(uploaded), 1))
        if pending:
            time.sleep(1.0)
    progress.progress(1.0)

    table = []
    for document in uploaded:
        try:
            result = api_get(f"/documents/{document['id']}")
        except Exception:
            continue
        table.append(
            {
                "File": document["filename"],
                "Status": result["status"],
                "Duplicate": "yes" if document["duplicate"] else "",
                "Vendor": result["normalized"].get("vendor_name") or "-",
                "Invoice no": result["normalized"].get("invoice_number") or "-",
                "Total": money(result["normalized"].get("total")),
                "Confidence": f"{result['overall_confidence']:.2f}",
                "Issues": len(result["issues"]),
                "ms": result["processing_ms"],
            }
        )
    rows.dataframe(table, width="stretch", hide_index=True)
    st.markdown(
        " ".join(status_badge(row["Status"]) for row in table), unsafe_allow_html=True
    )
    st.info("Open **Inbox** to review anything flagged.")
