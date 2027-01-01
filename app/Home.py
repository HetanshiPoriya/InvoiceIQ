"""InvoiceIQ Streamlit front end.

    streamlit run app/Home.py

Talks to the FastAPI backend over HTTP, so the UI holds no pipeline logic -
the API and the CLI see exactly the same behaviour.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import API_URL, check_api, status_badge  # noqa: E402

st.set_page_config(page_title="InvoiceIQ", page_icon="📄", layout="wide")

st.title("InvoiceIQ")
st.caption("Invoice and receipt extraction with Document AI - GST-aware, human in the loop.")

health = check_api()
if health:
    left, middle, right = st.columns(3)
    left.metric("Documents", health["documents"])
    middle.metric("Extraction engine", health["engine"])
    right.metric("OCR", health["ocr_engine"])

    st.subheader("Engines")
    for name, ready in health["engines_available"].items():
        state = "ready" if ready else "not available (no checkpoint / extra not installed)"
        st.write(f"- **{name}** - {state}")

    try:
        stats = st.session_state.get("_status_counts")
        if stats is None:
            from common import api_get

            stats = api_get("/stats/statuses")
            st.session_state["_status_counts"] = stats
        if stats["total"]:
            st.subheader("Inbox")
            st.metric("Auto-approve rate", f"{stats['auto_approve_rate']:.1%}")
            st.markdown(
                " ".join(
                    f"{status_badge(status)} {count}" for status, count in stats["counts"].items()
                ),
                unsafe_allow_html=True,
            )
    except Exception:
        pass

st.divider()
st.markdown(
    f"""
**How it works**

1. **Upload** a PDF or a phone photo. Digital PDFs use their text layer; scans
   and photos are deskewed, flattened and OCR'd.
2. **Extract** with the configured engine - a rules baseline, a fine-tuned
   LayoutLMv3 or Donut, or a zero-shot VLM.
3. **Validate** the GST arithmetic: GSTIN checksum, CGST+SGST vs IGST, tax
   amounts, line sums, totals, the amount in words.
4. **Review** anything doubtful, then **export** to Excel, CSV or Tally.

API: {API_URL}/docs
"""
)
