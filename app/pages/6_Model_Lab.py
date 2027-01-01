"""Model Lab: run every engine over one invoice and compare them side by side.

This page is experiment E1 made interactive, and it is the most honest demo in
the project: the same document, the same validation rules, four different
extractors, with accuracy, confidence and latency visible together. It is also
how you show that the rules baseline is not a strawman.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    HEADER_FIELDS,
    api_get,
    api_get_bytes,
    check_api,
    money,
    page_header,
)

st.set_page_config(page_title="Model Lab - InvoiceIQ", page_icon="🧪", layout="wide")
page_header("Model Lab", "One invoice, every engine, side by side.")

health = check_api()
if not health:
    st.stop()

documents = api_get("/documents", limit=200)["documents"]
if not documents:
    st.info("Upload a document first.")
    st.stop()

document_id = st.selectbox(
    "Document",
    [d["id"] for d in documents],
    format_func=lambda i: next(d["filename"] for d in documents if d["id"] == i),
)

available = [name for name, ready in health["engines_available"].items() if ready]
unavailable = [name for name, ready in health["engines_available"].items() if not ready]
chosen = st.multiselect("Engines", available, default=available)
if unavailable:
    st.caption(
        f"Not available: {', '.join(unavailable)} - no fine-tuned checkpoint, or the "
        "optional extra is not installed."
    )

if chosen and st.button("Run comparison", type="primary"):
    with st.spinner("Running every engine..."):
        payload = api_get(f"/documents/{document_id}/compare", engines=",".join(chosen))

    results = payload["results"]
    for name, message in payload["errors"].items():
        st.warning(f"**{name}**: {message}")

    if results:
        st.subheader("Summary")
        st.dataframe(
            [
                {
                    "Engine": name,
                    "Status": result["status"],
                    "Confidence": round(result["overall_confidence"], 3),
                    "Latency (ms)": result["processing_ms"],
                    "Line items": len(result["normalized"]["line_items"]),
                    "Errors": sum(1 for i in result["issues"] if i["severity"] == "ERROR"),
                    "Warnings": sum(1 for i in result["issues"] if i["severity"] == "WARNING"),
                    "Total": money(result["normalized"]["total"]),
                }
                for name, result in results.items()
            ],
            width="stretch",
            hide_index=True,
        )

        st.subheader("Field by field")
        rows = []
        for field in HEADER_FIELDS:
            row: dict[str, object] = {"Field": field}
            values = set()
            for name, result in results.items():
                value = result["normalized"].get(field)
                text = "-" if value in (None, "") else str(value)
                row[name] = text
                values.add(text)
            # Flag fields where the engines disagree: that is where the
            # interesting failures are, and where a human should look first.
            row["Agree"] = "yes" if len(values) == 1 else "NO"
            rows.append(row)
        st.dataframe(rows, width="stretch", hide_index=True)

        st.subheader("Validation per engine")
        for name, result in results.items():
            with st.expander(f"{name} - {len(result['issues'])} issue(s)"):
                if not result["issues"]:
                    st.success("All checks passed.")
                for issue in result["issues"]:
                    renderer = st.error if issue["severity"] == "ERROR" else st.warning
                    renderer(f"**{issue['rule']}** - {issue['message']}")
                if result["corrections"]:
                    st.write("Corrections applied:")
                    for correction in result["corrections"]:
                        st.write(
                            f"- `{correction['field']}`: {correction['old_value']!r} -> "
                            f"{correction['new_value']!r}"
                        )

st.divider()
st.subheader("Active learning")
st.caption(
    "Every value a reviewer fixed is an example the model got wrong, with the "
    "right answer attached. Fields near the top are where labelling effort pays "
    "off most."
)
correction_rows = api_get("/stats/corrections")
if correction_rows:
    st.dataframe(
        [
            {
                "Field": row["field"],
                "Corrections": row["corrections"],
                "Documents": row["documents"],
            }
            for row in correction_rows
        ],
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download training data (JSONL)",
        data=api_get_bytes("/training-data"),
        file_name="review_corrections.jsonl",
        mime="application/x-ndjson",
        help="Feed this to training/prepare_layoutlm.py for the next fine-tune.",
    )
else:
    st.caption("No corrections recorded yet - review and approve a few documents first.")
