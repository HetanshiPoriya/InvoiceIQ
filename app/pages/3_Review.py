"""Review: the page image with fields boxed, beside an editable form.

This is the human-in-the-loop half of the system. Two things make review fast
rather than tedious:

* the field is **shown where it sits on the page**, so a reviewer checks a
  number against the paper instead of re-reading the whole invoice;
* low-confidence fields and anything a validation rule names are highlighted,
  so attention goes to the three fields that might be wrong, not all eighteen.

Every correction is saved as training data.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    HEADER_FIELDS,
    api_get,
    api_get_bytes,
    api_post,
    api_put,
    check_api,
    confidence_colour,
    draw_fields,
    money,
    page_header,
    status_badge,
)

st.set_page_config(page_title="Review - InvoiceIQ", page_icon="🔍", layout="wide")
page_header("Review", "Check the highlighted fields, fix what is wrong, then approve.")

health = check_api()
if not health:
    st.stop()

# Highlight against the server's configured cut-off, not a copy of the default,
# so setting INVOICEIQ_FIELD_REVIEW actually changes what the reviewer sees.
field_review_threshold = float(health.get("thresholds", {}).get("field_review", 0.70))

documents = api_get("/documents", limit=200)["documents"]
if not documents:
    st.info("Nothing to review yet.")
    st.stop()

default_id = st.session_state.get("review_document_id")
needs_review = [d for d in documents if d["status"] == "NEEDS_REVIEW"]
options = [d["id"] for d in documents]
index = options.index(default_id) if default_id in options else (
    options.index(needs_review[0]["id"]) if needs_review else 0
)

document_id = st.selectbox(
    "Document",
    options,
    index=index,
    format_func=lambda i: next(
        f"{d['filename']} - {d['status']} ({(d['confidence'] or 0):.2f})"
        for d in documents
        if d["id"] == i
    ),
)
st.session_state["review_document_id"] = document_id

result = api_get(f"/documents/{document_id}")
extraction = result["extraction"]
normalized = result["normalized"]

head_left, head_mid, head_right = st.columns([2, 1, 1])
head_left.markdown(status_badge(result["status"]), unsafe_allow_html=True)
head_mid.metric("Confidence", f"{result['overall_confidence']:.2f}")
head_right.metric("Engine", result["engine"])

flagged: set[str] = set()
for issue in result["issues"]:
    flagged.update(issue["fields"])

if result["issues"]:
    st.subheader("Validation")
    for issue in result["issues"]:
        renderer = st.error if issue["severity"] == "ERROR" else st.warning
        renderer(f"**{issue['rule']}** - {issue['message']}")
else:
    st.success("All validation checks passed.")

if result["corrections"]:
    with st.expander(f"{len(result['corrections'])} automatic correction(s) applied"):
        for correction in result["corrections"]:
            st.write(
                f"- `{correction['field']}`: {correction['old_value']!r} -> "
                f"{correction['new_value']!r} - {correction['reason']}"
            )

image_column, form_column = st.columns([3, 2], gap="large")

with image_column:
    st.subheader("Document")
    page_number = st.number_input("Page", 0, max(result["pages"] - 1, 0), 0)
    show_boxes = st.checkbox("Highlight extracted fields", value=True)
    try:
        raw = api_get_bytes(f"/documents/{document_id}/pages/{page_number}/image")
        from PIL import Image

        image = Image.open(io.BytesIO(raw))
        if show_boxes:
            image = draw_fields(
                image, extraction, flagged, field_review_threshold
            )
        st.image(image, width="stretch")
    except Exception as exc:
        st.warning(f"No page image available ({exc}).")

with form_column:
    st.subheader("Extracted fields")
    corrections: dict[str, str | None] = {}

    with st.form("review_form"):
        for name in HEADER_FIELDS:
            field = extraction.get(name) or {}
            confidence = float(field.get("confidence") or 0)
            current = normalized.get(name)
            display = "" if current in (None, "") else str(current)

            label = name.replace("_", " ").title()
            if field.get("value") is not None:
                label += f"  ·  {confidence:.2f}"
            if name in flagged:
                label += "  ⚠"

            new_value = st.text_input(
                label,
                value=display,
                key=f"{document_id}_{name}",
                help=f"Model read: {field.get('value')!r} (source: {field.get('source', '-')})",
            )
            if new_value != display:
                corrections[name] = new_value or None

            if field.get("value") is not None:
                st.markdown(
                    f"<div style='height:3px;background:{confidence_colour(confidence)};"
                    f"width:{max(confidence * 100, 4):.0f}%;margin:-10px 0 8px'></div>",
                    unsafe_allow_html=True,
                )

        approve = st.radio("Decision", ["Approve", "Reject"], horizontal=True)
        reviewer = st.text_input("Reviewer", value="")
        submitted = st.form_submit_button("Save and close", type="primary")

    if submitted:
        response = api_put(
            f"/documents/{document_id}/review",
            {
                "corrections": corrections,
                "reviewer": reviewer or None,
                "approve": approve == "Approve",
            },
        )
        st.success(
            f"Saved: {response['status']} "
            f"({len(corrections)} field(s) corrected, now training data)."
        )
        st.rerun()

st.divider()
st.subheader("Line items")
items = normalized.get("line_items") or []
if items:
    st.dataframe(
        [
            {
                "#": item["position"] + 1,
                "Description": item["description"],
                "HSN/SAC": item["hsn_sac"],
                "Qty": item["quantity"],
                "Unit price": money(item["unit_price"]),
                "Tax %": item["tax_rate"],
                "Amount": money(item["amount"]),
            }
            for item in items
        ],
        width="stretch",
        hide_index=True,
    )
else:
    st.caption("No line items were extracted.")

with st.expander("Re-run with another engine"):
    engines = [name for name, ready in health["engines_available"].items() if ready]
    chosen = st.selectbox("Engine", engines, key="reprocess_engine")
    if st.button("Reprocess"):
        api_post(f"/documents/{document_id}/reprocess", engine=chosen)
        st.rerun()
