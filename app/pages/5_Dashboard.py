"""Dashboard: spend, GST/ITC and how the extraction itself is doing."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import api_get, check_api, money, page_header  # noqa: E402

st.set_page_config(page_title="Dashboard - InvoiceIQ", page_icon="📈", layout="wide")
page_header("Dashboard", "Where the money goes, what GST is claimable, and what needs work.")

if not check_api():
    st.stop()


def chart(data, x: str, y: str, kind: str = "bar", title: str = ""):
    """Plotly when available, Streamlit's built-in charts otherwise."""
    try:
        import pandas as pd
        import plotly.express as px

        frame = pd.DataFrame(data)
        if frame.empty:
            st.caption("No data yet.")
            return
        figure = {
            "bar": px.bar,
            "line": px.line,
            "pie": px.pie,
        }[kind]
        if kind == "pie":
            fig = figure(frame, names=x, values=y, title=title, hole=0.45)
        else:
            fig = figure(frame, x=x, y=y, title=title)
        fig.update_layout(margin={"t": 40, "b": 10, "l": 10, "r": 10}, height=340)
        # st.plotly_chart has no `width` parameter: passing one sends it
        # through **kwargs to Plotly as a config option, which Streamlit warns
        # about and which leaves the chart at Plotly's default size instead of
        # filling its column.
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        import pandas as pd

        frame = pd.DataFrame(data)
        if frame.empty:
            st.caption("No data yet.")
            return
        st.caption(title)
        (st.line_chart if kind == "line" else st.bar_chart)(frame.set_index(x)[y])


statuses = api_get("/stats/statuses")
if not statuses["total"]:
    st.info("No documents processed yet.")
    st.stop()

counts = statuses["counts"]
metrics = st.columns(4)
metrics[0].metric("Documents", statuses["total"])
metrics[1].metric("Auto-approved", counts.get("AUTO_APPROVED", 0))
metrics[2].metric("Needs review", counts.get("NEEDS_REVIEW", 0))
metrics[3].metric(
    "Auto-approve rate",
    f"{statuses['auto_approve_rate']:.1%}",
    help="Share of documents needing no human at all - the number that matters.",
)

st.subheader("Ask a question")
st.caption(
    "Answered from the database by a parser, not a language model - no API key, "
    "nothing leaves this machine, and the figures cannot be invented."
)
question = st.text_input(
    "Question",
    placeholder="How much did we spend on office supplies last month?",
    label_visibility="collapsed",
)
if question:
    reply = api_get("/ask", q=question)
    if reply["understood"]:
        st.success(reply["answer"])
        if reply["rows"]:
            st.dataframe(reply["rows"], width="stretch", hide_index=True)
        with st.expander("How this was read"):
            st.json(reply["filters"] | {"metric": reply["metric"]})
    else:
        st.warning(reply["answer"])
        for example in reply["suggestions"]:
            st.caption(f"- {example}")

st.subheader("Spend")
spend_left, spend_right = st.columns(2)
with spend_left:
    monthly = api_get("/stats/spend", group_by="month")
    chart(
        [{"Month": r["key"], "Total": float(r["total"])} for r in monthly],
        "Month",
        "Total",
        "line",
        "Spend by month",
    )
with spend_right:
    vendors = api_get("/stats/spend", group_by="vendor")[:10]
    chart(
        [{"Vendor": r["key"], "Total": float(r["total"])} for r in vendors],
        "Vendor",
        "Total",
        "bar",
        "Top vendors",
    )

# What was bought, not just who sold it - categories come from the HSN/SAC code
# on each line, falling back to the description. See invoiceiq/categorize.py.
categories = api_get("/stats/spend", group_by="category")
if categories:
    chart(
        [{"Category": r["key"] or "Uncategorised", "Total": float(r["total"])} for r in categories],
        "Category",
        "Total",
        "bar",
        "Spend by category",
    )

st.subheader("GST / input tax credit")
gst = api_get("/stats/gst")
if gst:
    total_itc = sum(float(row["itc_available"]) for row in gst)
    st.metric(
        "ITC available",
        money(total_itc),
        help="GST paid to suppliers on valid invoices, set off against output "
        "liability. Invoices with validation errors are excluded.",
    )
    st.dataframe(
        [
            {
                "Month": row["month"],
                "Invoices": row["invoices"],
                "Taxable": money(row["taxable"]),
                "CGST": money(row["cgst"]),
                "SGST": money(row["sgst"]),
                "IGST": money(row["igst"]),
                "Total": money(row["total"]),
                "ITC": money(row["itc_available"]),
            }
            for row in gst
        ],
        width="stretch",
        hide_index=True,
    )
    chart(
        [{"Month": r["month"], "ITC": float(r["itc_available"])} for r in gst],
        "Month",
        "ITC",
        "bar",
        "ITC by month",
    )
else:
    st.caption("No approved invoices yet.")

st.subheader("Where extraction struggles")
issues = api_get("/stats/issues")
if issues:
    chart(
        [{"Rule": r["rule"], "Count": r["count"]} for r in issues[:12]],
        "Rule",
        "Count",
        "bar",
        "Most frequent validation issues",
    )
    st.dataframe(issues, width="stretch", hide_index=True)
else:
    st.caption("No validation issues recorded - either very good, or very few documents.")


st.subheader("Vendor memory")
st.caption(
    "Learned from accepted invoices only, and used to fill fields the extractor "
    "missed on the next invoice from the same vendor."
)
vendors_known = api_get("/vendors")
if vendors_known:
    st.dataframe(
        [
            {
                "Vendor": v["name"],
                "GSTIN": v["gstin"],
                "Place of supply": v["place_of_supply"],
                "Number series": v["number_prefix"] or "-",
                "Usual category": v["category"] or "-",
                "Invoices": v["documents"],
            }
            for v in vendors_known
        ],
        width="stretch",
        hide_index=True,
    )
else:
    st.caption("Nothing learned yet - approve a few invoices first.")
