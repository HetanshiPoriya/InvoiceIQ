"""Execute every Streamlit page.

A Streamlit page fails at runtime, not at import: a missing dict key or a bad
keyword argument compiles perfectly and only breaks when someone opens the
page. `python -m compileall` proves nothing about that. Streamlit's own
AppTest runs each script for real and surfaces whatever it raised.

This is how the duplicate-invoice crash was found - the suite was green and the
app was not.
"""

from __future__ import annotations

import pathlib
import threading
import time

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGES = [
    "app/Home.py",
    "app/pages/1_Upload.py",
    "app/pages/2_Inbox.py",
    "app/pages/3_Review.py",
    "app/pages/4_Invoices.py",
    "app/pages/5_Dashboard.py",
    "app/pages/6_Model_Lab.py",
]


@pytest.fixture(scope="module")
def live_api(tmp_path_factory):
    """A real API on a real port: the pages talk HTTP, not to a test client."""
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("requests")
    import os

    import requests

    work = tmp_path_factory.mktemp("ui")
    os.environ.update(
        INVOICEIQ_EAGER="true",
        INVOICEIQ_DATABASE_URL=f"sqlite:///{(work / 'ui.db').as_posix()}",
        INVOICEIQ_STORAGE_DIR=str(work / "storage"),
        INVOICEIQ_ENGINE="rules",
    )
    from invoiceiq import config, storage
    from invoiceiq.db import init_db, session

    config.get_settings.cache_clear()
    session._reset_for_tests()
    storage._STORAGE = None
    init_db()

    from invoiceiq.api.main import app

    port = 8731
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if requests.get(f"{base}/health", timeout=1).status_code == 200:
                break
        except Exception:
            time.sleep(0.1)
    else:
        server.should_exit = True
        pytest.skip("API did not start")

    os.environ["INVOICEIQ_API_URL"] = base

    # Seed enough state that the pages render something: one approved invoice
    # (so the reports have data) and one re-scan (so the review page has a
    # flagged document to draw).
    from pdf_builder import write_broken_invoice, write_sample_invoice

    good = write_sample_invoice(work / "good.pdf")
    rescan = write_broken_invoice(work / "rescan.pdf")
    first = requests.post(
        f"{base}/documents", files={"files": ("good.pdf", good.read_bytes(), "application/pdf")}
    ).json()["documents"][0]["id"]
    requests.put(
        f"{base}/documents/{first}/review",
        json={"corrections": {"vendor_address": "123 MG Road, Pune"}, "approve": True},
        timeout=30,
    )
    requests.post(
        f"{base}/documents",
        files={"files": ("rescan.pdf", rescan.read_bytes(), "application/pdf")},
        timeout=60,
    )

    yield base

    server.should_exit = True
    thread.join(timeout=10)


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_raising(live_api, page):
    from streamlit.testing.v1 import AppTest

    app_test = AppTest.from_file(str(PROJECT_ROOT / page), default_timeout=120).run()

    assert not app_test.exception, f"{page} raised: " + "; ".join(
        e.value for e in app_test.exception
    )


def test_the_dashboard_shows_real_figures(live_api):
    """Not just "it rendered": the numbers have to reach the page."""
    from streamlit.testing.v1 import AppTest

    app_test = AppTest.from_file(
        str(PROJECT_ROOT / "app/pages/5_Dashboard.py"), default_timeout=120
    ).run()
    metrics = {m.label: m.value for m in app_test.metric}

    assert metrics.get("Documents") == "2"
    assert "ITC available" in metrics
    assert "504" in metrics["ITC available"]


def test_the_review_page_surfaces_the_duplicate_error(live_api):
    """The flagged re-scan must actually be shown to the reviewer."""
    from streamlit.testing.v1 import AppTest

    app_test = AppTest.from_file(
        str(PROJECT_ROOT / "app/pages/3_Review.py"), default_timeout=120
    ).run()
    shown = " ".join(e.value for e in app_test.error)

    assert "DUPLICATE_INVOICE" in shown


def test_no_page_passes_an_argument_streamlit_ignores():
    """Regression: st.plotly_chart has no `width` parameter, so `width=...`
    went through **kwargs to Plotly as a config option - Streamlit warned, and
    the chart stayed at Plotly's default size instead of filling its column."""
    import inspect

    import streamlit as st

    source = (PROJECT_ROOT / "app/pages/5_Dashboard.py").read_text(encoding="utf-8")
    assert "st.plotly_chart(fig, use_container_width=True)" in source
    assert "width" not in inspect.signature(st.plotly_chart).parameters
