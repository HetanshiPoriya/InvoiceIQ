"""The CLI: the path that needs neither a server nor a browser."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from invoiceiq.cli import app

runner = CliRunner()


@pytest.fixture
def cli_db(isolated_env):
    from invoiceiq.db import init_db

    init_db()
    return isolated_env


def test_version_reports_what_is_installed():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "invoiceiq" in result.stdout.lower()


def test_process_extracts_and_validates(sample_pdf):
    result = runner.invoke(app, ["process", str(sample_pdf)])
    assert result.exit_code == 0, result.stdout
    assert "SHREE GANESH TRADERS" in result.stdout
    assert "27AAPFU0939F1ZV" in result.stdout
    assert "3304.00" in result.stdout


def test_validate_gstin_accepts_a_valid_one():
    result = runner.invoke(app, ["validate-gstin", "27AAPFU0939F1ZV"])
    assert result.exit_code == 0
    assert "Maharashtra" in result.stdout


def test_validate_gstin_repairs_an_ocr_confusion():
    """O read for 0 in the PAN block is the classic scan error."""
    result = runner.invoke(app, ["validate-gstin", "27AAPFUO939F1ZV"])
    assert "27AAPFU0939F1ZV" in result.stdout


def test_ask_answers_from_the_database(cli_db, sample_pdf):
    from invoiceiq.db import repo, session_scope
    from invoiceiq.pipeline import process_document
    from invoiceiq.schema import Status

    result = process_document(sample_pdf, document_id="cli-doc")
    with session_scope() as session:
        repo.create_document(
            session,
            document_id="cli-doc",
            filename="inv.pdf",
            sha256="a" * 64,
            mime_type="application/pdf",
            size_bytes=1,
        )
        repo.save_result(session, result)
        repo.set_status(session, "cli-doc", Status.APPROVED)

    answered = runner.invoke(app, ["ask", "How much did we spend in December 2026?"])
    assert answered.exit_code == 0, answered.stdout
    assert "3,304.00" in answered.stdout

    learned = runner.invoke(app, ["vendors"])
    assert learned.exit_code == 0
    assert "27AAPFU0939F1ZV" in learned.stdout


def test_ask_exits_nonzero_on_an_empty_question(cli_db):
    result = runner.invoke(app, ["ask", ""])
    assert result.exit_code == 1
    assert "Questions this can answer" in result.stdout


def test_vendors_says_so_when_nothing_is_learned(cli_db):
    result = runner.invoke(app, ["vendors"])
    assert result.exit_code == 0
    assert "Nothing learned yet" in result.stdout


@pytest.mark.parametrize(
    "command",
    [
        ["ask", "spend last month"],
        ["vendors"],
        ["export", "--format", "csv"],
    ],
)
def test_a_query_before_init_db_says_what_to_run(isolated_env, command):
    """Not a forty-line SQLAlchemy traceback ending in "no such table".

    ``isolated_env`` points at a temporary database but deliberately does not
    create the schema, which is the state a new user is in before running
    ``invoiceiq init-db``.
    """
    result = runner.invoke(app, command)

    assert result.exit_code == 1
    assert "init-db" in result.output
    assert "Traceback" not in result.output
    assert "OperationalError" not in result.output


def test_ask_accepts_a_financial_year_written_without_the_prefix(cli_db):
    """2026-27 used to raise "month must be in 1..12" from inside the query."""
    result = runner.invoke(app, ["ask", "ITC available in 2026-27"])

    assert result.exit_code == 0
    assert "FY 2026-27" in result.output
