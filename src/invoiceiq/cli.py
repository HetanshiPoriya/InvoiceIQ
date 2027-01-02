"""Command line interface.

invoiceiq process invoice.pdf --engine rules
invoiceiq compare invoice.pdf
invoiceiq validate-gstin 27AAPFU0939F1ZV
invoiceiq export --format xlsx --out invoices.xlsx
invoiceiq init-db
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import typer

from invoiceiq import __version__

app = typer.Typer(add_completion=False, help="InvoiceIQ: invoice extraction with Document AI.")


@contextmanager
def _db_session():
    """session_scope, with a missing schema reported in one line.

    Running any query command before ``invoiceiq init-db`` used to print a
    forty-line SQLAlchemy traceback ending in "no such table: invoices". That
    is the first thing a new user sees if they try a command before reading the
    setup steps, and it says nothing about what to do.
    """
    from sqlalchemy.exc import OperationalError

    from invoiceiq.db import session_scope

    try:
        with session_scope() as session:
            yield session
    except OperationalError as exc:
        if "no such table" in str(exc).lower() or "does not exist" in str(exc).lower():
            typer.secho(
                "The database has no tables yet. Run: invoiceiq init-db",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(1) from None
        raise


@app.command()
def version() -> None:
    """Print the version and what is installed."""
    from invoiceiq.config import get_settings
    from invoiceiq.engines import available_engines

    settings = get_settings()
    typer.echo(f"InvoiceIQ {__version__}")
    typer.echo(f"  engine:     {settings.engine}")
    typer.echo(f"  ocr:        {settings.ocr_engine}")
    for name, ready in available_engines().items():
        typer.echo(f"  {name:11} {'available' if ready else 'not available'}")


@app.command()
def process(
    path: Path = typer.Argument(..., exists=True, help="PDF or image to process"),
    engine: str = typer.Option(None, "--engine", "-e", help="rules | layoutlmv3 | donut | vlm"),
    out: Path = typer.Option(None, "--out", "-o", help="write the JSON result here"),
    no_correct: bool = typer.Option(False, "--no-correct", help="skip rule-based correction"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> None:
    """Extract and validate one document."""
    from invoiceiq.pipeline import process_document

    result = process_document(path, engine_name=engine, correct=not no_correct)

    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        typer.echo(f"Wrote {out}")
    if not quiet:
        _print_result(result)


def _print_result(result) -> None:
    invoice = result.normalized
    typer.echo(f"\nEngine {result.engine} | {result.processing_ms} ms | {result.pages} page(s)")
    typer.echo(f"Status {result.status} (confidence {result.overall_confidence:.2f})\n")
    for label, value in (
        ("Vendor", invoice.vendor_name),
        ("Vendor GSTIN", invoice.vendor_gstin),
        ("Invoice no", invoice.invoice_number),
        ("Invoice date", invoice.invoice_date),
        ("Place of supply", invoice.place_of_supply),
        ("Subtotal", invoice.subtotal),
        ("CGST", invoice.cgst),
        ("SGST", invoice.sgst),
        ("IGST", invoice.igst),
        ("Total", invoice.total),
    ):
        typer.echo(f"  {label:16} {value if value is not None else '-'}")

    if invoice.line_items:
        typer.echo(f"\n  {len(invoice.line_items)} line item(s):")
        for item in invoice.line_items:
            typer.echo(
                f"    {item.position + 1}. {(item.description or '?')[:44]:44} "
                f"{item.quantity or '-':>8} x {item.unit_price or '-':>10} = {item.amount or '-':>12}"
            )

    if result.corrections:
        typer.echo("\n  Corrections applied:")
        for correction in result.corrections:
            typer.echo(
                f"    {correction.field}: {correction.old_value!r} -> "
                f"{correction.new_value!r} ({correction.reason})"
            )

    if result.issues:
        typer.echo("\n  Validation:")
        for issue in result.issues:
            typer.echo(f"    [{issue.severity}] {issue.rule}: {issue.message}")
    else:
        typer.echo("\n  Validation: all checks passed")


@app.command()
def compare(
    path: Path = typer.Argument(..., exists=True),
    engines: str = typer.Option("rules,layoutlmv3,donut,vlm", "--engines"),
) -> None:
    """Run several engines over one document and print a comparison table."""
    from invoiceiq.pipeline import compare_engines
    from invoiceiq.schema import InvoiceResult

    names = [n.strip() for n in engines.split(",") if n.strip()]
    outcomes = compare_engines(path, names)

    typer.echo(
        f"\n{'engine':12} {'status':15} {'conf':>6} {'ms':>7} {'items':>6} {'issues':>7}  total"
    )
    typer.echo("-" * 78)
    for name in names:
        outcome = outcomes.get(name)
        if isinstance(outcome, InvoiceResult):
            typer.echo(
                f"{name:12} {str(outcome.status):15} {outcome.overall_confidence:6.2f} "
                f"{outcome.processing_ms:7d} {len(outcome.normalized.line_items):6d} "
                f"{len(outcome.issues):7d}  {outcome.normalized.total or '-'}"
            )
        else:
            typer.echo(f"{name:12} unavailable: {outcome}")


@app.command("validate-gstin")
def validate_gstin_command(gstin: str) -> None:
    """Check a GSTIN's format, state code and checksum, and try to repair it."""
    from invoiceiq.validation.gstin import repair_gstin, state_name, validate_gstin

    errors = validate_gstin(gstin)
    if not errors:
        typer.echo(f"{gstin}: valid ({state_name(gstin)})")
        return

    typer.echo(f"{gstin}: {', '.join(errors)}")
    repaired, changed = repair_gstin(gstin)
    if changed:
        typer.echo(f"  repaired to {repaired} ({state_name(repaired)})")
    else:
        typer.echo("  no unambiguous repair found")
    raise typer.Exit(1)


@app.command("init-db")
def init_db_command() -> None:
    """Create the database tables."""
    from invoiceiq.config import get_settings
    from invoiceiq.db import init_db

    init_db()
    typer.echo(f"Initialised {get_settings().database_url}")


@app.command()
def export(
    export_format: str = typer.Option("xlsx", "--format", "-f", help="xlsx | csv | tally | json"),
    out: Path = typer.Option(Path("invoiceiq_export.xlsx"), "--out", "-o"),
) -> None:
    """Export approved invoices from the database."""
    from invoiceiq.db import repo
    from invoiceiq.export import export_to_file, invoices_csv, results_json, tally_csv

    with _db_session() as session:
        results = repo.reportable_results(session)

    if not results:
        typer.echo("No approved invoices to export.")
        raise typer.Exit(0)

    if export_format == "xlsx":
        export_to_file(results, out)
    else:
        body = {"csv": invoices_csv, "tally": tally_csv, "json": results_json}[export_format](
            results
        )
        out.write_text(body, encoding="utf-8")
    typer.echo(f"Exported {len(results)} invoice(s) to {out}")


@app.command()
def stats() -> None:
    """Print document counts, the auto-approve rate and the top failing rules."""
    from invoiceiq.db import repo

    with _db_session() as session:
        counts = repo.status_counts(session)
        issues = repo.issue_counts(session)[:8]

    total = sum(counts.values())
    typer.echo(json.dumps({"statuses": counts, "total": total}, indent=2))
    if total:
        auto = counts.get("AUTO_APPROVED", 0)
        typer.echo(f"Auto-approve rate: {auto / total:.1%}")
    if issues:
        typer.echo("\nMost frequent validation issues:")
        for issue in issues:
            typer.echo(f"  {issue['count']:5d}  [{issue['severity']}] {issue['rule']}")


@app.command()
def ask(question: str = typer.Argument(..., help="a plain-English question")) -> None:
    """Answer a question about the invoices on file.

    The question is parsed into a database query, so the figures come from the
    data rather than from a model that could invent them.
    """
    from invoiceiq.ask import answer

    with _db_session() as session:
        reply = answer(question, session)

    typer.echo(reply.answer)
    if not reply.understood:
        typer.echo("\nQuestions this can answer:")
        for example in reply.suggestions:
            typer.echo(f"  - {example}")
        raise typer.Exit(1)
    if reply.rows and len(reply.rows) > 1:
        for row in reply.rows:
            typer.echo(f"  {row.get('key', '')}: {row.get('total', row.get('invoices', ''))}")


@app.command(name="fetch-email")
def fetch_email(
    limit: int = typer.Option(50, help="most messages to read in one run"),
    engine: str | None = typer.Option(None, help="override the extraction engine"),
) -> None:
    """Ingest invoice attachments from the configured IMAP mailbox.

    Needs INVOICEIQ_IMAP_HOST, INVOICEIQ_IMAP_USER and INVOICEIQ_IMAP_PASSWORD.
    Use an app password, not your account password. Mail is marked read, never
    deleted.
    """
    from invoiceiq.mailbox import poll_once

    try:
        report = poll_once(engine=engine, limit=limit)
    except RuntimeError as exc:
        typer.echo(str(exc))
        raise typer.Exit(2) from exc

    typer.echo(
        f"{report.messages_seen} message(s), {report.attachments_found} attachment(s): "
        f"{report.ingested} ingested, {len(report.duplicates)} duplicate(s), "
        f"{len(report.rejected)} rejected"
    )
    for filename, reason in report.rejected:
        typer.echo(f"  skipped {filename}: {reason}")


@app.command()
def vendors() -> None:
    """Print what vendor memory has learned from accepted invoices."""
    from invoiceiq.db import repo
    from invoiceiq.vendors import build_profiles

    with _db_session() as session:
        profiles = build_profiles(repo.vendor_records(session))

    if not profiles:
        typer.echo("Nothing learned yet - approve some invoices first.")
        return
    for profile in sorted(profiles.values(), key=lambda p: -p.documents):
        typer.echo(f"{profile.name or '(unnamed)'}  [{profile.gstin}]")
        typer.echo(f"  invoices seen   {profile.documents}")
        typer.echo(f"  place of supply {profile.place_of_supply or '-'}")
        typer.echo(f"  number series   {profile.number_prefix or '-'}")
        typer.echo(f"  usual category  {profile.category or '-'}")


if __name__ == "__main__":
    app()
