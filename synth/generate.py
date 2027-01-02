"""Synthetic Indian GST invoice generator.

Public receipt datasets (SROIE, CORD) contain no GSTINs, no CGST/SGST/IGST
split and no HSN codes, so there is no Indian GST invoice corpus to fine-tune
on. This script makes one.

The trick that makes it worth doing: because *we* render the PDF, we know
exactly which words carry which field, so word-level BIO labels come out of the
text layer for free - no labelling at all. Thousands of perfectly labelled
training documents, for the cost of running this.

    python synth/generate.py --count 2000 --out data/synthetic

The honest caveat, stated up front: a model trained only on synthetic invoices
learns synthetic invoices. The domain gap against real, creased, badly
photographed bills is real, which is why the test set is always real documents
and the last fine-tuning stage always uses real data.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from invoiceiq.config import get_gst_config  # noqa: E402
from invoiceiq.validation.gstin import make_gstin  # noqa: E402
from invoiceiq.validation.words_to_number import number_to_words  # noqa: E402

TEMPLATE_DIR = Path(__file__).parent / "templates"
TEMPLATES = ("classic.html", "modern.html", "compact.html", "tabular.html", "twoup.html")
PAISE = Decimal("0.01")

DOC_TITLES = ("Tax Invoice", "TAX INVOICE", "GST Invoice", "Invoice", "Bill of Supply")
BUSINESS_SUFFIXES = (
    "Traders",
    "Enterprises",
    "& Sons",
    "Industries Pvt Ltd",
    "Trading Co.",
    "Agencies",
    "Distributors",
    "Solutions Pvt Ltd",
    "Stores",
    "Marketing",
    "Supplies",
    "Corporation",
    "Technologies Pvt Ltd",
    "Sales & Service",
)
PRODUCTS: tuple[tuple[str, str, str, int, int], ...] = (
    # (description, HSN, unit, min paise price, max paise price)
    ("A4 Paper Ream 75 GSM", "4802", "Rm", 22000, 42000),
    ("Ball Point Pen (Box of 10)", "9608", "Box", 5000, 18000),
    ("Stapler Heavy Duty", "8305", "Pcs", 12000, 45000),
    ("Printer Toner Cartridge", "8443", "Pcs", 180000, 650000),
    ("USB Flash Drive 64GB", "8523", "Pcs", 45000, 95000),
    ("Office Chair Mesh Back", "9401", "Pcs", 380000, 950000),
    ("LED Panel Light 18W", "9405", "Pcs", 45000, 120000),
    ("Cotton Bed Sheet Double", "6302", "Pcs", 65000, 180000),
    ("Stainless Steel Tiffin Box", "7323", "Pcs", 35000, 90000),
    ("Basmati Rice 5 kg", "1006", "Bag", 48000, 85000),
    ("Refined Sunflower Oil 5 L", "1512", "Can", 75000, 130000),
    ("Hand Sanitizer 500 ml", "3808", "Btl", 12000, 30000),
    ("Annual Maintenance Contract", "9987", "Nos", 500000, 2500000),
    ("Software Subscription (12 months)", "9983", "Nos", 1200000, 6000000),
    ("Freight and Packing Charges", "9965", "Nos", 25000, 150000),
    ("Cement OPC 53 Grade", "2523", "Bag", 38000, 52000),
    ("PVC Pipe 1 inch x 6 m", "3917", "Pcs", 28000, 65000),
    ("Mobile Phone Back Cover", "3926", "Pcs", 9900, 34900),
    ("Notebook 200 Pages (Pack of 6)", "4820", "Pack", 18000, 42000),
    ("Whiteboard Marker Set", "9608", "Set", 12000, 28000),
)
TERMS = (
    "Goods once sold will not be taken back. Subject to local jurisdiction.",
    "Payment due within 30 days. Interest @18% p.a. on overdue amounts.",
    "E. & O.E. Subject to jurisdiction of courts in the state of supply.",
    "This is a computer generated invoice and does not require a signature.",
    "Certified that the particulars given above are true and correct.",
)
CITIES: dict[str, tuple[str, ...]] = {
    "27": ("Mumbai", "Pune", "Nagpur", "Nashik", "Thane"),
    "29": ("Bengaluru", "Mysuru", "Hubballi", "Mangaluru"),
    "07": ("New Delhi", "Dwarka", "Rohini"),
    "24": ("Ahmedabad", "Surat", "Vadodara", "Rajkot"),
    "33": ("Chennai", "Coimbatore", "Madurai"),
    "36": ("Hyderabad", "Warangal"),
    "19": ("Kolkata", "Howrah", "Durgapur"),
    "09": ("Lucknow", "Kanpur", "Noida", "Varanasi"),
    "08": ("Jaipur", "Jodhpur", "Udaipur"),
    "32": ("Kochi", "Thiruvananthapuram", "Kozhikode"),
}
STREETS = (
    "MG Road",
    "Gandhi Nagar",
    "Station Road",
    "Industrial Estate Phase II",
    "Ring Road",
    "Nehru Place",
    "Market Yard",
    "Civil Lines",
    "Sector 18",
    "Anna Salai",
    "Link Road",
    "Shivaji Chowk",
)


def money(value: Decimal) -> Decimal:
    return value.quantize(PAISE, rounding=ROUND_HALF_UP)


@dataclass
class GeneratedItem:
    description: str
    hsn_sac: str
    unit: str
    quantity: Decimal
    unit_price: Decimal
    tax_rate: Decimal
    amount: Decimal

    def as_record(self) -> dict[str, str]:
        return {
            "description": self.description,
            "hsn_sac": self.hsn_sac,
            "unit": self.unit,
            "quantity": f"{self.quantity.normalize():f}",
            "unit_price": f"{self.unit_price:.2f}",
            "tax_rate": f"{self.tax_rate.normalize():f}",
            "amount": f"{self.amount:.2f}",
        }


@dataclass
class GeneratedInvoice:
    """One invoice: the display strings and the ground truth are the same data."""

    fields: dict[str, Any] = field(default_factory=dict)
    line_items: list[GeneratedItem] = field(default_factory=list)
    template: str = ""
    theme: str = ""

    def as_record(self) -> dict[str, Any]:
        record = dict(self.fields)
        record["line_items"] = [item.as_record() for item in self.line_items]
        record["template"] = self.template
        record["theme"] = self.theme
        return record


def random_pan(rng: random.Random) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    # Real PANs encode the holder type in the 4th character; 'C' (company),
    # 'F' (firm) and 'P' (individual) are what appears on invoices.
    return (
        "".join(rng.choice(letters) for _ in range(3))
        + rng.choice("CFP")
        + rng.choice(letters)
        + f"{rng.randint(0, 9999):04d}"
        + rng.choice(letters)
    )


def random_business(rng: random.Random) -> str:
    first = rng.choice(
        (
            "Shree",
            "Sri",
            "New",
            "Royal",
            "Bharat",
            "Krishna",
            "Ganesh",
            "Laxmi",
            "Siddhi",
            "Apex",
            "Prime",
            "Unity",
            "Sunrise",
            "Galaxy",
            "Metro",
            "National",
            "Universal",
            "Supreme",
            "Vishal",
            "Anand",
        )
    )
    second = rng.choice(
        (
            "Ganesh",
            "Kumar",
            "Electronics",
            "Agro",
            "Textile",
            "Steel",
            "Paper",
            "Hardware",
            "Pharma",
            "Auto",
            "Infotech",
            "Packaging",
            "Chemicals",
            "",
        )
    )
    name = " ".join(p for p in (first, second) if p)
    return f"{name} {rng.choice(BUSINESS_SUFFIXES)}"


def random_address(rng: random.Random, state_code: str, state_name: str) -> str:
    city = rng.choice(CITIES.get(state_code, (state_name,)))
    return (
        f"{rng.randint(1, 499)}, {rng.choice(STREETS)}, {city}, "
        f"{state_name} - {rng.randint(110000, 799999)}"
    )


def make_item(rng: random.Random, rates: list[Decimal]) -> GeneratedItem:
    description, hsn, unit, low, high = rng.choice(PRODUCTS)
    quantity = Decimal(rng.choice((1, 1, 2, 3, 4, 5, 6, 10, 12, 20, 25, 50, 100)))
    unit_price = money(Decimal(rng.randint(low, high)) / 100)
    return GeneratedItem(
        description=description,
        hsn_sac=hsn,
        unit=unit,
        quantity=quantity,
        unit_price=unit_price,
        tax_rate=rng.choice(rates),
        amount=money(quantity * unit_price),
    )


def make_invoice(rng: random.Random, index: int = 0) -> GeneratedInvoice:
    """Generate one arithmetically correct GST invoice.

    Correctness is the whole point: the tax type follows from the two states,
    CGST and SGST are exactly half each, the round-off closes the gap to the
    printed total, and the amount in words is rendered from that total. Every
    generated invoice passes the validator - and a generator whose output fails
    validation is a bug in one of the two, which is itself a useful test.
    """
    config = get_gst_config()
    usable_states = [code for code in CITIES if code in config.state_codes]
    rates = [
        r for r in config.rates if r in {Decimal("5"), Decimal("12"), Decimal("18"), Decimal("28")}
    ]
    rates = rates or [Decimal("18")]

    seller_state = rng.choice(usable_states)
    # Roughly 55% intra-state, which is about the real mix for a small business
    # and keeps both tax-type branches well represented in training.
    interstate = rng.random() > 0.55
    buyer_state = (
        rng.choice([s for s in usable_states if s != seller_state]) if interstate else seller_state
    )

    vendor_gstin = make_gstin(seller_state, random_pan(rng), rng.choice("123"))
    buyer_gstin = make_gstin(buyer_state, random_pan(rng), rng.choice("123"))
    vendor_state_name = config.state_codes[seller_state]
    buyer_state_name = config.state_codes[buyer_state]

    # One rate per invoice most of the time: mixed-rate invoices exist but are
    # the minority, and keeping them rare matches reality.
    #
    # One invoice in eight is long enough to need a second page. Those are the
    # only documents in the corpus with more than one page, and page
    # coordinates restart at the top of each: anything that groups words by
    # vertical position has to know which page each came from, and for as long
    # as every invoice fitted on one page the corpus could not tell whether it
    # did. It did not - page two's rows were being laid on page one's.
    item_count = rng.randint(19, 34) if rng.random() < 0.125 else rng.randint(1, 11)
    items = [make_item(rng, rates) for _ in range(item_count)]
    if rng.random() < 0.8:
        single_rate = items[0].tax_rate
        for item in items:
            item.tax_rate = single_rate

    subtotal = money(sum((i.amount for i in items), Decimal("0")))
    discount = money(subtotal * Decimal(rng.randint(1, 10)) / 100) if rng.random() < 0.18 else None
    taxable = subtotal - (discount or Decimal("0"))

    tax_by_rate: dict[Decimal, Decimal] = {}
    for item in items:
        share = item.amount - (
            money(item.amount * (discount or Decimal("0")) / subtotal) if discount else Decimal("0")
        )
        tax_by_rate[item.tax_rate] = tax_by_rate.get(item.tax_rate, Decimal("0")) + share
    total_tax = money(sum((v * r / 100 for r, v in tax_by_rate.items()), Decimal("0")))

    if interstate:
        igst, cgst, sgst = total_tax, None, None
    else:
        cgst = sgst = money(total_tax / 2)
        igst = None
        total_tax = cgst + sgst  # keep the halves consistent with the sum

    gross = taxable + total_tax
    rounded = gross.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    round_off = money(rounded - gross)
    total = rounded if round_off != 0 else money(gross)

    headline_rate = max(tax_by_rate, key=lambda r: tax_by_rate[r])
    invoice_date = _random_date(rng)
    due_date = _add_days(invoice_date, rng.choice((15, 30, 45))) if rng.random() < 0.5 else None

    fields: dict[str, Any] = {
        "vendor_name": random_business(rng),
        "vendor_gstin": vendor_gstin,
        "vendor_address": random_address(rng, seller_state, vendor_state_name),
        "vendor_state": vendor_state_name,
        "vendor_state_code": seller_state,
        "vendor_phone": f"+91 {rng.randint(70, 99)}{rng.randint(10000000, 99999999)}"
        if rng.random() < 0.6
        else None,
        "buyer_name": random_business(rng),
        "buyer_gstin": buyer_gstin,
        "buyer_address": random_address(rng, buyer_state, buyer_state_name),
        "invoice_number": _invoice_number(rng, index),
        "invoice_date": invoice_date,
        "invoice_date_display": _format_date(rng, invoice_date),
        "due_date": due_date,
        "due_date_display": _format_date(rng, due_date) if due_date else None,
        "place_of_supply": f"{buyer_state_name} ({buyer_state})"
        if rng.random() < 0.5
        else buyer_state_name,
        "subtotal": f"{subtotal:.2f}",
        "discount": f"{discount:.2f}" if discount else None,
        "cgst": f"{cgst:.2f}" if cgst else None,
        "sgst": f"{sgst:.2f}" if sgst else None,
        "igst": f"{igst:.2f}" if igst else None,
        "cess": None,
        "round_off": f"{round_off:.2f}" if round_off else None,
        "total": f"{total:.2f}",
        "amount_in_words": number_to_words(total),
        "headline_rate": f"{headline_rate.normalize():f}",
        "half_rate": f"{(headline_rate / 2).normalize():f}",
        "doc_title": rng.choice(DOC_TITLES),
        "terms": rng.choice(TERMS),
        "bank_line": f"Bank: {rng.choice(('HDFC', 'ICICI', 'SBI', 'Axis', 'Kotak'))} Bank | "
        f"A/C {rng.randint(10**9, 10**10 - 1)} | IFSC {rng.choice(('HDFC', 'ICIC', 'SBIN'))}0{rng.randint(100000, 999999)}",
        "po_number": f"PO/{rng.randint(1000, 9999)}" if rng.random() < 0.35 else None,
        "tax_breakup": [
            {
                "hsn_sac": next(i.hsn_sac for i in items if i.tax_rate == rate),
                "taxable": f"{money(value):.2f}",
                "rate": f"{rate.normalize():f}",
                "tax": f"{money(value * rate / 100):.2f}",
            }
            for rate, value in sorted(tax_by_rate.items())
        ],
        "interstate": interstate,
    }

    return GeneratedInvoice(fields=fields, line_items=items)


def _invoice_number(rng: random.Random, index: int) -> str:
    style = rng.randint(0, 4)
    prefix = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(rng.randint(2, 3)))
    year = rng.choice(("2025-26", "2026-27", "26"))
    serial = f"{rng.randint(1, 9999):04d}"
    return (
        f"{prefix}/{year}/{serial}",
        f"{prefix}-{serial}",
        f"INV{serial}",
        f"{prefix}/{serial}",
        f"{rng.randint(1, 999)}",
    )[style]


def _random_date(rng: random.Random) -> tuple[int, int, int]:
    year = rng.choice((2025, 2026))
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    return year, month, day


def _add_days(d: tuple[int, int, int], days: int) -> tuple[int, int, int]:
    from datetime import date, timedelta

    result = date(*d) + timedelta(days=days)
    return result.year, result.month, result.day


def _format_date(rng: random.Random, d: tuple[int, int, int]) -> str:
    """Print the date in one of the formats Indian invoices actually use."""
    from datetime import date

    value = date(*d)
    return rng.choice(
        (
            value.strftime("%d-%m-%Y"),
            value.strftime("%d/%m/%Y"),
            value.strftime("%d-%b-%Y"),
            value.strftime("%d.%m.%Y"),
            value.strftime("%d %B %Y"),
        )
    )


def render_html(invoice: GeneratedInvoice, template_name: str, theme: dict[str, str]) -> str:
    try:
        from jinja2 import Environment, FileSystemLoader, select_autoescape
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "Rendering needs the 'synth' extra: pip install 'invoiceiq[synth]'"
        ) from exc
    from themes import theme_css  # noqa: PLC0415 - local module

    environment = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR), autoescape=select_autoescape(["html"])
    )
    base_css = (TEMPLATE_DIR / "base.css").read_text(encoding="utf-8")
    template = environment.get_template(template_name)
    context = dict(invoice.fields)
    context["line_items"] = [item.as_record() for item in invoice.line_items]
    return template.render(inv=context, css=theme_css(base_css, theme))


class RendererUnavailable(RuntimeError):
    """WeasyPrint cannot be used in this environment."""


def html_to_pdf(html: str, path: Path) -> None:
    """Render the HTML template with WeasyPrint.

    ``OSError`` is caught as well as ``ImportError`` on purpose: installing the
    wheel without GTK is the common case on Windows and on slim containers, and
    it fails when the module is imported, not when it is installed. Treating
    that as "not available" rather than letting it escape is the difference
    between falling back and losing the whole corpus.
    """
    try:
        from weasyprint import HTML
    except (ImportError, OSError) as exc:  # pragma: no cover - environment-dependent
        raise RendererUnavailable(str(exc)) from exc
    HTML(string=html, base_url=str(TEMPLATE_DIR)).write_pdf(str(path))


def generate(
    count: int,
    out_dir: Path,
    seed: int = 7,
    render_pdf: bool = True,
    start_index: int = 0,
) -> list[dict[str, Any]]:
    """Generate ``count`` invoices and write them to ``out_dir``.

    Writes ``<id>.html`` always, ``<id>.pdf`` when WeasyPrint is available, and
    one ``ground_truth.jsonl`` holding the labels. Word-level BIO tags are
    derived later by ``training/prepare_layoutlm.py``, which reads the PDF text
    layer and matches it against these values - the labels therefore come from
    the same source as the pixels, with no human in the loop.
    """
    sys.path.insert(0, str(Path(__file__).parent))
    from simple_pdf import write_invoice_pdf  # noqa: PLC0415 - local module
    from themes import THEMES  # noqa: PLC0415 - local module

    rng = random.Random(seed)
    out_dir = Path(out_dir)
    (out_dir / "html").mkdir(parents=True, exist_ok=True)
    if render_pdf:
        (out_dir / "pdf").mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    use_weasyprint = render_pdf
    fallback_reason = ""

    for i in range(start_index, start_index + count):
        invoice = make_invoice(rng, i)
        template_name = TEMPLATES[i % len(TEMPLATES)]
        theme = THEMES[(i // len(TEMPLATES)) % len(THEMES)]
        invoice.template = template_name.removesuffix(".html")
        invoice.theme = theme["name"]

        document_id = f"synth_{i:06d}"
        html = render_html(invoice, template_name, theme)
        (out_dir / "html" / f"{document_id}.html").write_text(html, encoding="utf-8")

        record = invoice.as_record()
        record["document_id"] = document_id
        record["html_path"] = f"html/{document_id}.html"

        if render_pdf:
            pdf_path = out_dir / "pdf" / f"{document_id}.pdf"
            if use_weasyprint:
                try:
                    html_to_pdf(html, pdf_path)
                    record["pdf_path"] = f"pdf/{document_id}.pdf"
                    record["renderer"] = "weasyprint"
                except RendererUnavailable as exc:
                    use_weasyprint = False  # report once, then fall back
                    fallback_reason = str(exc)
            if not use_weasyprint:
                # Standard-library renderer: a real text layer, no GTK needed,
                # so the corpus and the evaluation that reads it stay
                # reproducible on any machine.
                write_invoice_pdf(record, pdf_path, layout=invoice.template)
                record["pdf_path"] = f"pdf/{document_id}.pdf"
                record["renderer"] = "builtin"

        records.append(record)

    with (out_dir / "ground_truth.jsonl").open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    if render_pdf and not use_weasyprint:
        print(
            f"WeasyPrint unavailable ({fallback_reason.splitlines()[0] if fallback_reason else 'not installed'}); "
            "used the built-in renderer. PDFs carry a real text layer and are "
            "fine for extraction; install 'invoiceiq[synth]' for styled pages "
            "worth rasterising for OCR.",
            file=sys.stderr,
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=200, help="how many invoices to generate")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--no-pdf", action="store_true", help="write HTML and labels only")
    parser.add_argument(
        "--validate",
        action="store_true",
        help="run the validator over every generated invoice and report failures",
    )
    args = parser.parse_args()

    records = generate(
        args.count,
        args.out,
        seed=args.seed,
        render_pdf=not args.no_pdf,
        start_index=args.start_index,
    )
    print(f"Generated {len(records)} invoices in {args.out}")

    if args.validate:
        failures = validate_records(records)
        if failures:
            print(f"{len(failures)} generated invoices failed validation:", file=sys.stderr)
            for document_id, issues in failures[:10]:
                print(f"  {document_id}: {'; '.join(issues)}", file=sys.stderr)
            return 1
        print(f"All {len(records)} invoices pass every validation rule.")
    return 0


def validate_records(records: list[dict[str, Any]]) -> list[tuple[str, list[str]]]:
    """Check generated invoices against the real validator.

    A disagreement means either the generator is producing impossible invoices
    or a rule is wrong. Both are worth knowing before training on the output.
    """
    from invoiceiq.schema import NormalizedInvoice, NormalizedLineItem, Severity
    from invoiceiq.validation import validate

    failures: list[tuple[str, list[str]]] = []
    for record in records:
        invoice = NormalizedInvoice(
            vendor_name=record["vendor_name"],
            vendor_gstin=record["vendor_gstin"],
            buyer_gstin=record["buyer_gstin"],
            invoice_number=record["invoice_number"],
            invoice_date=__import__("datetime").date(*record["invoice_date"])
            if isinstance(record["invoice_date"], list | tuple)
            else None,
            place_of_supply=record["place_of_supply"],
            line_items=[
                NormalizedLineItem(
                    position=position,
                    description=item["description"],
                    hsn_sac=item["hsn_sac"],
                    quantity=Decimal(item["quantity"]),
                    unit_price=Decimal(item["unit_price"]),
                    tax_rate=Decimal(item["tax_rate"]),
                    amount=Decimal(item["amount"]),
                )
                for position, item in enumerate(record["line_items"])
            ],
            subtotal=Decimal(record["subtotal"]),
            discount=Decimal(record["discount"]) if record["discount"] else None,
            cgst=Decimal(record["cgst"]) if record["cgst"] else None,
            sgst=Decimal(record["sgst"]) if record["sgst"] else None,
            igst=Decimal(record["igst"]) if record["igst"] else None,
            round_off=Decimal(record["round_off"]) if record["round_off"] else None,
            total=Decimal(record["total"]),
            amount_in_words=record["amount_in_words"],
        )
        errors = [str(i) for i in validate(invoice) if i.severity is Severity.ERROR]
        if errors:
            failures.append((record["document_id"], errors))
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
