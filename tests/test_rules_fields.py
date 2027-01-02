"""Rules-engine field extraction, including the defects a 160-document
evaluation run exposed that a single-fixture test suite did not."""

from __future__ import annotations

import pytest

from invoiceiq.engines.rules import (
    AMOUNT_TOKEN_RE,
    _looks_like_address,
    _trim_at_column_gap,
)
from invoiceiq.postprocess.normalize import parse_amount


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("-0.40", True),  # round-off is very often negative
        ("(1,200.00)", True),  # accounting negative
        ("1200.00-", True),  # trailing minus, as several Indian packages print
        ("1,23,456.50", True),
        ("3304.00", True),
        ("18%", False),
        ("abc", False),
        ("-", False),
    ],
)
def test_amount_tokens_include_negatives(token, expected):
    """Regression: without these the token is not seen as an amount at all, so
    the extractor looks further down the page and takes the next row's figure."""
    assert bool(AMOUNT_TOKEN_RE.match(token)) is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("-0.40", "-0.40"),
        ("(1,200.00)", "-1200.00"),
        ("1200.00-", "-1200.00"),
        ("Rs.3304/-", "3304.00"),  # Indian currency noise, not a negative
    ],
)
def test_negative_amounts_parse_with_the_right_sign(raw, expected):
    assert str(parse_amount(raw)) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("123 MG Road, Pune, Maharashtra - 411001", True),
        ("413, Industrial Estate Phase II, Kanpur, Uttar Pradesh - 530148", True),
        ("No. 45, Link Road", True),
        ("Shree Ganesh Traders", False),
        ("Apex Paper & Sons", False),
        ("Prime Infotech Industries Pvt Ltd", False),
    ],
)
def test_address_detection(text, expected):
    """The supplier's address prints directly beneath its name and is longer
    than it, so length alone must not decide which is the name."""
    assert _looks_like_address(text) is expected


def _word(text, x1, x2, y1=100, y2=125):
    from invoiceiq.document import Word

    return Word(text=text, bbox=[x1, y1, x2, y2])


def test_column_gap_trim_cuts_at_the_second_column():
    """Measured on rendered pages: gaps inside a phrase run 6-13px, gaps
    between columns run 365-548px."""
    words = [
        _word("Krishna", 40, 110),
        _word("Kumar", 117, 180),
        _word("Marketing", 187, 280),
        _word("Place", 828, 880),
        _word("of", 887, 900),
        _word("Supply:", 907, 980),
    ]
    assert [w.text for w in _trim_at_column_gap(words)] == ["Krishna", "Kumar", "Marketing"]


def test_column_gap_trim_keeps_a_single_column_intact():
    words = [_word("Shree", 40, 90), _word("Ganesh", 97, 160), _word("Traders", 167, 240)]
    assert len(_trim_at_column_gap(words)) == 3


def test_buyer_name_and_vendor_address_are_extracted(sample_pdf):
    """Regression: both were in the schema, the exports and the review UI, and
    scored F1 0.000 because nothing ever populated them."""
    from invoiceiq.pipeline import process_document

    result = process_document(sample_pdf)
    assert result.normalized.buyer_name == "Acme Industries Private Limited"
    assert result.normalized.vendor_address == "123 MG Road, Pune, Maharashtra - 411001"


def test_a_bare_numeric_invoice_number_is_accepted(tmp_path):
    """Small traders number invoices 1, 2, 3; requiring three characters
    dropped them silently instead of flagging them."""
    from pdf_builder import build_pdf

    from invoiceiq.pipeline import process_document

    lines = [
        (40, 50, "SHREE GANESH TRADERS", 14),
        (40, 70, "GSTIN: 27AAPFU0939F1ZV", 9),
        (380, 50, "Invoice No: 43", 9),
        (380, 64, "Date: 14-12-2026", 9),
        (40, 150, "Bill To: Acme Industries Private Limited", 9),
        (40, 200, "Description", 9),
        (40, 225, "A4 Paper Ream 75 GSM", 9),
        (505, 225, "2500.00", 9),
        (360, 300, "Subtotal", 9),
        (505, 300, "2500.00", 9),
        (360, 330, "Grand Total", 10),
        (505, 330, "2500.00", 10),
    ]
    result = process_document(build_pdf(lines, tmp_path / "short.pdf"))
    assert result.normalized.invoice_number == "43"


def test_round_off_is_read_with_its_sign(tmp_path):
    """The defect chain this came from: an unparsed "-0.40" made the extractor
    take the grand total as the round-off, and the solver then overwrote the
    correct total with a fabricated one."""
    from pdf_builder import build_pdf

    from invoiceiq.pipeline import process_document

    lines = [
        (40, 50, "SHREE GANESH TRADERS", 14),
        (40, 70, "GSTIN: 27AAPFU0939F1ZV", 9),
        (380, 50, "Invoice No: SGT/2026/0142", 9),
        (380, 64, "Date: 14-12-2026", 9),
        (40, 150, "Bill To: Acme Industries Private Limited", 9),
        (40, 200, "Description", 9),
        (40, 225, "A4 Paper Ream 75 GSM", 9),
        (505, 225, "2800.00", 9),
        (360, 300, "Subtotal", 9),
        (505, 300, "2800.00", 9),
        (360, 315, "IGST 18%", 9),
        (505, 315, "504.40", 9),
        (360, 330, "Round Off", 9),
        (505, 330, "-0.40", 9),
        (360, 350, "Grand Total", 10),
        (505, 350, "3304.00", 10),
    ]
    result = process_document(build_pdf(lines, tmp_path / "roundoff.pdf"))

    assert str(result.normalized.round_off) == "-0.40"
    assert str(result.normalized.total) == "3304.00"
    # The correct total must survive: nothing should have been "corrected".
    assert [c.field for c in result.corrections if c.field == "total"] == []


def _gstin_attribution(tmp_path, lines):
    """Run the rules engine over a small page and report the two GSTINs."""
    from pdf_builder import build_pdf

    from invoiceiq.engines.rules import RulesEngine
    from invoiceiq.ingest import load_document

    path = build_pdf(lines, tmp_path / "gstin.pdf")
    extraction = RulesEngine().extract(load_document(str(path)).pages)
    return (
        extraction.vendor_gstin.value if extraction.vendor_gstin else None,
        extraction.buyer_gstin.value if extraction.buyer_gstin else None,
    )


VENDOR = "27AAPFU0939F1ZV"
BUYER = "29AABCU9603R1ZJ"


def test_place_of_supply_above_the_gstin_does_not_steal_it(tmp_path):
    """ "Place of supply" used to open a four-line buyer block.

    It is a tax attribute printed in the header, not a heading for the
    recipient's address block. On the common layout that prints it above the
    supplier's GSTIN, the supplier's own GSTIN was attributed to the buyer and
    vendor_gstin came back empty - the exact error the block tracking exists to
    prevent, and the one the code calls the worst possible here, because a
    buyer's GSTIN passes every checksum and would silently authorise a wrong
    ITC claim. Every synthetic invoice prints it below the GSTIN, so the corpus
    scored 1.000 throughout.
    """
    vendor, buyer = _gstin_attribution(
        tmp_path,
        [
            (40, 50, "APEX PAPER AND SONS", 14),
            (40, 70, "Place of Supply: Maharashtra (27)", 9),
            (40, 90, f"GSTIN: {VENDOR}", 9),
            (360, 300, "Grand Total", 10),
            (505, 300, "2950.00", 10),
        ],
    )

    assert vendor == VENDOR
    assert buyer is None


def test_a_bill_to_block_still_claims_the_second_gstin(tmp_path):
    """The case the block tracking was added for must keep working."""
    vendor, buyer = _gstin_attribution(
        tmp_path,
        [
            (40, 50, "APEX PAPER AND SONS", 14),
            (40, 70, f"GSTIN: {VENDOR}", 9),
            (40, 130, "Bill To:", 9),
            (40, 150, "Zenith Retail Private Limited", 9),
            (40, 170, f"GSTIN: {BUYER}", 9),
        ],
    )

    assert vendor == VENDOR
    assert buyer == BUYER


def test_place_of_supply_inside_a_bill_to_block_does_not_break_it(tmp_path):
    """It often is printed inside the recipient's block; the block must hold."""
    vendor, buyer = _gstin_attribution(
        tmp_path,
        [
            (40, 50, "APEX PAPER AND SONS", 14),
            (40, 70, f"GSTIN: {VENDOR}", 9),
            (40, 130, "Bill To:", 9),
            (40, 150, "Zenith Retail Private Limited", 9),
            (40, 170, "Place of Supply: Karnataka (29)", 9),
            (40, 190, f"GSTIN: {BUYER}", 9),
        ],
    )

    assert vendor == VENDOR
    assert buyer == BUYER


# --- two-column headers ---------------------------------------------------
#
# A great many invoices print the supplier top-left and "Bill To" top-right,
# which puts the heading on the same visual *line* as the supplier's name and
# both GSTINs on one line below it. Tracking buyer blocks by line alone then
# marked every GSTIN on those lines as the recipient's: the supplier's GSTIN
# was lost, vendor_name picked up a line item, and buyer_name came back empty.
# None of the four synthetic templates is two-up, so the corpus read 1.000.

VENDOR_NAME = "APEX PAPER AND SONS"
BUYER_NAME = "Zenith Retail Private Limited"
VENDOR_ADDRESS = "12 Industrial Estate, Pune 411001"
LONG_VENDOR_ADDRESS = "351, Industrial Estate Phase II, Howrah, West Bengal - 221896"
_TAIL = [
    (40, 130, "Invoice No: AP/2026-27/0042", 9),
    (40, 146, "Date: 18-Jan-2026", 9),
    (40, 200, "A4 Paper Ream 75 GSM", 9),
    (505, 200, "2500.00", 9),
    (360, 260, "Subtotal", 9),
    (505, 260, "2500.00", 9),
    (360, 312, "Grand Total", 10),
    (505, 312, "2950.00", 10),
]

HEADER_LAYOUTS = {
    # supplier left, "Bill To" right - the common two-up header
    "buyer_right": [
        (40, 50, VENDOR_NAME, 13),
        (330, 50, "Bill To:", 10),
        (40, 68, VENDOR_ADDRESS, 8),
        (330, 68, BUYER_NAME, 8),
        (40, 84, f"GSTIN: {VENDOR}", 9),
        (330, 84, f"GSTIN: {BUYER}", 9),
    ],
    # the same thing mirrored, which some templates do
    "buyer_left": [
        (330, 50, VENDOR_NAME, 13),
        (40, 50, "Bill To:", 10),
        (330, 68, VENDOR_ADDRESS, 8),
        (40, 68, BUYER_NAME, 8),
        (330, 84, f"GSTIN: {VENDOR}", 9),
        (40, 84, f"GSTIN: {BUYER}", 9),
    ],
    # single column, recipient below the supplier
    "stacked": [
        (40, 50, VENDOR_NAME, 13),
        (40, 68, VENDOR_ADDRESS, 8),
        (40, 84, f"GSTIN: {VENDOR}", 9),
        (40, 104, "Bill To:", 9),
        (40, 120, BUYER_NAME, 9),
        (40, 136, f"GSTIN: {BUYER}", 9),
    ],
    # the name on the label's own line
    "inline_label": [
        (40, 50, VENDOR_NAME, 13),
        (40, 68, VENDOR_ADDRESS, 8),
        (40, 84, f"GSTIN: {VENDOR}", 9),
        (40, 104, f"Bill To: {BUYER_NAME}", 9),
        (40, 120, f"GSTIN: {BUYER}", 9),
    ],
    # the supplier's address runs past the midpoint between the two headings,
    # so a single column boundary taken from the heading line put its tail in
    # the recipient's column: buyer_name came back empty and the address lost
    # its PIN code. One invoice in 400 was wide enough to hit this.
    "buyer_right_wide_address": [
        (40, 50, VENDOR_NAME, 13),
        (330, 50, "Bill To:", 10),
        (40, 68, LONG_VENDOR_ADDRESS, 8),
        (330, 68, BUYER_NAME, 8),
        (40, 84, f"GSTIN: {VENDOR}", 9),
        (330, 84, f"GSTIN: {BUYER}", 9),
    ],
    # an inline label with an unrelated field in the next column along
    "inline_label_with_neighbour": [
        (40, 50, VENDOR_NAME, 13),
        (40, 68, VENDOR_ADDRESS, 8),
        (40, 84, f"GSTIN: {VENDOR}", 9),
        (40, 104, f"Bill To: {BUYER_NAME}", 9),
        (380, 104, "Vehicle No: MH12AB1234", 9),
        (40, 120, f"GSTIN: {BUYER}", 9),
    ],
}


@pytest.mark.parametrize("layout", sorted(HEADER_LAYOUTS))
def test_supplier_and_recipient_are_told_apart_in_every_header_layout(tmp_path, layout):
    from pdf_builder import build_pdf

    from invoiceiq.engines.rules import RulesEngine
    from invoiceiq.ingest import load_document

    two_up = {"buyer_right", "buyer_left", "buyer_right_wide_address"}
    lines = HEADER_LAYOUTS[layout] + (_TAIL if layout in two_up else _TAIL[2:])
    path = build_pdf(lines, tmp_path / f"{layout}.pdf")
    extraction = RulesEngine().extract(load_document(str(path)).pages)

    def value(field):
        found = getattr(extraction, field, None)
        return found.value if found else None

    assert value("vendor_gstin") == VENDOR, "the supplier's GSTIN authorises the ITC claim"
    assert value("buyer_gstin") == BUYER
    assert value("vendor_name") == VENDOR_NAME
    assert value("buyer_name") == BUYER_NAME
    if layout == "buyer_right_wide_address":
        # the whole address, PIN code included - the column split must follow
        # the gap on this line, not the one on the heading line above it
        assert value("vendor_address") == LONG_VENDOR_ADDRESS
