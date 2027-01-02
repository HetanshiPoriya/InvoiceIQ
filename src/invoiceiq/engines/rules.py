"""The rules baseline: regex plus positional heuristics.

Build the dumb thing first. This engine needs no GPU, no training data and no
weights, and it sets the number every ML model has to beat - without it, "92%
field F1" means nothing. It is also the fallback when no fine-tuned checkpoint
is available, so the system always does *something*.

How it works: keyword anchors ("Total", "GSTIN", "Invoice No") on each visual
line, then take the value to the right of (or below) the anchor. Expect roughly
50-70% field accuracy: it is fine on the layouts it was tuned against and falls
apart on new ones, which is the whole argument for a layout model.
"""

from __future__ import annotations

import re

from invoiceiq.document import Page, Word
from invoiceiq.engines.base import ExtractionEngine
from invoiceiq.ocr.reading_order import group_into_lines, line_text, split_into_columns
from invoiceiq.postprocess.line_items import description_span, table_columns, table_region
from invoiceiq.postprocess.normalize import GSTIN_PATTERN, parse_amount
from invoiceiq.schema import ExtractedField, InvoiceExtraction, LineItem, Source, union_box

# Where the recipient's column sits on a two-column header: the centre of that
# column, and the centres of every column on the heading line. Rows below are
# attributed to whichever centre they sit nearest, so a row wider than the
# heading above it still lands in the right column.
ColumnAnchor = tuple[float, tuple[float, ...]]

GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
GSTIN_LOOSE_RE = re.compile(
    r"\b[0-9O]{2}[A-Z]{5}[0-9OILSB]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", re.IGNORECASE
)
INVOICE_NO_RE = re.compile(
    # Longest alternative first, and \b on both sides, so "inv" cannot match
    # inside "Invoice" and capture the remainder of the word.
    r"\b(?:tax\s+invoice|invoice|bill|inv)\b\.?\s*(?:no|number|num|#)?\b\.?\s*[:\-#]\s*"
    # One character is enough after an explicit label: small traders really do
    # number invoices 1, 2, 3, and requiring three characters silently dropped
    # every such invoice number rather than flagging it.
    r"([A-Z0-9][A-Z0-9/\-_]*)",
    re.IGNORECASE,
)
DATE_RE = re.compile(
    r"\b(\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}"
    r"|\d{4}[./\-]\d{1,2}[./\-]\d{1,2}"
    r"|\d{1,2}[\s\-]*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*[\s\-,]*\d{2,4})\b",
    re.IGNORECASE,
)
#: An amount *token*, as printed. Negatives matter more than they look: round-off
#: is very often negative ("-0.40"), and a discount or credit may print as
#: "(1,200.00)" or "1,200.00-" depending on the accounting package. Without
#: these, the token is not recognised as an amount at all, the extractor looks
#: further down the page, and picks up the next row's figure instead.
#: Three decimals, not two: money carries two, but the GST rules allow three on
#: a quantity and Indian invoices print them ("10.000 NOS"). This is token
#: *detection*, so being generous costs nothing - parse_amount still decides
#: what the value is. Every synthetic invoice prints an integer quantity with a
#: unit ("6 Pcs"), so the corpus never exercised the decimal form.
AMOUNT_TOKEN_RE = re.compile(r"^\(?-?[\u20b9]?-?[\d,]+(?:\.\d{1,3})?-?\)?$")
HSN_RE = re.compile(r"^\d{4,8}$")
PERCENT_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})?)\s*%?$")

# Anchor keywords per money field, most specific first. "Total" is matched last
# on purpose: "Sub Total" and "Total Tax" contain it.
AMOUNT_ANCHORS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "subtotal",
        ("sub total", "subtotal", "sub-total", "taxable value", "taxable amount", "gross amount"),
    ),
    ("discount", ("discount", "less discount")),
    ("cgst", ("cgst", "central gst", "c.gst")),
    ("sgst", ("sgst", "state gst", "s.gst", "utgst")),
    ("igst", ("igst", "integrated gst", "i.gst")),
    ("cess", ("cess",)),
    ("round_off", ("round off", "rounding", "round-off", "roundoff")),
    (
        "total",
        ("grand total", "total amount", "net amount", "amount payable", "invoice total", "total"),
    ),
)
STOP_LINE_KEYWORDS = (
    "sub total",
    "subtotal",
    "taxable",
    "total",
    "cgst",
    "sgst",
    "igst",
    # A multi-page invoice prints a continuation note under the last row of the
    # page. It sits inside the table's bounding box, and "page 2 of 2" is two
    # amount-shaped tokens, so it was being read as a line item worth 2.00.
    "continued on page",
    "continued overleaf",
    "carried forward",
    "brought forward",
    "contd.",
)
#: Lines describing the *recipient* must never be mistaken for the supplier.
BUYER_LINE_KEYWORDS = (
    "bill to",
    "billed to",
    "ship to",
    "buyer",
    "consignee",
    "recipient",
    "customer",
    "party",
    "sold to",
)
# "Place of supply" is deliberately NOT here. It is a tax attribute printed in
# the header, not a heading for the recipient's address block, and it was
# opening a BUYER_BLOCK_LINES-long buyer block. On the common layout that
# prints it above the supplier's GSTIN, the supplier's own GSTIN was then
# attributed to the buyer and vendor_gstin came back empty - the exact error
# the block tracking exists to prevent. Every synthetic invoice happens to
# print it below the GSTIN, so the corpus scored 1.000 throughout.
#: Labels introducing the recipient's name. Ordered longest-first so
#: "billed to" is not matched as "bill to" with a stray "ed to" left behind.
BUYER_NAME_LABELS = (
    "billed to",
    "bill to",
    "consignee",
    "buyer",
    "sold to",
    "ship to",
    "customer name",
    "customer",
)
#: Labels that mark a return to the supplier's own details, ending a recipient
#: address block.
SELLER_LINE_KEYWORDS = (
    "seller",
    "supplier",
    "vendor",
    "sold by",
    "from:",
    "our gstin",
    "tax invoice",
    "bank details",
    "terms",
    "description",
    "hsn",
)
#: Tokens that begin invoice metadata. On many layouts the business name and
#: "Invoice No: ..." sit on the same visual line, so the line is trimmed at the
#: first of these rather than thrown away.
META_TOKENS = frozenset(
    {
        "invoice",
        "inv",
        "bill",
        "date",
        "dated",
        "gstin",
        "gst",
        "no",
        "no.",
        "no:",
        "tax",
        "phone",
        "ph",
        "ph:",
        "mob",
        "mobile",
        "email",
        "tel",
        "tel:",
        "#",
    }
)
WORDS_ANCHORS = ("amount in words", "rupees in words", "in words", "amount (in words)")


def _field(words: list[Word], confidence: float, source: Source = Source.RULE) -> ExtractedField:
    boxes = [w.bbox for w in words if w.bbox]
    return ExtractedField(
        value=" ".join(w.text for w in words),
        confidence=confidence,
        bbox=union_box(boxes) if boxes else None,
        page=words[0].page if words else 0,
        source=source,
    )


def _words_after_label(line: list[Word], label: str) -> list[Word]:
    """The words of ``line`` that follow ``label``.

    Works word by word rather than on the joined string, because the caller
    needs real ``Word`` objects - they carry the coordinates the review UI
    draws boxes from, which a sliced string would lose.
    """
    accumulated = ""
    for index, word in enumerate(line):
        accumulated = f"{accumulated} {word.text}".strip().lower()
        if label in accumulated:
            remainder = line[index + 1 :]
            # The label may end mid-word ("Bill To:Acme"); nothing to do about
            # the split token itself, but drop a bare separator if it is one.
            return [w for w in remainder if w.text.strip(" :-")]
    return []


def _looks_like_address(text: str) -> bool:
    """Is this a postal address rather than a business name?

    Indian addresses end in a six-digit PIN code and usually open with a house,
    plot or door number. Business names do neither, which makes this a cheap
    and reliable way to stop the address - printed directly beneath the name,
    in the same block, and longer than it - from being taken for the name.
    """
    if re.search(r"\b\d{6}\b", text):
        return True
    if re.match(r"^\s*(?:no\.?\s*)?\d+\s*[,/-]", text, re.IGNORECASE):
        return True
    return text.count(",") >= 2 and any(ch.isdigit() for ch in text)


def _trim_at_metadata(line: list[Word]) -> list[Word]:
    """Keep the leading words of a line, stopping at invoice metadata."""
    kept: list[Word] = []
    for word in line:
        token = word.text.lower().strip(":.,-")
        if token in META_TOKENS and kept:
            break
        if token in META_TOKENS and not kept:
            return []  # the line *starts* with metadata: not a business name
        kept.append(word)
    return kept


def _trim_at_column_gap(words: list[Word]) -> list[Word]:
    """Keep the leading words, stopping where a second column begins.

    Invoices print two columns per visual row - the supplier's address beside
    the invoice date, the recipient's name beside the place of supply - so a
    line of words is often two unrelated fields. Measured on rendered pages,
    gaps inside a phrase run 6-13px while the gap between columns runs
    365-548px, which makes this a far more reliable cut than a list of label
    keywords: it also catches the labels nobody thought to enumerate
    ("Reverse Charge", "Vehicle No", "Transport").

    The threshold is relative to the text size so it holds at any DPI.
    """
    if len(words) < 2:
        return list(words)
    gaps = [words[i + 1].bbox[0] - words[i].bbox[2] for i in range(len(words) - 1)]
    heights = [w.bbox[3] - w.bbox[1] for w in words] or [1]
    line_height = sorted(heights)[len(heights) // 2]
    ordinary = sorted(g for g in gaps if g > 0)
    median_gap = ordinary[len(ordinary) // 2] if ordinary else 0
    threshold = max(3 * median_gap, 2.5 * line_height, 12)

    for index, gap in enumerate(gaps):
        if gap > threshold:
            return words[: index + 1]
    return list(words)


def _amount_words_on_line(line: list[Word]) -> list[Word]:
    return [w for w in line if AMOUNT_TOKEN_RE.match(w.text.replace(" ", ""))]


class RulesEngine(ExtractionEngine):
    """Regex + keyword-anchor extraction. No model, no training."""

    name = "rules"

    #: Confidence attached to rule hits. Deliberately modest: a regex match is
    #: evidence, not certainty, and these feed the same auto-approve threshold
    #: as the models' probabilities.
    ANCHOR_CONFIDENCE = 0.72
    PATTERN_CONFIDENCE = 0.80
    WEAK_CONFIDENCE = 0.50
    #: How many lines after a "Bill To:" heading still count as the recipient's
    #: block. Indian invoice addresses run to three or four lines, and the GSTIN
    #: is normally the last of them.
    BUYER_BLOCK_LINES = 4

    def extract(self, pages: list[Page]) -> InvoiceExtraction:
        extraction = InvoiceExtraction()
        all_words = [w for p in pages for w in (p.words or [])]
        if not all_words:
            return extraction

        lines = group_into_lines(all_words)
        self._extract_gstins(extraction, all_words, lines)
        self._extract_invoice_number(extraction, lines)
        self._extract_dates(extraction, lines)
        self._extract_amounts(extraction, lines)
        self._extract_vendor_name(extraction, pages, lines)
        self._extract_addresses(extraction, lines)
        self._extract_buyer_name(extraction, lines)
        self._extract_amount_in_words(extraction, lines)
        self._extract_place_of_supply(extraction, lines)
        extraction.line_items = self._extract_line_items(pages, all_words)
        return extraction

    # -- fields ---------------------------------------------------------------

    def _extract_gstins(
        self, extraction: InvoiceExtraction, words: list[Word], lines: list[list[Word]]
    ) -> None:
        """First GSTIN on the page is the vendor's; a second one is the buyer's.

        Printed layout backs the heuristic up: the supplier's details head the
        invoice, the recipient's follow. An explicit label wins over position.
        """
        found: list[tuple[Word, bool]] = []  # (word, labelled_as_buyer)
        # "Bill To:" heads an address block, and the GSTIN usually sits two or
        # three lines below it on its own line. Treating only the heading line
        # as the buyer's would attribute that GSTIN to the vendor - which is
        # the worst possible error here, because the buyer's own GSTIN passes
        # every checksum and would silently authorise a wrong ITC claim.
        #
        # The block is also a *column* when the layout is two up: a great many
        # invoices print the supplier top-left and "Bill To" top-right, which
        # puts the heading on the same visual line as the supplier's name and
        # both GSTINs on one line below it. Tracking lines alone then marked
        # every GSTIN on those lines as the buyer's, losing the supplier's
        # entirely. So when a buyer heading has content to its left, it heads a
        # column, and only words to the right of it belong to the recipient.
        buyer_context = 0
        buyer_column: ColumnAnchor | None = None  # None: the whole width
        for line in lines:
            text = line_text(line)
            lowered = text.lower()
            if any(kw in lowered for kw in BUYER_LINE_KEYWORDS):
                buyer_context = self.BUYER_BLOCK_LINES
                buyer_column = self._buyer_column(line, BUYER_LINE_KEYWORDS)
            elif any(kw in lowered for kw in SELLER_LINE_KEYWORDS):
                buyer_context = 0  # back to the supplier's details
                buyer_column = None
            elif buyer_context:
                buyer_context -= 1

            for match in GSTIN_RE.finditer(text.upper()):
                anchor = self._word_containing(line, match.group(0))
                if anchor is None:
                    continue
                in_buyer_column = buyer_column is None or any(
                    anchor is w for w in self._inside_column(line, buyer_column)
                )
                found.append((anchor, buyer_context > 0 and in_buyer_column))

        if not found:  # retry with the OCR-tolerant pattern
            for word in words:
                if GSTIN_LOOSE_RE.fullmatch(word.text.strip()):
                    found.append((word, False))

        buyer = next((w for w, is_buyer in found if is_buyer), None)
        vendor = next((w for w, is_buyer in found if not is_buyer), None)
        # Deliberately no fallback from buyer to vendor: if the only GSTIN on
        # the page is the recipient's, the supplier's was lost, and inventing
        # one from the buyer's is worse than leaving it blank for review.
        if buyer is None and len(found) > 1:
            buyer = next((w for w, _ in found if w is not vendor), None)

        confidence = (
            self.PATTERN_CONFIDENCE
            if vendor is not None and GSTIN_PATTERN.match(vendor.text.upper())
            else self.WEAK_CONFIDENCE
        )
        if vendor is not None:
            extraction.vendor_gstin = _field([vendor], confidence)
        if buyer is not None:
            extraction.buyer_gstin = _field([buyer], confidence)

    @staticmethod
    def _aligned_groups(line: list[Word], anchor: ColumnAnchor) -> list[list[Word]]:
        """The line's column groups that belong to an anchoring heading.

        Matching on a single x threshold is not enough: columns are not the
        same width on every row. A supplier address long enough to run past the
        midpoint between the two headings put its PIN code in the recipient's
        column, which cost that invoice both its address and its buyer name. So
        each line is split into its own columns, and each of those groups goes
        to whichever column of the *heading* line its centre sits closest to.
        Distance to a centre, rather than a fixed boundary, is what makes this
        work in either order - the recipient may be the left column or the
        right one - and what lets a row be wider than the heading above it.
        """
        buyer_centre, centres = anchor
        groups = []
        for group in split_into_columns(line):
            centre = (min(w.bbox[0] for w in group) + max(w.bbox[2] for w in group)) / 2
            nearest = min(centres, key=lambda c: abs(c - centre))
            if nearest == buyer_centre:
                groups.append(group)
        return groups

    @classmethod
    def _inside_column(cls, line: list[Word], anchor: ColumnAnchor | None) -> list[Word]:
        """The words of a line that belong to an anchoring heading's column.

        With no anchor - a heading that spans the width - the line is returned
        as it is, so single-column layouts behave exactly as before.
        """
        if anchor is None:
            return list(line)
        return [w for group in cls._aligned_groups(line, anchor) for w in group]

    @classmethod
    def _outside_column(cls, line: list[Word], anchor: ColumnAnchor | None) -> list[Word]:
        """The words of a line that belong to some other column.

        An empty list means the anchor covers the line, which is how a
        full-width heading is reported.
        """
        if anchor is None:
            return []
        inside = {id(w) for w in cls._inside_column(line, anchor)}
        return [w for w in line if id(w) not in inside]

    @staticmethod
    def _buyer_column(line: list[Word], keywords: tuple[str, ...]) -> ColumnAnchor | None:
        """The column a buyer heading opens, as centres of the heading line's columns.

        ``None`` means the heading spans the whole width, which is the ordinary
        single-column "Bill To:" at the left margin. When the heading shares its
        line with another column - the supplier's name opposite "Bill To", in
        either order - only that column belongs to the recipient, and the
        boundaries are taken midway between neighbouring columns so nothing
        depends on a guessed margin width.

        The line is split on the same measured gap ``_trim_at_column_gap`` uses:
        gaps inside a phrase run 6-13px on a rendered page while the gap between
        columns runs several hundred, so the split is reliable.
        """
        tokens = [w.text.lower().strip(":,-") for w in line]
        anchor_index: int | None = None
        for keyword in keywords:
            parts = keyword.split()
            for i in range(len(tokens) - len(parts) + 1):
                if tokens[i : i + len(parts)] == parts:
                    anchor_index = i if anchor_index is None else min(anchor_index, i)
                    break
        if anchor_index is None:
            # The substring test matched but the tokens did not line up; keep
            # the full-width behaviour rather than guessing a boundary.
            return None

        groups = split_into_columns(line)
        if len(groups) < 2:
            return None  # a single column: the heading spans the line

        anchor = line[anchor_index]
        centres = tuple(
            (min(w.bbox[0] for w in group) + max(w.bbox[2] for w in group)) / 2 for group in groups
        )
        position = next((i for i, group in enumerate(groups) if anchor in group), None)
        if position is None:  # pragma: no cover - the anchor always lies in a group
            return None
        return centres[position], centres

    @staticmethod
    def _word_containing(line: list[Word], needle: str) -> Word | None:
        key = needle.replace(" ", "").upper()
        for word in line:
            if word.text.replace(" ", "").upper() in key and len(word.text) >= 8:
                return word
        # The GSTIN was split across tokens: return a synthetic merged word.
        parts = [w for w in line if w.text.replace(" ", "").upper() in key]
        if parts:
            return Word(
                text=needle,
                bbox=union_box([w.bbox for w in parts]),
                conf=min(w.conf for w in parts),
                page=parts[0].page,
            )
        return None

    def _extract_invoice_number(
        self, extraction: InvoiceExtraction, lines: list[list[Word]]
    ) -> None:
        for line in lines:
            text = line_text(line)
            match = INVOICE_NO_RE.search(text)
            if not match:
                continue
            value = match.group(1).strip(":-#")
            if DATE_RE.fullmatch(value) or not value:
                continue
            # A bare number is only credible directly after the label; anywhere
            # else it is far more likely to be a quantity or a page number.
            if len(value) < 3 and not value.isdigit():
                continue
            anchor = next(
                (
                    w
                    for w in line
                    if value.upper() in w.text.upper() or w.text.upper() in value.upper()
                ),
                None,
            )
            extraction.invoice_number = ExtractedField(
                value=value,
                confidence=self.ANCHOR_CONFIDENCE,
                bbox=anchor.bbox if anchor else None,
                page=line[0].page,
                source=Source.RULE,
            )
            return

    def _extract_dates(self, extraction: InvoiceExtraction, lines: list[list[Word]]) -> None:
        invoice_date: ExtractedField | None = None
        due_date: ExtractedField | None = None

        for line in lines:
            text = line_text(line)
            lowered = text.lower()
            match = DATE_RE.search(text)
            if not match:
                continue
            anchor = next((w for w in line if match.group(0).split()[0] in w.text), None)
            field = ExtractedField(
                value=match.group(0),
                confidence=self.ANCHOR_CONFIDENCE if "date" in lowered else self.WEAK_CONFIDENCE,
                bbox=anchor.bbox if anchor else None,
                page=line[0].page,
                source=Source.RULE,
            )
            if "due" in lowered:
                if due_date is None:
                    due_date = field
                continue  # a due date is never the invoice date
            # Take the first date found, but let an explicitly labelled "Date:"
            # line override an earlier unlabelled one.
            if invoice_date is None or (
                "date" in lowered and invoice_date.confidence < self.ANCHOR_CONFIDENCE
            ):
                invoice_date = field

        if invoice_date is not None:
            extraction.invoice_date = invoice_date
        if due_date is not None:
            extraction.due_date = due_date

    def _extract_amounts(self, extraction: InvoiceExtraction, lines: list[list[Word]]) -> None:
        """For each money field, find its anchor line and take the last amount on it.

        Invoices print ``Label .......... value`` with the value flush right, so
        the rightmost numeric token on the anchor line is the value. Where the
        anchor line has no number (a two-column summary block), the nearest
        amount below is used.
        """
        assigned: set[int] = set()  # ids of words already claimed by a field

        for field_name, keywords in AMOUNT_ANCHORS:
            existing = getattr(extraction, field_name, None)
            if existing is not None and existing.present:
                continue
            best: tuple[float, ExtractedField, Word] | None = None

            for index, line in enumerate(lines):
                lowered = line_text(line).lower()
                keyword = next((k for k in keywords if k in lowered), None)
                if keyword is None:
                    continue
                # "Total" must not match inside "Sub Total" / "Total Tax".
                if field_name == "total" and any(
                    other in lowered
                    for other in ("sub total", "subtotal", "total tax", "total gst")
                ):
                    continue

                amounts = [w for w in _amount_words_on_line(line) if id(w) not in assigned]
                if not amounts and index + 1 < len(lines):
                    amounts = [
                        w for w in _amount_words_on_line(lines[index + 1]) if id(w) not in assigned
                    ]
                if not amounts:
                    continue

                candidate = amounts[-1]  # flush-right value
                score = len(keyword) + (1.0 if lowered.startswith(keyword) else 0.0)
                field = _field([candidate], self.ANCHOR_CONFIDENCE)
                if best is None or score > best[0]:
                    best = (score, field, candidate)

            if best is not None:
                setattr(extraction, field_name, best[1])
                assigned.add(id(best[2]))

        # Last resort for the total: the largest *decimal* amount in the bottom
        # third of the page. Requiring the decimals matters - a bare integer down
        # there is far more often an HSN code or a quantity than a rupee total.
        if not extraction.total.present and lines:
            tail = lines[int(len(lines) * 0.6) :]
            candidates = [w for line in tail for w in _amount_words_on_line(line) if "." in w.text]
            if candidates:
                largest = max(candidates, key=lambda w: parse_amount(w.text) or 0)
                extraction.total = _field([largest], self.WEAK_CONFIDENCE)

    def _extract_vendor_name(
        self, extraction: InvoiceExtraction, pages: list[Page], lines: list[list[Word]]
    ) -> None:
        """The vendor name is the business name printed at the top of page 1.

        Scored by: near the top, mostly letters, reasonably long, and not one of
        the boilerplate headings ("TAX INVOICE") that sit in the same place.
        """
        if not pages:
            return
        page_height = max(pages[0].height, 1)
        boilerplate = (
            "tax invoice",
            "invoice",
            "bill of supply",
            "gstin",
            "original",
            "duplicate",
            "triplicate",
            "recipient",
            "cash memo",
            "retail invoice",
            "estimate",
            "quotation",
        )
        best: tuple[float, list[Word]] | None = None
        buyer_context = 0
        buyer_column: ColumnAnchor | None = None
        candidates: list[Word] | None = None

        for line in lines[:12]:
            if line[0].page != 0:
                continue
            full_lowered = line_text(line).strip().lower()
            # Same block and column tracking as the GSTIN attribution: "Bill
            # To:" heads an address block whose continuation lines carry no
            # keyword of their own, so testing one line at a time lets the
            # recipient's address be read as the supplier's name - and when the
            # heading sits in a column beside the supplier's name rather than
            # below it, skipping the whole line threw away the name itself.
            candidates = None
            if any(kw in full_lowered for kw in BUYER_LINE_KEYWORDS):
                buyer_context = self.BUYER_BLOCK_LINES
                buyer_column = self._buyer_column(line, BUYER_LINE_KEYWORDS)
                candidates = self._outside_column(line, buyer_column)
                if not candidates:
                    continue  # a full-width heading: all of it is the buyer's
            elif any(kw in full_lowered for kw in SELLER_LINE_KEYWORDS):
                buyer_context = 0
                buyer_column = None
            elif buyer_context:
                buyer_context -= 1
                candidates = self._outside_column(line, buyer_column)
                if not candidates:
                    continue  # still inside the recipient's block

            words = _trim_at_column_gap(_trim_at_metadata(candidates or line))
            if not words:
                continue
            text = line_text(words).strip()
            lowered = text.lower()
            if len(text) < 4 or lowered in boilerplate:
                continue
            if GSTIN_RE.search(text.upper()) or DATE_RE.search(text):
                continue
            letters = sum(c.isalpha() for c in text)
            if letters < len(text) * 0.6:
                continue
            if _looks_like_address(text):
                continue  # the supplier's address prints directly beneath its name

            top_ratio = 1.0 - min(words[0].cy / page_height, 1.0)
            # Position dominates and length is worth little: a postal address
            # is always longer than a business name, so rewarding length in
            # proportion simply hands it the win.
            score = top_ratio * 3 + min(letters / 60, 0.5)
            if any(b in lowered for b in boilerplate):
                score -= 1.0
            if text.isupper():
                score += 0.3  # business names are usually set in caps at the top
            if best is None or score > best[0]:
                best = (score, words)

        if best is not None:
            extraction.vendor_name = _field(best[1], self.ANCHOR_CONFIDENCE)

    def _extract_buyer_name(self, extraction: InvoiceExtraction, lines: list[list[Word]]) -> None:
        """The recipient's name, which follows the "Bill To:" label.

        Two shapes are common and both appear in the wild: the name on the same
        line as the label ("Bill To: Acme Industries") and the name on the line
        beneath it. The label is stripped either way, and anything that looks
        like an address or a GSTIN is rejected so a missing name does not
        silently become the first line of the address.
        """
        for index, line in enumerate(lines):
            text = line_text(line).strip()
            lowered = text.lower()
            label = next((kw for kw in BUYER_NAME_LABELS if kw in lowered), None)
            if label is None:
                continue

            # Same line after the label first, then the line below it. Each
            # candidate is trimmed to its own column *before* being judged: an
            # untrimmed candidate carries whatever sits in the next column
            # ("... Place of Supply: ...", "... Date: 14-12-2026"), and judging
            # that would reject a perfectly good name because of its neighbour.
            #
            # On a two-up header the label heads a column rather than the line,
            # and candidates are confined to it. Without that, a label in the
            # left column read the supplier's name out of the right one, and a
            # label in the right column looked at the supplier's address in the
            # left one, found an address, and gave up.
            column = self._buyer_column(line, BUYER_NAME_LABELS)
            candidates = [self._inside_column(_words_after_label(line, label), column)]
            if index + 1 < len(lines):
                candidates.append(self._inside_column(lines[index + 1], column))

            for candidate in candidates:
                trimmed = _trim_at_column_gap(_trim_at_metadata(candidate))
                if trimmed and self._is_name(line_text(trimmed)):
                    extraction.buyer_name = _field(trimmed, self.ANCHOR_CONFIDENCE)
                    return

    @staticmethod
    def _is_name(text: str) -> bool:
        """A business name, as opposed to an address, a code or a date."""
        text = text.strip(" :-")
        if len(text) < 4:
            return False
        if GSTIN_RE.search(text.upper()) or DATE_RE.search(text):
            return False
        if _looks_like_address(text):
            return False
        letters = sum(c.isalpha() for c in text)
        return letters >= len(text) * 0.6

    def _extract_addresses(self, extraction: InvoiceExtraction, lines: list[list[Word]]) -> None:
        """The supplier's address: the address block nearest the top.

        Addresses are recognised by shape rather than by a label, because most
        invoices never label them - the supplier's address simply sits under
        the supplier's name. The first address-shaped line that is not inside
        the recipient's block is the supplier's.
        """
        buyer_context = 0
        buyer_column: ColumnAnchor | None = None
        for line in lines[:14]:
            if line[0].page != 0:
                continue
            candidates: list[Word] = line
            lowered = line_text(line).strip().lower()
            # The same column tracking as the name and GSTIN passes: on a two-up
            # header the supplier's address shares its line with the recipient's
            # name, so skipping the line outright lost the address entirely -
            # and judging the joined text would have judged both columns at once.
            if any(kw in lowered for kw in BUYER_LINE_KEYWORDS):
                buyer_context = self.BUYER_BLOCK_LINES
                buyer_column = self._buyer_column(line, BUYER_LINE_KEYWORDS)
                candidates = self._outside_column(line, buyer_column)
                if not candidates:
                    continue
            elif any(kw in lowered for kw in SELLER_LINE_KEYWORDS):
                buyer_context = 0
                buyer_column = None
            elif buyer_context:
                buyer_context -= 1
                candidates = self._outside_column(line, buyer_column)
                if not candidates:
                    continue

            text = line_text(candidates).strip()
            if GSTIN_RE.search(text.upper()):
                continue
            if _looks_like_address(text) and len(text) >= 10:
                trimmed = _trim_at_column_gap(candidates)
                extraction.vendor_address = _field(trimmed or candidates, self.ANCHOR_CONFIDENCE)
                return

    def _extract_amount_in_words(
        self, extraction: InvoiceExtraction, lines: list[list[Word]]
    ) -> None:
        for index, line in enumerate(lines):
            lowered = line_text(line).lower()
            if not any(a in lowered for a in WORDS_ANCHORS):
                continue
            text = line_text(line)
            after = re.split(r"(?i)in\s+words\s*[:\-]?", text, maxsplit=1)
            value = after[1].strip() if len(after) > 1 and after[1].strip() else None
            words = line
            if value is None and index + 1 < len(lines):
                words = lines[index + 1]
                value = line_text(words).strip()
            if value:
                extraction.amount_in_words = ExtractedField(
                    value=value,
                    confidence=self.ANCHOR_CONFIDENCE,
                    bbox=union_box([w.bbox for w in words]),
                    page=words[0].page,
                    source=Source.RULE,
                )
                return

    def _extract_place_of_supply(
        self, extraction: InvoiceExtraction, lines: list[list[Word]]
    ) -> None:
        for line in lines:
            text = line_text(line)
            match = re.search(r"(?i)place\s+of\s+supply\s*[:\-]?\s*(.+)", text)
            if match and match.group(1).strip():
                extraction.place_of_supply = ExtractedField(
                    value=match.group(1).strip(),
                    confidence=self.ANCHOR_CONFIDENCE,
                    bbox=union_box([w.bbox for w in line]),
                    page=line[0].page,
                    source=Source.RULE,
                )
                return

    # -- line items -----------------------------------------------------------

    def _extract_line_items(self, pages: list[Page], all_words: list[Word]) -> list[LineItem]:
        """Read the item table between its header row and the totals block.

        Columns are inferred per row from token shape - HSN codes are 4-8
        digits, percentages end in %, the rightmost amount is the line amount -
        which is exactly the brittleness a layout model removes.

        Done one page at a time. The table's bounding box is a y-range, and page
        coordinates restart at the top of every page, so one box computed over a
        whole document also selected whatever sat in that band on every later
        page. A table continuing onto page two needs its own header row found
        there anyway, which is what real continuation pages print.
        """
        items: list[LineItem] = []
        for page in pages:
            items.extend(self._line_items_on_page(page.words or []))
        return [i for i in items if not i.is_empty]

    def _line_items_on_page(self, page_words: list[Word]) -> list[LineItem]:
        if not page_words:
            return []
        region = table_region(page_words)
        if region is None:
            return []
        x1, y1, x2, y2 = region
        columns = table_columns(page_words)
        # Prefer the description column's own heading; fall back to "everything
        # left of the second column" only when no heading names it.
        description_bounds = description_span(page_words)
        description_limit = columns[1] if len(columns) > 1 else None
        body = [w for w in page_words if y1 < w.cy <= y2 and x1 - 5 <= w.cx <= x2 + 5]
        items: list[LineItem] = []

        for line in group_into_lines(body):
            text = line_text(line)
            lowered = text.lower()
            if any(kw in lowered for kw in STOP_LINE_KEYWORDS):
                break  # the totals block starts here
            amounts = _amount_words_on_line(line)
            if not amounts:
                continue

            # A product name legitimately contains numbers - "A4 Paper Ream 75
            # GSM" - and those were being counted among the row's figures, so
            # the 75 came back as the quantity. The figures are whatever sits in
            # the columns to the right of the description.
            if description_bounds is not None:
                beyond = [w for w in amounts if w.cx >= description_bounds[1]]
                if beyond:
                    amounts = beyond

            hsn = next((w for w in line if HSN_RE.match(w.text)), None)

            # The description is everything to the LEFT of the second column,
            # not every non-numeric token: filtering by token shape alone drops
            # the "75" out of "A4 Paper Ream 75 GSM".
            if description_bounds is not None:
                low, high = description_bounds
                description_words = [w for w in line if low - 5 <= w.cx < high]
            elif description_limit is not None:
                description_words = [w for w in line if w.cx < description_limit]
            else:
                column_words = [
                    w
                    for w in line
                    if w is hsn or AMOUNT_TOKEN_RE.match(w.text) or PERCENT_RE.match(w.text)
                ]
                boundary = min((w.bbox[0] for w in column_words), default=None)
                description_words = [
                    w
                    for w in line
                    if (boundary is None or w.bbox[0] < boundary)
                    and not AMOUNT_TOKEN_RE.match(w.text)
                    and not HSN_RE.match(w.text)
                ]
            if not description_words:
                continue
            rate = next(
                (w for w in line if w.text.endswith("%") and PERCENT_RE.match(w.text)), None
            )
            numeric = [w for w in amounts if w is not hsn]
            amount = numeric[-1] if numeric else None
            unit_price = numeric[-2] if len(numeric) >= 2 else None
            quantity = numeric[-3] if len(numeric) >= 3 else None

            items.append(
                LineItem(
                    description=_field(description_words, self.WEAK_CONFIDENCE),
                    hsn_sac=_field([hsn], self.ANCHOR_CONFIDENCE) if hsn else None,
                    quantity=_field([quantity], self.WEAK_CONFIDENCE) if quantity else None,
                    unit_price=_field([unit_price], self.WEAK_CONFIDENCE) if unit_price else None,
                    tax_rate=_field([rate], self.ANCHOR_CONFIDENCE) if rate else None,
                    amount=_field([amount], self.WEAK_CONFIDENCE)
                    if amount
                    else ExtractedField.empty(),
                )
            )

        return items
