"""Answer plain-English questions about the extracted invoices.

"How much did we spend on travel last month?" is the question an accounts team
actually asks, and it should not require writing SQL or reading a chart. This
module turns such a question into a small structured query - a metric, a date
window and optional vendor/category filters - runs it through
:mod:`invoiceiq.db.repo`, and returns both a one-line answer and the rows
behind it.

It is deliberately a *parser*, not a language model:

* the answer is computed from the database, so it cannot be wrong about a
  number the way a generated answer can;
* it runs offline, with no API key and no invoice data leaving the machine;
* when it does not understand, it says so and lists what it can answer,
  instead of guessing and returning a confident wrong total.

Only ``APPROVED`` and ``AUTO_APPROVED`` documents are counted, because those
are the only figures anyone should report from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

ZERO = Decimal("0")

MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

# What the parser can answer, shown back to the user when it cannot.
EXAMPLES = (
    "How much did we spend on travel last month?",
    "Total GST paid to Shree Ganesh Traders in November 2026",
    "Top vendors this year",
    "How much input tax credit is available in FY 2026-27?",
    "How many invoices are waiting for review?",
    "Spend by category this quarter",
)

_STOPWORDS = {
    "the",
    "a",
    "an",
    "in",
    "on",
    "for",
    "of",
    "to",
    "from",
    "we",
    "did",
    "do",
    "was",
    "is",
    "are",
    "much",
    "many",
    "how",
    "what",
    "total",
    "spend",
    "spent",
    "paid",
    "pay",
    "invoice",
    "invoices",
    "bill",
    "bills",
    "show",
    "me",
    "all",
    "last",
    "this",
    "month",
    "year",
    "quarter",
    "week",
    "vendor",
    "vendors",
    "category",
    "categories",
    "gst",
    "tax",
    "itc",
    "credit",
    "input",
    "available",
    "and",
    "by",
    "between",
    "during",
    "since",
    "over",
    "top",
    "biggest",
    "largest",
}


@dataclass
class Answer:
    """A parsed question, the figures it resolved to, and a sentence."""

    question: str
    understood: bool
    metric: str = "spend"
    answer: str = ""
    rows: list[dict[str, Any]] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)
    suggestions: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "understood": self.understood,
            "metric": self.metric,
            "answer": self.answer,
            "rows": self.rows,
            "filters": {
                k: (v.isoformat() if isinstance(v, date) else v) for k, v in self.filters.items()
            },
            "suggestions": list(self.suggestions),
        }


def fiscal_year(start_year: int) -> tuple[date, date]:
    """Indian financial year: 1 April to 31 March."""
    return date(start_year, 4, 1), date(start_year + 1, 3, 31)


def _month_window(year: int, month: int) -> tuple[date, date]:
    end_year, end_month = (year + 1, 1) if month == 12 else (year, month + 1)
    return date(year, month, 1), date(end_year, end_month, 1) - _one_day()


def _one_day():
    from datetime import timedelta

    return timedelta(days=1)


def parse_period(question: str, today: date | None = None) -> tuple[date | None, date | None, str]:
    """Find the date window in a question.

    Returns ``(date_from, date_to, label)``; the dates are ``None`` when the
    question names no period, which means "everything on file".
    """
    today = today or date.today()
    text = question.lower()

    # "FY 2026-27" / "FY2026" / "financial year 2026-27"
    fy = re.search(r"\b(?:fy|financial year)\s*(20\d{2})(?:\s*[-/]\s*(\d{2,4}))?", text)
    if fy:
        start, end = fiscal_year(int(fy.group(1)))
        return start, end, f"FY {start.year}-{str(end.year)[-2:]}"

    # "November 2026" / "Nov 2026" / "in November"
    named = re.search(r"\b(" + "|".join(MONTHS) + r")\b\s*(\d{4})?", text)
    if named:
        month = MONTHS[named.group(1)]
        year = int(named.group(2)) if named.group(2) else today.year
        # "in November" asked in January means last November, not next one.
        if not named.group(2) and month > today.month:
            year -= 1
        start, end = _month_window(year, month)
        return start, end, start.strftime("%B %Y")

    # "2026-11". Only 01-12: the month is taken straight to date(), and
    # "spend in 2026-27" - which is how a financial year is written here - used
    # to reach it and raise "month must be in 1..12" out of GET /ask as a 500.
    iso = re.search(r"\b(20\d{2})-(0[1-9]|1[0-2])\b", text)
    if iso:
        start, end = _month_window(int(iso.group(1)), int(iso.group(2)))
        return start, end, start.strftime("%B %Y")

    # "2026-27" with no "FY" in front. In Indian accounting that is the
    # financial year, and writing it without the prefix is normal. Accepted
    # only when the second half really is the next year, so an ambiguous
    # "2011-12" is still read as December 2011 by the branch above - the
    # explicit "FY 2011-12" is there for the other reading.
    span = re.search(r"\b(20\d{2})\s*[-/]\s*(\d{2,4})\b", text)
    if span:
        first, second = int(span.group(1)), int(span.group(2))
        next_year = first + 1
        if second == (next_year % 100 if len(span.group(2)) == 2 else next_year):
            start, end = fiscal_year(first)
            return start, end, f"FY {start.year}-{str(end.year)[-2:]}"

    if "last month" in text:
        year, month = (today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1)
        start, end = _month_window(year, month)
        return start, end, start.strftime("%B %Y")
    if "this month" in text:
        start, end = _month_window(today.year, today.month)
        return start, today, start.strftime("%B %Y")
    if "last year" in text:
        return date(today.year - 1, 1, 1), date(today.year - 1, 12, 31), str(today.year - 1)
    if "this year" in text:
        return date(today.year, 1, 1), today, str(today.year)
    if "this quarter" in text or "last quarter" in text:
        quarter = (today.month - 1) // 3
        if "last quarter" in text:
            quarter -= 1
        year = today.year + (quarter // 4)
        quarter %= 4
        start = date(year, quarter * 3 + 1, 1)
        end = _month_window(year, quarter * 3 + 3)[1]
        return start, min(end, today) if end > today else end, f"Q{quarter + 1} {year}"
    if "year to date" in text or "ytd" in text:
        return date(today.year, 1, 1), today, f"{today.year} to date"

    plain_year = re.search(r"\b(20\d{2})\b", text)
    if plain_year:
        year = int(plain_year.group(1))
        return date(year, 1, 1), date(year, 12, 31), str(year)

    return None, None, "all time"


def parse_metric(question: str) -> str:
    """Which number is being asked for."""
    text = question.lower()
    if re.search(r"\b(itc|input tax credit)\b", text):
        return "itc"
    if re.search(r"\b(how many|number of|count)\b", text):
        return "count"
    if re.search(r"\b(gst|tax|cgst|sgst|igst)\b", text):
        return "tax"
    if re.search(r"\b(top|biggest|largest|most)\b", text) or "by vendor" in text:
        return "top_vendors"
    if "by category" in text or "per category" in text:
        return "by_category"
    return "spend"


def _keywords(question: str) -> list[str]:
    words = re.findall(r"[a-z&]+", question.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 2]


def match_category(question: str, names: list[str]) -> str | None:
    """Match a category by name or by any word in it ("travel", "office")."""
    text = question.lower()
    for name in sorted(names, key=len, reverse=True):
        if name.lower() in text:
            return name
    words = set(_keywords(question))
    for name in sorted(names, key=len, reverse=True):
        parts = {w for w in re.findall(r"[a-z]+", name.lower()) if len(w) > 2}
        if parts & words:
            return name
    return None


def match_vendor(question: str, names: list[str]) -> str | None:
    """Match a vendor name, allowing for how people actually type them.

    Exact substring first; then fuzzy, so "shree ganesh" finds
    "SHREE GANESH TRADERS PVT LTD".
    """
    text = question.lower()
    candidates = [n for n in names if n]
    for name in sorted(candidates, key=len, reverse=True):
        if name.lower() in text:
            return name

    from invoiceiq.vendors import normalize_name

    words = _keywords(question)
    if not words:
        return None
    try:
        from rapidfuzz import fuzz
    except ModuleNotFoundError:  # pragma: no cover - core dependency
        return None

    phrase = " ".join(words)
    best, best_score = None, 0.0
    for name in candidates:
        score = fuzz.partial_token_sort_ratio(phrase, normalize_name(name))
        if score > best_score:
            best, best_score = name, score
    return best if best_score >= 85 else None


def _money(value: Decimal) -> str:
    """Indian digit grouping: 12,34,567.89."""
    quantized = f"{Decimal(value):.2f}"
    whole, _, fraction = quantized.partition(".")
    sign, whole = ("-", whole[1:]) if whole.startswith("-") else ("", whole)
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        head = re.sub(r"(?<=\d)(?=(\d\d)+$)", ",", head)
        whole = f"{head},{tail}"
    return f"{sign}Rs {whole}.{fraction}"


def answer(question: str, session, today: date | None = None) -> Answer:
    """Parse ``question``, run it against the database and phrase the result.

    ``session`` is a SQLAlchemy session; it is passed in rather than opened
    here so the API can reuse its request-scoped one.
    """
    from invoiceiq.config import get_categories
    from invoiceiq.db import repo
    from invoiceiq.schema import Status

    question = (question or "").strip()
    if not question:
        return Answer(
            question=question,
            understood=False,
            answer="Ask a question about the invoices on file.",
            suggestions=EXAMPLES,
        )

    metric = parse_metric(question)
    date_from, date_to, period = parse_period(question, today)
    vendor = match_vendor(question, repo.vendor_names(session))
    category = match_category(question, list(get_categories().keywords))
    # A vendor name is a better explanation of a phrase than a category guess
    # drawn from the same words, so it wins when both matched.
    if vendor and category and category.lower() not in question.lower():
        category = None

    filters: dict[str, Any] = {"period": period, "date_from": date_from, "date_to": date_to}
    if vendor:
        filters["vendor"] = vendor
    if category:
        filters["category"] = category

    scope = []
    if category:
        scope.append(f"on {category.lower()}")
    if vendor:
        scope.append(f"with {vendor}")
    where = (" " + " ".join(scope)) if scope else ""
    when = "" if period == "all time" else f" in {period}"

    if metric == "count":
        pending = bool(re.search(r"\b(review|pending|waiting|flagged|doubt)\b", question.lower()))
        if pending:
            count = repo.count_documents(session, status=str(Status.NEEDS_REVIEW))
            return Answer(
                question=question,
                understood=True,
                metric="count",
                filters=filters,
                answer=f"{count} document(s) are waiting for review.",
                rows=[{"key": "NEEDS_REVIEW", "invoices": count}],
            )
        figures = repo.totals(session, date_from, date_to, vendor, category)
        return Answer(
            question=question,
            understood=True,
            metric="count",
            filters=filters,
            answer=f"{figures['invoices']} invoice(s){where}{when}.",
            rows=[{"key": period, **_as_floats(figures)}],
        )

    if metric in {"top_vendors", "by_category"}:
        group = "vendor" if metric == "top_vendors" else "category"
        rows = repo.spend_by(session, group_by=group, date_from=date_from, date_to=date_to)[:10]
        if not rows:
            return Answer(
                question=question,
                understood=True,
                metric=metric,
                filters=filters,
                answer=f"No accepted invoices{when}.",
            )
        top = rows[0]
        return Answer(
            question=question,
            understood=True,
            metric=metric,
            filters=filters,
            answer=(
                f"Top {group}{when}: {top['key']} at {_money(top['total'])} "
                f"across {top['invoices']} invoice(s)."
            ),
            rows=[{"key": r["key"], **_as_floats(r)} for r in rows],
        )

    figures = repo.totals(session, date_from, date_to, vendor, category)
    if figures["invoices"] == 0:
        return Answer(
            question=question,
            understood=True,
            metric=metric,
            filters=filters,
            answer=f"No accepted invoices found{where}{when}.",
        )

    if metric == "tax":
        text = (
            f"GST{where}{when}: {_money(figures['tax'])} on a taxable value of "
            f"{_money(figures['taxable'])}, across {figures['invoices']} invoice(s)."
        )
    elif metric == "itc":
        text = (
            f"Input tax credit available{where}{when}: {_money(figures['itc'])} "
            f"of {_money(figures['tax'])} GST charged "
            f"({figures['invoices']} invoice(s))."
        )
    else:
        text = (
            f"Spend{where}{when}: {_money(figures['total'])} "
            f"({_money(figures['tax'])} of that is GST) "
            f"across {figures['invoices']} invoice(s)."
        )

    return Answer(
        question=question,
        understood=True,
        metric=metric,
        filters=filters,
        answer=text,
        rows=[{"key": period, **_as_floats(figures)}],
    )


def _as_floats(figures: dict[str, Any]) -> dict[str, Any]:
    """JSON-friendly copy: Decimal is exact but not serialisable as a number."""
    return {
        key: (float(value) if isinstance(value, Decimal) else value)
        for key, value in figures.items()
        if key != "key"
    }
