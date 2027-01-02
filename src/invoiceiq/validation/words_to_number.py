"""Parsing Indian amount-in-words back into a number.

Invoices print the total twice - in digits and in words - which makes the words
a free, independent check on the digits. If OCR turns 3,304 into 8,304 the
digits change but "Three Thousand Three Hundred Four" does not, and the
mismatch is caught.

The Indian system groups in lakh (10^5) and crore (10^7) rather than in
thousands, so "One Crore Twenty Three Lakh" is 1,23,00,000. Paise are written
either as "and Fifty Paise" or "50/100".
"""

from __future__ import annotations

import re
from decimal import Decimal

UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fourty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
#: Multipliers, largest first. Crore and lakh close a group; hundred and
#: thousand accumulate within one.
SCALES: dict[str, int] = {
    "crore": 10_000_000,
    "crores": 10_000_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "thousand": 1_000,
    "thousands": 1_000,
    "hundred": 100,
    "hundreds": 100,
}
NOISE = {
    "rupees",
    "rupee",
    "rs",
    "inr",
    "only",
    "and",
    "paise",
    "paisa",
    "paise.",
    "of",
    "the",
    "indian",
    "nett",
    "net",
    "total",
    "amount",
    "words",
    "in",
}
FRACTION_RE = re.compile(r"(\d{1,2})\s*/\s*100")


def _clean_tokens(text: str) -> list[str]:
    text = text.lower().replace("-", " ").replace(",", " ")
    text = re.sub(r"[^a-z0-9/\s]", " ", text)
    return [t for t in text.split() if t]


def _tokens_to_int(tokens: list[str]) -> int | None:
    """Sum a sequence of number words using the Indian scale system."""
    total = 0
    group = 0
    seen_any = False

    for token in tokens:
        if token in UNITS:
            group += UNITS[token]
            seen_any = True
        elif token in TENS:
            group += TENS[token]
            seen_any = True
        elif token in SCALES:
            scale = SCALES[token]
            if group == 0:
                group = 1  # "Lakh" with nothing before it means one lakh
            if scale >= 1000:
                # crore / lakh / thousand close the current group
                total += group * scale
                group = 0
            else:
                group *= scale  # "three hundred" stays open for "four"
            seen_any = True
        elif token.isdigit():
            group += int(token)
            seen_any = True
        elif token in NOISE:
            continue
        else:
            continue  # unknown word: skip rather than fail the whole parse

    return total + group if seen_any else None


def words_to_number(text: str | None) -> Decimal | None:
    """Parse "Rupees Three Thousand Three Hundred Four Only" -> ``Decimal("3304")``.

    Returns ``None`` when nothing number-like is found, which the caller treats
    as "cannot check" rather than "mismatch".
    """
    if not text:
        return None

    lowered = text.lower()
    rupee_part, paise_part = lowered, ""

    # "... and Fifty Paise Only" / "... Rupees and 50/100"
    fraction = FRACTION_RE.search(lowered)
    if fraction:
        rupee_part = lowered[: fraction.start()]
        paise_part = fraction.group(1)
    elif (paise_word := re.search(r"\bpais[ae]\b", lowered)) is not None:
        index = paise_word.start()
        # Split at the last standalone "and" before "paise". Matching "and" as a
        # whole word matters: "thousand" contains it, and a substring split
        # there silently truncates the rupee part.
        separators = list(re.finditer(r"\band\b", lowered[:index]))
        if separators:
            rupee_part = lowered[: separators[-1].start()]
            paise_part = lowered[separators[-1].end() : index]
        else:
            rupee_part = lowered[:index]

    rupees = _tokens_to_int(_clean_tokens(rupee_part))
    if rupees is None:
        return None

    paise = 0
    if paise_part:
        if paise_part.strip().isdigit():
            paise = int(paise_part.strip())
        else:
            parsed = _tokens_to_int(_clean_tokens(paise_part))
            paise = parsed or 0
    paise = min(max(paise, 0), 99)

    return (Decimal(rupees) + Decimal(paise) / 100).quantize(Decimal("0.01"))


def number_to_words(amount: Decimal | int | float) -> str:
    """Render an amount the way an Indian invoice prints it.

    The inverse direction, used by the synthetic generator so its
    amount-in-words line is consistent with its total.
    """
    amount = Decimal(str(amount)).quantize(Decimal("0.01"))
    negative = amount < 0
    amount = abs(amount)
    rupees = int(amount)
    paise = int((amount - rupees) * 100)

    words = _int_to_words(rupees) or "Zero"
    parts = ["Rupees", words]
    if paise:
        parts += ["and", _int_to_words(paise), "Paise"]
    parts.append("Only")
    text = " ".join(parts)
    return f"Minus {text}" if negative else text


_ONES = [
    "",
    "One",
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine",
    "Ten",
    "Eleven",
    "Twelve",
    "Thirteen",
    "Fourteen",
    "Fifteen",
    "Sixteen",
    "Seventeen",
    "Eighteen",
    "Nineteen",
]
_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def _two_digits(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return f"{_TENS[tens]} {_ONES[ones]}".strip()


def _int_to_words(n: int) -> str:
    if n == 0:
        return ""
    chunks: list[str] = []
    # Indian grouping: crore, lakh, thousand, then the last three digits.
    for scale, name in ((10_000_000, "Crore"), (100_000, "Lakh"), (1_000, "Thousand")):
        if n >= scale:
            count, n = divmod(n, scale)
            chunks.append(f"{_int_to_words(count) if count > 99 else _two_digits(count)} {name}")
    if n >= 100:
        hundreds, n = divmod(n, 100)
        chunks.append(f"{_ONES[hundreds]} Hundred")
    if n:
        chunks.append(_two_digits(n))
    return " ".join(chunks)
