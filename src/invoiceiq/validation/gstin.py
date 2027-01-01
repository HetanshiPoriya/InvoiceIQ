"""GSTIN structure, checksum and OCR repair.

A GSTIN is 15 characters and every position means something:

    27  AAPFU0939F  1   Z   V
    |   |           |   |   '- check character
    |   |           |   '----- literal 'Z'
    |   |           '--------- entity number for this PAN (1-9, A-Z)
    |   '--------------------- PAN: 5 letters, 4 digits, 1 letter
    '------------------------- state code (27 = Maharashtra)

That rigidity is a gift. The check character is computed from the other
fourteen, so a single misread digit is *detectable*, and because each position
has a known character class, it is often *correctable*: try the usual OCR
confusions (0/O, 1/I, 5/S, 8/B, 2/Z) at the positions where they are possible
and see whether exactly one variant passes the checksum. One valid candidate
means the fix is safe; several means the field must go to a human.
"""

from __future__ import annotations

import re
from itertools import product

from invoiceiq.config import get_gst_config

GSTIN_PATTERN = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

#: Character classes by position, used to bound the repair search.
DIGIT_POSITIONS = frozenset({0, 1, 7, 8, 9, 10})
ALPHA_POSITIONS = frozenset({2, 3, 4, 5, 6, 11})

#: Symmetric OCR confusion pairs, split by the class each side belongs to.
CONFUSIONS: dict[str, tuple[str, ...]] = {
    "0": ("O", "D", "Q"),
    "O": ("0",),
    "1": ("I", "L"),
    "I": ("1",),
    "L": ("1",),
    "5": ("S",),
    "S": ("5",),
    "8": ("B",),
    "B": ("8",),
    "2": ("Z",),
    "Z": ("2",),
    "6": ("G",),
    "G": ("6",),
    "D": ("0",),
    "Q": ("0",),
}


def gstin_checksum(first14: str) -> str:
    """Compute the 15th character from the first fourteen.

    Base-36 weighted sum: each character's value is multiplied by an alternating
    factor of 1 and 2, and for each product the quotient and remainder of
    division by 36 are *both* added - that digit-sum step is what makes the
    scheme catch transpositions, not just single substitutions.
    """
    if len(first14) != 14:
        raise ValueError("GSTIN checksum needs exactly 14 characters")
    total = 0
    for index, char in enumerate(first14.upper()):
        try:
            value = CHARS.index(char)
        except ValueError as exc:
            raise ValueError(f"invalid GSTIN character {char!r}") from exc
        product_ = value * (1 if index % 2 == 0 else 2)
        total += product_ // 36 + product_ % 36
    return CHARS[(36 - total % 36) % 36]


def checksum_ok(gstin: str) -> bool:
    if not gstin or len(gstin) != 15:
        return False
    try:
        return gstin_checksum(gstin[:14]) == gstin[14].upper()
    except ValueError:
        return False


def is_valid_gstin(gstin: str | None) -> bool:
    """Format, state code and checksum all pass."""
    return bool(gstin) and not validate_gstin(gstin)  # type: ignore[arg-type]


def validate_gstin(gstin: str) -> list[str]:
    """Return a list of rule codes that failed. Empty means valid."""
    gstin = (gstin or "").strip().upper()
    if not gstin:
        return ["GSTIN_MISSING"]
    if not GSTIN_PATTERN.match(gstin):
        return ["GSTIN_FORMAT_INVALID"]

    errors: list[str] = []
    if gstin[:2] not in get_gst_config().state_codes:
        errors.append("GSTIN_STATE_CODE_UNKNOWN")
    if not checksum_ok(gstin):
        errors.append("GSTIN_CHECKSUM_FAILED")
    return errors


def state_code(gstin: str | None) -> str | None:
    return gstin[:2] if gstin and len(gstin) >= 2 and gstin[:2].isdigit() else None


def state_name(gstin: str | None) -> str | None:
    return get_gst_config().state_name(state_code(gstin))


def _allowed_variants(char: str, position: int) -> tuple[str, ...]:
    """Confusions for ``char`` that are legal at ``position``."""
    options = [char, *CONFUSIONS.get(char.upper(), ())]
    if position in DIGIT_POSITIONS:
        allowed = tuple(c for c in options if c.isdigit())
    elif position in ALPHA_POSITIONS:
        allowed = tuple(c for c in options if c.isalpha())
    elif position == 12:  # entity number: 1-9 or A-Z, 0 is not allowed
        allowed = tuple(c for c in options if c != "0")
    elif position == 13:
        allowed = ("Z",)
    else:
        allowed = tuple(options)
    return allowed or (char,)


def repair_gstin(raw: str | None, max_edits: int = 2) -> tuple[str | None, bool]:
    """Try to repair a GSTIN whose checksum fails.

    Returns ``(gstin, was_corrected)``. The repair is accepted only when
    **exactly one** variant within ``max_edits`` substitutions is fully valid -
    with two or more candidates there is no principled way to choose, and
    guessing a tax identifier is worse than asking a human.
    """
    if not raw:
        return None, False
    candidate = re.sub(r"[^A-Za-z0-9]", "", raw).upper()
    if len(candidate) != 15:
        return candidate or None, False
    if is_valid_gstin(candidate):
        return candidate, False

    # Candidate positions are those where *some other* character is legal -
    # including the case where the character actually present is illegal for
    # that position (an 'O' where a digit belongs), which has exactly one
    # replacement and so would be missed by a "more than one option" test.
    positions = [
        i
        for i, ch in enumerate(candidate[:15])
        if _allowed_variants(ch, i) != (ch,)
    ]
    valid: set[str] = set()

    for edits in range(1, max_edits + 1):
        for combo in _combinations(positions, edits):
            option_sets = [
                tuple(c for c in _allowed_variants(candidate[i], i) if c != candidate[i])
                for i in combo
            ]
            for replacement in product(*option_sets):
                chars = list(candidate)
                for i, char in zip(combo, replacement, strict=True):
                    chars[i] = char
                variant = "".join(chars)
                if variant != candidate and is_valid_gstin(variant):
                    valid.add(variant)
        if valid:
            break  # prefer the smallest number of edits

    if len(valid) == 1:
        return valid.pop(), True
    return candidate, False


def _combinations(items: list[int], size: int):
    from itertools import combinations

    return combinations(items, size)


def make_gstin(state: str, pan: str, entity: str = "1") -> str:
    """Build a syntactically valid GSTIN. Used by the synthetic generator."""
    if len(pan) != 10:
        raise ValueError("PAN must be 10 characters")
    body = f"{state}{pan}{entity}Z"
    return body + gstin_checksum(body)
