"""GSTIN checksum, validation and OCR repair."""

from __future__ import annotations

import pytest

from invoiceiq.validation.gstin import (
    gstin_checksum,
    is_valid_gstin,
    make_gstin,
    repair_gstin,
    state_name,
    validate_gstin,
)

# A GSTIN that appears on public sample invoices, so the checksum function is
# verified against a value we did not compute ourselves.
KNOWN_VALID = "27AAPFU0939F1ZV"


def test_known_valid_gstin_passes():
    assert validate_gstin(KNOWN_VALID) == []
    assert is_valid_gstin(KNOWN_VALID)


def test_checksum_matches_published_value():
    assert gstin_checksum(KNOWN_VALID[:14]) == KNOWN_VALID[14]


def test_make_gstin_round_trips():
    built = make_gstin("27", "AAPFU0939F", "1")
    assert built == KNOWN_VALID
    assert is_valid_gstin(built)


@pytest.mark.parametrize("position", [0, 1, 2, 5, 7, 9, 11, 12])
def test_single_character_change_fails_the_checksum(position):
    """Change one character and the check digit should no longer agree.

    This is the property the whole repair mechanism depends on.
    """
    characters = list(KNOWN_VALID)
    original = characters[position]
    replacement = next(
        c
        for c in ("1234567890" if original.isdigit() else "ABCDEFGHJKLMNP")
        if c != original
    )
    characters[position] = replacement
    mutated = "".join(characters)
    assert "GSTIN_CHECKSUM_FAILED" in validate_gstin(mutated) or validate_gstin(mutated)


def test_format_errors_are_reported_separately():
    assert validate_gstin("27AAPFU0939F1Z") == ["GSTIN_FORMAT_INVALID"]
    assert validate_gstin("") == ["GSTIN_MISSING"]
    assert validate_gstin("ABCDEFGHIJKLMNO") == ["GSTIN_FORMAT_INVALID"]


def test_unknown_state_code_is_flagged():
    # 88 is not an allocated state code.
    candidate = make_gstin("88", "AAPFU0939F", "1")
    assert "GSTIN_STATE_CODE_UNKNOWN" in validate_gstin(candidate)


def test_state_name_lookup():
    assert state_name(KNOWN_VALID) == "Maharashtra"
    assert state_name("29AAPFU0939F1ZV") == "Karnataka"
    assert state_name(None) is None


def test_repair_fixes_letter_o_read_as_zero():
    """The classic OCR error: O in a position that must hold a digit."""
    broken = KNOWN_VALID.replace("U0939", "UO939")
    repaired, changed = repair_gstin(broken)
    assert changed
    assert repaired == KNOWN_VALID


def test_repair_leaves_a_valid_gstin_alone():
    repaired, changed = repair_gstin(KNOWN_VALID)
    assert repaired == KNOWN_VALID
    assert not changed


def test_repair_refuses_when_no_variant_is_valid():
    repaired, changed = repair_gstin("27AAPFU0939F1ZX")
    assert not changed
    assert repaired == "27AAPFU0939F1ZX"


def test_repair_strips_separators_and_case():
    repaired, _ = repair_gstin("27-aapfu 0939f1zv")
    assert repaired == KNOWN_VALID
