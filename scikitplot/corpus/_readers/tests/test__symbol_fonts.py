# corpus/_readers/tests/test__symbol_fonts.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The characters of the fonts Symbol and Wingdings."""

from __future__ import annotations

import unicodedata

import pytest

from .._symbol_fonts import as_drawn, symbol_table


@pytest.mark.parametrize(
    ("font", "code", "text"),
    [
        ("Symbol", ord("m"), "GREEK SMALL LETTER MU"),
        ("Symbol", ord("W"), "GREEK CAPITAL LETTER OMEGA"),
        ("Symbol", ord("5"), "DIGIT FIVE"),
        ("Symbol", 0xA3, "LESS-THAN OR EQUAL TO"),
        ("Symbol", 0xB1, "PLUS-MINUS SIGN"),
        ("Symbol", 0xB7, "BULLET"),
        ("Symbol", 0xC5, "CIRCLED PLUS"),
        ("Symbol", 0xE5, "N-ARY SUMMATION"),
        ("Symbol", 0xF2, "INTEGRAL"),
        ("Symbol", 0xFE, "RIGHT CURLY BRACKET LOWER HOOK"),
        ("Wingdings", 0x4A, "WHITE SMILING FACE"),
        ("Wingdings", 0x8A, "CIRCLED DIGIT TEN".replace("DIGIT", "NUMBER")),
        ("Wingdings", 0xE0, "RIGHTWARDS ARROW"),
        ("Wingdings", 0xFC, "CHECK MARK"),
        ("Wingdings", 0xFE, "BALLOT BOX WITH CHECK"),
    ],
)
def test_the_code_of_a_letter_draws_a_sign(font, code, text):
    assert unicodedata.name(symbol_table(font)[code]) == text


def test_the_alphabet_of_symbol_is_greek():
    table = symbol_table("Symbol")
    names = [unicodedata.name(table[ord(letter)]) for letter in "ABDGLSabdgls"]
    assert all(name.startswith("GREEK ") for name in names), names


@pytest.mark.parametrize("font", ["Symbol", "Wingdings"])
def test_a_table_holds_one_character_for_each_code(font):
    table = symbol_table(font)
    assert all(0x20 <= code <= 0xFE and len(text) == 1 for code, text in table.items())
    assert not any(unicodedata.category(text) in ("Co", "Cn") for text in table.values())
    assert table[0x20] == " "


def test_which_fonts_are_known():
    assert symbol_table(" SYMBOL ") is symbol_table("symbol")
    assert symbol_table("Webdings") == {}  # signs, but no table
    assert symbol_table("Times New Roman") is None
    assert symbol_table("") is None


@pytest.mark.parametrize(
    ("text", "font", "private", "drawn"),
    [
        ("10 mg", "Symbol", None, "10 μγ"),
        ("10 mg", "Arial", None, "10 mg"),
        ("10 mg", None, None, "10 mg"),
        ("\uf06d", "Symbol", None, "μ"),
        ("\uf06d", "Arial", None, "\uf06d"),
        ("m\uf06d", "Arial", "Symbol", "mμ"),
        ("m\uf0fc", "Symbol", "Wingdings", "μ✓"),
        ("m\uf06d", "Symbol", "Arial", "μ\uf06d"),
        ("a b", "Webdings", None, "\uf061 \uf062"),
        ("\uf061", "Webdings", None, "\uf061"),
        ("ü b", "Wingdings", None, "✓ \uf062"),
        ("m\t\n\u00a0", "Symbol", None, "μ\t\n\u00a0"),
        ("✓€я", "Symbol", None, "✓€я"),  # not in the font: another draws them
        ("\uf000\uf100", "Symbol", None, "\uf000\uf100"),
        ("", "Symbol", None, ""),
    ],
)
def test_what_a_person_sees(text, font, private, drawn):
    assert as_drawn(text, font, private) == drawn
