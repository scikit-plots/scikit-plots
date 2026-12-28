# scikitplot/corpus/_readers/_symbol_fonts.py
#
# Flake8: noqa: D213
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Characters that a document writes with the fonts Symbol and Wingdings.

In these fonts the code of the letter ``m`` draws a Greek mu. A reader that
takes the letter turns a dose of 10 μg into 10 mg, and a ticked box into
``þ``. The two tables here give the character that a person sees.

Notes
-----
**User note:** A character that is not in a table keeps its private code,
U+F020 to U+F0FF, as word processors write it. So text never shows a letter
that is not on the page.

**Developer note:** The first table follows the glyph names of Adobe's Symbol
encoding; the Greek letters are used where that encoding names a sign with the
same shape (micro, ohm, increment). Of Wingdings it holds the bullets, boxes,
ticks, numbers in circles, arrows and faces: those that carry a meaning in a
text, and those that word processors put in for ``-->`` or ``:)``. Some have no
character of the same drawing in most fonts, so the common one is used.
"""

from __future__ import annotations

# ruff: noqa: RUF001

__all__: list[str] = []

#: Private characters of symbol fonts: this number and the code in the font.
PRIVATE = 0xF000

_SYMBOL = {
    **dict(
        enumerate(
            " !∀#∃%&∋()∗+,−./0123456789:;<=>?"
            "≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_"
            "‾αβχδεφγηιϕκλμνοπθρστυϖωξψζ{|}∼",
            0x20,
        )
    ),
    **dict(
        enumerate(
            "€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…⏐⎯↵"
            "ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓"
            "◊⟨®©™∑⎛⎜⎝⎡⎢⎣⎧⎨⎩⎪",
            0xA0,
        )
    ),
    **dict(enumerate("⟩∫⌠⎮⌡⎞⎟⎠⎤⎥⎦⎫⎬⎭", 0xF1)),
}

_WINGDINGS = {
    0x20: " ",
    0x28: "☎",
    0x2A: "✉",
    0x4A: "☺",
    0x4B: "😐",
    0x4C: "☹",
    0x6C: "●",
    0x6E: "■",
    0x6F: "□",
    0x71: "❑",
    0x72: "❒",
    0x73: "⬧",
    0x74: "⧫",
    0x75: "◆",
    0x76: "❖",
    0x77: "⬥",
    0x78: "⌧",
    **dict(enumerate("⓪①②③④⑤⑥⑦⑧⑨⑩⓿❶❷❸❹❺❻❼❽❾❿", 0x80)),
    0x9E: "·",
    0x9F: "•",
    0xA7: "▪",
    0xA8: "◻",
    0xD8: "➢",
    0xDF: "←",
    0xE0: "→",
    0xE1: "↑",
    0xE2: "↓",
    0xE7: "⬅",
    0xE8: "➔",
    0xF3: "⬄",
    0xFB: "✗",
    0xFC: "✓",
    0xFD: "☒",
    0xFE: "☑",
}

_TABLES: dict[str, dict[int, str]] = {
    "symbol": _SYMBOL,
    "wingdings": _WINGDINGS,
    # Fonts of signs without a table here: their characters stay private.
    "marlett": {},
    "monotype sorts": {},
    "mt extra": {},
    "webdings": {},
    "wingdings 2": {},
    "wingdings 3": {},
    "zapf dingbats": {},
    "zapfdingbats": {},
}


def symbol_table(font: str) -> dict[int, str] | None:
    """
    Return the characters of a symbol font.

    Parameters
    ----------
    font : str
        The name of the font; upper and lower case are the same.

    Returns
    -------
    dict of int to str or None
        The character for each code of the font, from 0x20 to 0xFE; empty for a
        font of signs without a table here, and ``None`` for all other fonts.

    Examples
    --------
    >>> from scikitplot.corpus._readers._symbol_fonts import symbol_table
    >>> symbol_table("Symbol")[ord("m")]
    'μ'
    >>> symbol_table("Arial") is None
    True
    """
    return _TABLES.get(font.strip().lower())


def as_drawn(text: str, font: str | None, private: str | None = None) -> str:
    """
    Return *text* with the signs that a person sees in that font.

    Parameters
    ----------
    text : str
        The characters that a document holds.
    font : str or None
        The name of their font; ``None`` if it is not known.
    private : str or None, optional
        The font of the private characters U+F020 to U+F0FF, where a document
        gives them another one. Default: ``None``, the same font.

    Returns
    -------
    str
        A text of the same length. In a font of letters nothing changes. In a
        font of signs a character without an entry in its table becomes, or
        stays, private. Spaces stay, and so do characters from U+0100, which a
        word processor draws in another font.

    Examples
    --------
    >>> from scikitplot.corpus._readers._symbol_fonts import as_drawn
    >>> as_drawn("10 m", "Symbol")
    '10 μ'
    >>> as_drawn("10 m", "Arial")
    '10 m'
    """
    letters = symbol_table(font or "")
    signs = letters if private is None else symbol_table(private)
    if letters is None and signs is None:
        return text
    out = []
    for char in text:
        code = ord(char)
        table = letters
        if PRIVATE < code <= PRIVATE + 0xFF:
            code -= PRIVATE
            table = signs
        if table is None or code > 0xFF or char.isspace():  # noqa: PLR2004
            out.append(char)
        else:
            out.append(table.get(code) or chr(PRIVATE + code))
    return "".join(out)
