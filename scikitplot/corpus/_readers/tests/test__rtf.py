# corpus/_readers/tests/test__rtf.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
Rich Text Format files, as :class:`OfficeReader` reads them.

Every file is written here, a backslash for a backslash. Each one is read in
large blocks and in small ones, so a word stands at the end of a block somewhere.
"""

from __future__ import annotations

import logging
import tracemalloc

import pytest

from ..._base import DocumentReader
from .. import _rtf
from .._office import OfficeReader
from .._zip import ZipReader

FONTS = r"""{\fonttbl{\f0\fswiss\fcharset0 Arial;}{\f1\fnil\fcharset2{\*\panose 05050102}Symbol;}
{\f2\fnil\fcharset2 Wingdings;}{\f3\fnil\fcharset2 Webdings;}{\f4\fnil\fcharset128 MS Mincho;}
{\f5\fnil\fcharset204 Times{\*\falt Other;};}{\f6\fnil\fcharset162 Times Tur;}
{\f7\fnil\fcharset2 My signs;}}"""
STYLES = r"""{\stylesheet{\ql \snext0 Normal;}{\s1\keepn\outlinelevel0 \sbasedon0 Title one;}
{\s2 heading 2,Second,h2;}{\s3\sbasedon1 Mine;}{\s4\outlinelevel9\sbasedon1 Contents;}{\*\cs5 Letters;}
{\s6\sbasedon7 A;}{\s7\sbasedon6 B;}{\cs8\outlinelevel0 Letters too;}{\s9 heading 10;}}"""


@pytest.fixture
def read(tmp_path, monkeypatch):
    """Return a function that writes a document and gives its raw chunks."""

    def run(body, name="a.rtf", head=r"\ansi\ansicpg1252\deff0" + FONTS + STYLES, **options):
        path = tmp_path / name
        body = body if isinstance(body, bytes) else body.encode("latin-1")
        space = "" if head.endswith("}") else " "  # it ends the last word of the head
        path.write_bytes(b"{\\rtf1" + (head + space).encode("latin-1") + body + b"}")
        return _both(path, monkeypatch, **options)

    return run


def _both(path, monkeypatch, **options):
    """Read *path* in large and in small blocks; both must give the same."""
    chunks = list(OfficeReader(input_path=path, **options).get_raw_chunks())
    with monkeypatch.context() as patch:
        patch.setattr(_rtf, "_BLOCK", _rtf._AHEAD)
        assert list(OfficeReader(input_path=path, **options).get_raw_chunks()) == chunks
    return chunks


@pytest.fixture
def text(read):
    """Return a function that gives the text of a document."""
    return lambda body, **options: "\n".join(c["text"] for c in read(body, **options))


def _kinds(chunks):
    return [(chunk["section_type"], chunk["text"]) for chunk in chunks]


class TestText:
    def test_paragraphs(self, read):
        assert read(r"One.\par Two {\b bold} words.\par\par Three.") == [
            {
                "text": "One.\nTwo bold words.\n\nThree.",
                "raw_text": "One.\nTwo bold words.\n\nThree.",
                "section_type": "text",
                "part": "rtf",
                "has_macros": False,
            }
        ]

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            (r"a\tab b\line c", "a\tb\nc"),
            ("a\tb", "a\tb"),
            (r"\\ \{ \}", "\\ { }"),
            (r"a\~b\_c\-d", "a\u00a0b-cd"),
            (r"\lquote a\rquote  \ldblquote b\rdblquote  \emdash \endash \bullet", "‘a’ “b” —–•"),
            ("in\r\n one \nword", "in one word"),
            ("line\\\nbreak\\\r\nend", "line\nbreak\nend"),
            (r"\b1 a\b0 b\unknown c\unknown-5d", "a b c d".replace(" b c d", "bcd")),
            (r"x\sect y", "x\ny"),
            (r"a\page b\column c", "a\nb\nc"),
            ("a\x00\x07b", "ab"),
            ("a{\\info\\\n}{\\field\\\n{\\*\\fldinst\\\n}{\\fldrslt b}}", "ab"),
            (r"a\'zzb", "azzb"),
        ],
    )
    def test_words_and_signs(self, text, body, expected):
        assert text(body) == expected

    def test_a_group_keeps_its_settings_to_itself(self, text):
        assert text(r"{\f6 \'fe {\f5 \'fe} \'fe} \'fe") == "ş ю ş þ"

    @pytest.mark.parametrize(
        "group",
        [
            r"{\*\newword gone}",
            r"{\*\newword gone {deep \{ \} \\} gone}",
            r"{\*\datastore 00ff}",
            r"{\header gone\par}",
            r"{\footerf {\field{\*\fldinst PAGE}{\fldrslt gone}}\par}",
            r"{\info{\title gone}{\author gone}}",
            r"{\pict\wmetafile8 0100090000ff}",
            r"{\*\shppict{\pict\pngblip 89504e47}}{\nonshppict{\pict 00}}",
            r"{\object\objemb{\*\objclass Word}{\*\objdata 0105}{\result{\pict 00}}}",
            r"{\*\annotation{\*\atndate 1}\pard gone\par}",
            r"{\annotation gone}",
            r"{\colortbl;\red0\green0\blue0;}",
            r"{\*\bkmkstart gone}{\*\bkmkend gone}",
            r"{\xe gone}{\tc gone}",
            r"{\mmath{\*\moMath{\mr gone}}{\mr gone}}",
            r"{\*\pnseclvl1{\pntxta gone}}",
            r"{\*\listtable{\list{\listname gone;}}}",
        ],
    )
    def test_what_is_no_text_of_the_page(self, text, group):
        assert text("a" + group + "b") == "ab"

    def test_binary_data(self, text):
        assert text(rb"a{\pict\bin5 }}{\\}b") == "ab"
        assert text(rb"a\bin3 }{{b\bin c") == "abc"

    def test_a_group_with_an_unknown_word_is_text(self, text):
        assert text(r"{\newword a}{\*\cs5 b}") == "ab"

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            (r'{\field{\*\fldinst HYPERLINK "http://x"}{\fldrslt here}}', "here"),
            (r"{\field{\*\fldinst IF {\field{\*\fldinst A}{\fldrslt gone}}}{\fldrslt yes}}", "yes"),
            (r"{\object{\*\objdata 00}{\result shown}}", "shown"),
            (r"{\upr{old}{\*\ud{new}}}", "new"),
            (r"{\fldrslt loose}", "loose"),
        ],
    )
    def test_of_two_forms_the_shown_one_is_read(self, text, body, expected):
        assert text("a " + body + " z") == f"a {expected} z"


class TestCharacters:
    @pytest.mark.parametrize(
        ("charset", "codec", "expected"),
        [
            (0, "cp1252", "déjà"),
            (77, "mac_roman", "déjà"),
            (86, "mac_turkish", "ığış"),
            (128, "cp932", "日本語表示"),  # the second byte of one is a backslash
            (129, "cp949", "한국어"),
            (130, "johab", "한국어"),
            (134, "gbk", "简体中文"),
            (136, "cp950", "繁體中文"),
            (161, "cp1253", "Ελληνικά"),
            (162, "cp1254", "İstanbul ığdır"),
            (163, "cp1258", "Đông"),
            (177, "cp1255", "שלום"),
            (178, "cp1256", "سلام"),
            (186, "cp1257", "ąčęėįšųū"),
            (204, "cp1251", "Привет"),
            (222, "cp874", "ไทย"),
            (238, "cp1250", "žluťoučký"),
            (254, "cp437", "½ç"),
            (255, "cp850", "½ç"),
        ],
    )
    def test_the_character_set_of_a_font(self, text, charset, codec, expected):
        fonts = r"{\fonttbl{\f9\fcharset%d Any;}}" % charset
        coded = "".join(f"\\'{byte:02X}" for byte in expected.encode(codec))
        assert text(rf"\f9 {coded}", head=fonts) == expected
        raw = expected.encode(codec)
        for sign in (b"\\", b"{", b"}"):
            raw = raw.replace(sign, b"\\" + sign)
        assert text(rb"\f9 " + raw, head=fonts) == expected

    def test_a_character_of_two_bytes_can_be_a_word_and_a_letter(self, text):
        assert text(r"{\f4 \'83A{\b \'82}\'a0}") == "アあ"

    @pytest.mark.parametrize(
        ("head", "code", "expected"),
        [
            (r"\ansi\ansicpg1254", "fe", "ş"),
            (r"\ansi\ansicpg1251", "fe", "ю"),
            (r"\ansi", "fe", "þ"),
            (r"\mac", "8e", "é"),
            (r"\pc", "82", "é"),
            (r"\pca", "d5", "ı"),
            (r"\ansi\ansicpg0", "fe", "þ"),
            (r"\ansi\ansicpg99999", "fe", "þ"),
            (r"\ansi\ansicpg819", "e9", "é"),
            (r"\ansi\ansicpg1254{\fonttbl{\f0 No;}{\f1\fcharset1 No;}}\f1", "fe", "ş"),
            (r"\ansi{\fonttbl{\f0\fcharset1\cpg1251 A;}}\f0", "fe", "ю"),
            (r"\ansi\deff3{\fonttbl{\f3\fcharset162 A;}}", "fe", "ş"),
            (r"\ansi{\fonttbl\f0\fcharset162 A;\f1\fcharset204 B;}\f0", "fe", "ş"),
            (r"\ansi{\fonttbl\f0\fcharset162 A\f1\fcharset204 B}\f0", "fe", "ş"),
            (r"\ansi{\fonttbl\f0\fcharset162 A\f1\fcharset204 B}\f1", "fe", "ю"),
            (r"\ansi{\fonttbl{\f0\fcharset162 A;}}\f0\plain", "fe", "þ"),
            (r"\ansi{\fonttbl{\f0\fcharset162 A;}}\f7", "fe", "þ"),
        ],
    )
    def test_which_code_page_counts(self, text, head, code, expected):
        assert text(rf"\'{code}", head=head) == expected

    def test_utf_8(self, text):
        assert text("ığ".encode(), head=r"\ansi\ansicpg65001") == "ığ"

    def test_bytes_without_a_character_are_told(self, text, caplog):
        with caplog.at_level(logging.WARNING):
            assert text(r"a\'81b\'81") == "a\ufffdb\ufffd"
        assert "2 character(s) of a.rtf do not exist" in caplog.text

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            (r"\u305 ?\u351 ?", "ış"),
            (r"\u8364\'80", "€"),
            (r"\u-3?", "\ufffd"),
            (r"\u-10179?\u-8704?", "😀"),
            (r"\u55357\'3f\u56832\'3f", "😀"),
            (r"\u128512?", "😀"),
            (r"a\u55357?b", "a\ufffdb"),
            (r"a\u99999999?b", "a\ufffdb"),
            (r"a\u0?b", "ab"),
            (r"\uc0\u305\u351 x", "ışx"),
            (r"\uc2\u12354\'82\'a0x", "あx"),
            (r"\uc2\u12354 abc", "あc"),
            (r"\uc2\u12354 a{\'a0}x", "あ\u00a0x"),
            (r"\uc2\u12354 ?\'a0x", "あx"),
            (r"{\uc0\u305 a}\u305 ab", "ıaıb"),
            (r"\u8220\ldblquote a", "“a"),
            (r"b\u160\~a", "b\u00a0a"),
            (r"\u8217\par b", "’\nb"),  # the writer has left out the stand-in
            (r"\u8217\b b", "’b"),
            (r"{\u8217}b", "’b"),
            (r"\uc3\u8217 ab", "’"),
        ],
    )
    def test_unicode_and_its_stand_in(self, text, body, expected):
        assert text(body) == expected


class TestSymbolFonts:
    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            (r"10 {\f1 m}g", "10 μg"),
            (r"{\f1 a \'a3 b}", "α ≤ β"),
            (r"{\f1\u-3987?}g", "μg"),
            (r"{\f2\u252\'fc\u98 b}", "✓\uf062"),
            (r"{\f1 a\u160 ?\u8364 ?}", "α\u00a0€"),
            (r"{\f3\u97 a\u-3999?}", "\uf061\uf061"),
            (r"{\f2 J\'fe\'fc}", "☺☑✓"),
            (r"{\f3 a b}", "\uf061 \uf062"),
            (r"{\f7 a}", "\uf061"),  # only its character set says that it holds signs
            (r"\u-3987?", "\uf06d"),
            (r"{\f0 m}", "m"),
        ],
    )
    def test_a_letter_that_draws_a_sign(self, text, body, expected):
        assert text(body) == expected

    @pytest.mark.parametrize(
        ("words", "expected"),
        [
            (r'SYMBOL 109 \\f "Symbol" \\s 10', "μ"),
            (r"{\f0 SYMBOL} 0xFE \\f Wingdings", "☑"),
            (r'symbol 61549 \\f "Symbol"', "μ"),
            (r'SYMBOL 97 \\f "Webdings"', "\uf061"),
            (r'SYMBOL 169 \\f "Arial"', "©"),
            ("SYMBOL 8364", "€"),
            ("SYMBOL 99999999", "\ufffd"),
        ],
    )
    def test_a_field_with_a_character(self, text, words, expected):
        field = rf"{{\field{{\*\fldinst {words}}}{{\fldrslt\f1 m}}}}"
        assert text(rf"5 {field}g {{\field{{\*\fldinst PAGE}}{{\fldrslt 7}}}}") == f"5 {expected}g 7"

    def test_a_private_character_in_the_number_of_a_list_is_a_bullet(self, text):
        assert text(r"{\listtext\pard\plain  \u61623\'3f\tab}Item") == "• Item"


class TestHeadings:
    @pytest.mark.parametrize(
        ("words", "level"),
        [
            (r"\outlinelevel0", 1),
            (r"\outlinelevel8", 9),
            (r"\s1", 1),
            (r"\s2", 2),
            (r"\s3", 1),  # based on another
            (r"\s2\outlinelevel4", 5),
            (r"\s2\outlinelevel9", None),
            (r"\s4", None),
            (r"\s6", None),  # two styles that are based on each other
            (r"\s8", None),
            (r"\s9", None),  # "heading 10"
            (r"\s99", None),
            (r"\s1\pard", None),
            ("", None),
        ],
    )
    def test_what_makes_a_heading(self, read, words, level):
        (chunk,) = read(rf"\pard{words} Name\par\pard Text")
        assert chunk["text"] == "Name\nText"
        assert chunk.get("heading_level") == level
        assert chunk.get("heading") == (None if level is None else "Name")

    def test_sections(self, read):
        body = (
            r"Before\par{\pard\s1 One\par}{\pard Text\par}{\pard\s2 Two\par}"
            r"\pard\intbl a\cell b\cell\row\pard End\par{\pard\s1 Three\par}"
        )
        chunks = read(body)
        assert [(c["text"], c.get("heading_path")) for c in chunks] == [
            ("Before", None),
            ("One\nText", ["One"]),
            ("Two", ["One", "Two"]),
            ("a\tb", ["One", "Two"]),
            ("End", ["One", "Two"]),
            ("Three", ["Three"]),
        ]
        assert _kinds(read(body, headings=False)) == [
            ("text", "Before\nOne\nText\nTwo"),
            ("table", "a\tb"),
            ("text", "End\nThree"),
        ]

    def test_the_number_of_a_heading_or_an_item_is_read(self, read):
        body = (
            r"{\listtext\pard\plain 1.2\tab}\pard\s1 Name\par"
            r"\pard{\pntext\f1\'b7\tab}Item\par{\listtext\tab}None"
        )
        (chunk,) = read(body)
        assert (chunk["heading"], chunk["text"]) == ("1.2 Name", "1.2 Name\n• Item\nNone")
        assert read(r"{\pntext 1{\listtext .}\tab}One")[0]["text"] == "1. One"


class TestTables:
    ROW = r"\trowd\cellx1000\cellx2000\pard\intbl %s\cell %s\cell\row"

    def test_rows_and_cells(self, read):
        body = "Before\\par" + self.ROW % ("A", "B") + self.ROW % ("1", "") + r"\pard After"
        assert _kinds(read(body)) == [("text", "Before"), ("table", "A\tB\n1\t"), ("text", "After")]

    @pytest.mark.parametrize(
        ("body", "table"),
        [
            (r"\pard\intbl a\par b\cell c\cell\row", "a\nb\tc"),
            (r"\pard\intbl a\cell\cell\row\intbl\cell\cell\row b\cell\row", "a\t\nb"),
            (r"\trowd a\cell b1\par b2\cell\row", "a\tb1\nb2"),  # without \intbl
            (r"\pard\intbl a\cell b\row", "a\tb"),
            (r"\pard\intbl a\cell b\cell", "a\tb"),
            (r"\pard\intbl a\cell b\par", "a\tb"),
            (r"\pard\intbl a\cell{\trowd\row}\pard\intbl b\cell\row", "a\nb"),
        ],
    )
    def test_loose_forms(self, read, body, table):
        assert _kinds(read(body)) == [("table", table)]

    def test_a_table_in_a_cell_is_text_of_the_cell(self, read):
        body = (
            r"\pard\intbl\itap1 a\par\pard\intbl\itap2 n1\nestcell n2\nestcell"
            r"{\*\nesttableprops\trowd\cellx500\nestrow}{\nonesttables\par}"
            r"\pard\intbl\itap1 z\cell b\cell\row"
        )
        assert _kinds(read(body)) == [("table", "a\nn1\nn2\nz\tb")]

    def test_a_paragraph_parts_two_tables(self, read):
        row = r"\pard\intbl a\cell\row"
        assert _kinds(read(rf"{row}\pard\par{row}")) == [("table", "a"), ("table", "a")]
        assert _kinds(read(rf"{row}\itap0 x\par")) == [("table", "a"), ("text", "x")]

    def test_a_row_has_a_limit(self, read):
        assert _kinds(read(r"a" + r"\cell" * 16_384 + r"\row"))[0][0] == "table"
        with pytest.raises(ValueError, match=r"a\.rtf: a row of a table has more than 16,384 cells"):
            read(r"a" + r"\cell" * 16_385 + r"\row")


class TestNotesAndBoxes:
    def test_notes_come_after_the_text(self, read):
        body = (
            r"One{\super\chftn}{\footnote\pard\plain{\super\chftn} First.\par Again.} goes on"
            r"{\*\footnote\ftnalt Second\par}.\par\pard\intbl a{\footnote Third}\cell\row"
        )
        assert _kinds(read(body)) == [
            ("text", "One goes on."),
            ("table", "a"),
            ("footnote", "First.\nAgain."),
            ("footnote", "Second"),
            ("footnote", "Third"),
        ]
        assert _kinds(read(body, notes=False)) == [("text", "One goes on."), ("table", "a")]
        assert read(body)[2]["part"] == "rtf"

    def test_an_empty_note_is_none(self, read):
        assert _kinds(read(r"a{\footnote\chftn \par}")) == [("text", "a")]

    BOX = (
        r"{\shp{\*\shpinst{\sp{\sn txt}{\sv gone}}{\shptxt %s}}"
        r"{\shprslt{\*\do{\dptxbx{\dptxbxtext gone\par}}}}}"
    )

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            ("a " + BOX % r"\pard one\par two\par" + r"b\par c", [("text", "a b\none\ntwo\nc")]),
            (r"a{\*\do\dobxpage{\dptxbx{\dptxbxtext one}}}b", [("text", "ab\none")]),
            (r"{\shpgrp{\*\shpinst" + BOX % "one" + BOX % "two" + "}}", [("text", "one\ntwo")]),
            ("a" + BOX % ("b" + BOX % "c"), [("text", "a\nb\nc")]),
            (
                r"\pard\intbl a" + BOX % r"\pard one\par\intbl x\cell y\cell\row" + r"\cell b\cell\row",
                [("table", "a\none\nx\ty\tb")],
            ),
            (
                "a" + BOX % r"\pard\intbl x\cell y\cell\row" + r"\par b",
                [("text", "a"), ("table", "x\ty"), ("text", "b")],
            ),
            (r"a{\footnote n" + BOX % "one" + "}", [("text", "a"), ("footnote", "n\none")]),
        ],
    )
    def test_a_text_box_comes_after_its_paragraph(self, read, body, expected):
        assert _kinds(read(body)) == expected

    def test_a_box_begins_with_the_letters_of_the_text_around_it(self, read):
        box = r"\pard \'fe\u12354\'82\'a0."
        (chunk,) = read(r"{\f6\uc2\v " + self.BOX % box + "}")
        assert (chunk["text"], chunk["has_hidden_text"]) == ("şあ.", True)

    def test_a_box_in_the_words_of_a_field_is_none(self, text):
        assert text(r"a{\field{\*\fldinst" + self.BOX % "gone" + r"}{\fldrslt b}}") == "ab"


class TestHiddenAndRemoved:
    @pytest.mark.parametrize(
        ("body", "all_text", "seen"),
        [
            (r"a{\v b}c", "abc", "ac"),
            (r"a\v b\v0 c", "abc", "ac"),
            (r"a\v b\plain c", "abc", "ac"),
            (r"a{\v\'62\u99?\tab}d", "abc\td", "ad"),
            (r"{\v a}\par b", "a\nb", "b"),
            (r"a{\v{\listtext 1.\tab}}b", "a1. b", "ab"),
        ],
    )
    def test_hidden_text(self, read, body, all_text, seen):
        (chunk,) = read(body)
        assert (chunk["text"], chunk["has_hidden_text"]) == (all_text, True)
        (chunk,) = read(body, hidden=False)
        assert chunk["text"].strip() == seen
        assert "has_hidden_text" not in chunk

    def test_where_the_hidden_text_is_told(self, read):
        body = r"a\par\pard\intbl{\v b}\cell\row\pard c{\footnote{\v d}}\par{\pard\s1 {\v e}\par}"
        chunks = read(body)
        assert [(c["text"], "has_hidden_text" in c) for c in chunks] == [
            ("a", False),
            ("b", True),
            ("c", False),
            ("e", True),
            ("d", True),
        ]
        assert [c["text"] for c in read(body, hidden=False)] == ["a\nc"]

    def test_text_that_a_tracked_change_removed(self, text):
        assert text(r"a{\deleted b}{\revised c}{\mvf d}{\mvt e}\deleted f\deleted0 g") == "aceg"
        assert text(r"a{\deleted{\footnote\pard\plain b}}c") == "ac"
        assert text(r"a{\v{\footnote b}}c", hidden=False) == "ac"


class TestFiles:
    def test_the_reader_of_the_ending(self, tmp_path):
        path = tmp_path / "Letter.RTF"
        path.write_bytes(rb"{\rtf1\ansi Dear reader, this is a letter.\par}")
        (document,) = DocumentReader.create(path).get_documents()
        assert document.text == "Dear reader, this is a letter."
        assert DocumentReader.subclass_by_type()[".rtf"] is OfficeReader

    @pytest.mark.parametrize("before", [b"", b"\xef\xbb\xbf", b"\r\n \t"])
    @pytest.mark.parametrize("name", ["a.rtf", "a.doc", "a.docx"])
    def test_the_content_decides(self, tmp_path, monkeypatch, name, before):
        path = tmp_path / name
        path.write_bytes(before + rb"{\rtf Text}")
        assert _kinds(_both(path, monkeypatch)) == [("text", "Text")]

    def test_a_file_that_is_none(self, tmp_path):
        path = tmp_path / "a.rtf"
        path.write_bytes(b"Only words")
        with pytest.raises(ValueError, match="neither a package .* nor an RTF document"):
            list(OfficeReader(input_path=path).get_raw_chunks())

    @pytest.mark.parametrize("end", ["Two", r"{\b Two.", "\\", r"{\*\none Two", r"\bin900 Two."])
    def test_nothing_is_given_of_a_file_that_is_cut_off(self, tmp_path, end):
        path = tmp_path / "a.rtf"
        path.write_text(r"{\rtf1 A\cell\row\pard One\par " + end, encoding="ascii")
        chunks = OfficeReader(input_path=path).get_raw_chunks()
        with pytest.raises(ValueError, match=r"a\.rtf is cut off or damaged"):
            next(chunks)

    @pytest.mark.parametrize("body", [rb"One.\par {\b Two.}", rb"One.\par {\*\none Two.}"])
    def test_a_brace_that_is_missing_is_told_at_the_end(self, tmp_path, body):
        path = tmp_path / "a.rtf"
        path.write_bytes(rb"{\rtf1 " + body)
        with pytest.raises(ValueError, match="not every group"):
            list(OfficeReader(input_path=path).get_raw_chunks())

    def test_what_follows_the_document_is_told(self, tmp_path, monkeypatch, caplog):
        path = tmp_path / "a.rtf"
        for blank in (b"\r\n", b"\r\n\x00\x1a" * 900):
            path.write_bytes(rb"{\rtf1 Text\par}" + blank)
            assert _kinds(_both(path, monkeypatch)) == [("text", "Text")]
            assert not caplog.records
        for more in (b" and more", rb"{\rtf1 More\par}", b"\n" * 9000 + b"more"):
            caplog.clear()
            path.write_bytes(rb"{\rtf1 Text\par}" + more)
            assert _kinds(_both(path, monkeypatch)) == [("text", "Text")]
            assert caplog.text.count("a.rtf goes on after the end") == 2  # both times

    def test_open_groups_have_a_limit(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_rtf, "_MAX_DEPTH", 50)
        path = tmp_path / "a.rtf"
        path.write_bytes(rb"{\rtf1 " + b"{" * 49 + b"x" + b"}" * 50)
        assert _kinds(OfficeReader(input_path=path).get_raw_chunks()) == [("text", "x")]
        path.write_bytes(rb"{\rtf1 " + b"{" * 50 + b"x" + b"}" * 51)
        with pytest.raises(ValueError, match="more than 50 RTF groups"):
            list(OfficeReader(input_path=path).get_raw_chunks())

    def test_a_block_can_end_anywhere(self, read):
        words = (
            r"\pard\s1 \u8364\'80\'83 {\f4\'83A}{\*\gone {\} }}{\pict\bin4 }}}}}"
            r"{\footnote n}\par\pard\intbl a\cell b\cell\row\pard z{\pict "
            + "00" * 200 + r"\}\bin12 " + "}" * 12 + r"\\\bin700 " + "}" * 700 + "}."
        )
        expected = read(words)
        assert [c["text"] for c in expected] == ["€ƒ ア", "a\tb", "z.", "n"]
        for count in range(_rtf._AHEAD):
            chunks = read(words, head=r"\ansi" + FONTS + STYLES + "\n" * count)
            assert chunks == expected, count

    def test_memory_does_not_grow_with_a_picture(self, tmp_path):
        peaks = []
        for count in (1, 40):
            path = tmp_path / f"{count}.rtf"
            path.write_bytes(rb"{\rtf1 a{\pict " + b"00ff\n" * 100_000 * count + rb"}\par}")
            tracemalloc.start()
            try:
                assert len(list(OfficeReader(input_path=path).get_raw_chunks())) == 1
                peaks.append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
        assert peaks[1] < 2 * peaks[0] + 1_000_000

    def test_a_member_of_an_archive(self, tmp_path):
        import zipfile

        path = tmp_path / "a.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("letter.rtf", r"{\rtf1 Dear reader\par}")
        assert [c["text"] for c in ZipReader(input_path=path).get_raw_chunks()] == ["Dear reader"]
