# corpus/_readers/tests/test__office.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
OfficeReader: Word and PowerPoint in the Office Open XML format.

Every package is built here with ``zipfile``; no binary fixture is stored.

Run with::

    pytest scikitplot/corpus/_readers/tests/test__office.py -v
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

import pytest

from ... import _url_handler
from ..._base import DocumentReader
from ..._schema import SourceType
from .. import _office
from .._office import _CODE_EXTENSIONS, _LEGACY_EXTENSIONS, OfficeReader
from .._zip import ZipReader

PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"


def _rels(*rels: tuple) -> str:
    """Relationships ``(id, type, target)`` or ``(id, type, target, external)``."""
    items = "".join(
        f'<Relationship Id="{rel[0]}" Type="{REL}/{rel[1]}" Target="{rel[2]}"'
        + (' TargetMode="External"' if rel[3:] and rel[3] else "")
        + "/>"
        for rel in rels
    )
    return f'<?xml version="1.0"?><Relationships xmlns="{PKG}">{items}</Relationships>'


def _write(path: Path, parts: dict) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in parts.items():
            zf.writestr(name, data)
    return path


def _p(*runs: str) -> str:
    return "<w:p>" + "".join(f"<w:r><w:t>{r}</w:t></w:r>" for r in runs) + "</w:p>"


def _docx(path: Path, body: str, extra: dict | None = None, doc_rels=()) -> Path:
    parts = {
        "_rels/.rels": _rels(("rId1", "officeDocument", "word/document.xml")),
        "word/document.xml": (
            f'<?xml version="1.0"?><w:document xmlns:w="{W}">'
            f"<w:body>{body}</w:body></w:document>"
        ),
    }
    if doc_rels:
        parts["word/_rels/document.xml.rels"] = _rels(*doc_rels)
    parts.update(extra or {})
    return _write(path, parts)


def _slide(*paragraphs: str, show: str | None = None, table: str = "") -> str:
    attr = f' show="{show}"' if show is not None else ""
    paras = "".join(f"<a:p><a:r><a:t>{t}</a:t></a:r></a:p>" for t in paragraphs)
    return (
        f'<?xml version="1.0"?><p:sld xmlns:p="{P}" xmlns:a="{A}"{attr}>'
        f"<p:cSld><p:spTree><p:sp><p:txBody>{paras}</p:txBody></p:sp>"
        f"{table}</p:spTree></p:cSld></p:sld>"
    )


def _notes(text: str) -> str:
    return (
        f'<?xml version="1.0"?><p:notes xmlns:p="{P}" xmlns:a="{A}"><p:cSld>'
        '<p:spTree><p:sp><p:nvSpPr><p:nvPr><p:ph type="sldNum"/></p:nvPr>'
        "</p:nvSpPr><p:txBody><a:p><a:r><a:t>7</a:t></a:r></a:p></p:txBody></p:sp>"
        '<p:sp><p:nvSpPr><p:nvPr><p:ph type="body"/></p:nvPr></p:nvSpPr>'
        f"<p:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp>"
        "</p:spTree></p:cSld></p:notes>"
    )


def _pptx(path: Path, slides: list, order: list, extra: dict | None = None) -> Path:
    """``slides``: (part file name, xml); ``order``: file names in deck order."""
    ids = "".join(
        f'<p:sldId id="{256 + i}" r:id="rS{name}"/>' for i, name in enumerate(order)
    )
    parts = {
        "_rels/.rels": _rels(("rId1", "officeDocument", "ppt/presentation.xml")),
        "ppt/presentation.xml": (
            f'<?xml version="1.0"?><p:presentation xmlns:p="{P}" xmlns:r="{REL}">'
            f"<p:sldIdLst>{ids}</p:sldIdLst></p:presentation>"
        ),
        "ppt/_rels/presentation.xml.rels": _rels(
            *[(f"rS{name}", "slide", f"slides/{name}") for name, _ in slides]
        ),
    }
    for name, xml in slides:
        parts[f"ppt/slides/{name}"] = xml
    parts.update(extra or {})
    return _write(path, parts)


def _chunks(path: Path, **kwargs) -> list:
    return list(OfficeReader(input_path=path, **kwargs).get_raw_chunks())


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "suffix",
    [".docx", ".docm", ".dotx", ".dotm", ".pptx", ".pptm", ".potx", ".potm", ".ppsx"],
)
def test_every_extension_dispatches_to_the_office_reader(tmp_path, suffix):
    path = _docx(tmp_path / f"a{suffix}", _p("x"))
    assert isinstance(DocumentReader.create(path), OfficeReader)


# ---------------------------------------------------------------------------
# Word
# ---------------------------------------------------------------------------


class TestWord:
    def test_paragraphs_and_tables_in_document_order(self, tmp_path):
        table = (
            "<w:tbl><w:tr><w:tc>" + _p("a") + "</w:tc><w:tc>" + _p("b") + "</w:tc>"
            "</w:tr><w:tr><w:tc>" + _p("") + "</w:tc><w:tc>" + _p("") + "</w:tc>"
            "</w:tr><w:tr><w:tc>" + _p("c") + "</w:tc><w:tc>" + _p("d") + "</w:tc>"
            "</w:tr></w:tbl>"
        )
        path = _docx(tmp_path / "d.docx", _p("one") + _p("two") + table + _p("three"))
        got = [(c["section_type"], c["text"]) for c in _chunks(path)]
        assert got == [
            ("text", "one\ntwo"),
            ("table", "a\tb\nc\td"),
            ("text", "three"),
        ]

    def test_runs_tabs_breaks_and_deletions(self, tmp_path):
        body = (
            "<w:p><w:r><w:t>al</w:t></w:r><w:r><w:t>pha</w:t><w:tab/>"
            "<w:t>b</w:t><w:br/><w:t>c</w:t><w:noBreakHyphen/><w:t>d</w:t></w:r>"
            "<w:del><w:r><w:t>gone</w:t></w:r></w:del>"
            "<w:ins><w:r><w:t>new</w:t></w:r></w:ins></w:p>"
        )
        (chunk,) = _chunks(_docx(tmp_path / "d.docx", body))
        assert chunk["text"] == "alpha\tb\nc-dnew"
        assert chunk["raw_text"] == chunk["text"]

    def test_footnotes_and_endnotes_unless_turned_off(self, tmp_path):
        notes = (
            f'<?xml version="1.0"?><w:footnotes xmlns:w="{W}">'
            '<w:footnote w:type="separator" w:id="-1">' + _p("---") + "</w:footnote>"
            '<w:footnote w:id="1">' + _p("a note") + "</w:footnote></w:footnotes>"
        )
        path = _docx(
            tmp_path / "d.docx",
            _p("body"),
            extra={"word/footnotes.xml": notes},
            doc_rels=[("rF", "footnotes", "footnotes.xml")],
        )
        got = [(c["section_type"], c["text"]) for c in _chunks(path)]
        assert got == [("text", "body"), ("footnote", "a note")]
        assert [c["text"] for c in _chunks(path, notes=False)] == ["body"]

    def test_macros_are_flagged_never_run(self, tmp_path):
        path = _docx(tmp_path / "d.docm", _p("x"), extra={"word/vbaProject.bin": b"\0"})
        assert [c["has_macros"] for c in _chunks(path)] == [True]
        plain = _docx(tmp_path / "e.docx", _p("x"))
        assert [c["has_macros"] for c in _chunks(plain)] == [False]

    def test_an_empty_document_gives_no_chunk(self, tmp_path):
        assert _chunks(_docx(tmp_path / "d.docx", _p("  "))) == []


# ---------------------------------------------------------------------------
# PowerPoint
# ---------------------------------------------------------------------------


class TestPowerPoint:
    def test_slides_follow_the_deck_not_the_part_names(self, tmp_path):
        slides = [(f"slide{i}.xml", _slide(f"s{i}")) for i in (1, 2, 11)]
        path = _pptx(
            tmp_path / "d.pptx", slides, ["slide2.xml", "slide11.xml", "slide1.xml"]
        )
        got = [(c["page_number"], c["text"]) for c in _chunks(path)]
        assert got == [(0, "s2"), (1, "s11"), (2, "s1")]

    def test_notes_body_only_and_switchable(self, tmp_path):
        slides = [("slide1.xml", _slide("title"))]
        extra = {
            "ppt/slides/_rels/slide1.xml.rels": _rels(
                ("rN", "notesSlide", "../notesSlides/notesSlide1.xml")
            ),
            "ppt/notesSlides/notesSlide1.xml": _notes("say this"),
        }
        path = _pptx(tmp_path / "d.pptx", slides, ["slide1.xml"], extra)
        got = [(c["section_type"], c["page_number"], c["text"]) for c in _chunks(path)]
        assert got == [("text", 0, "title"), ("footnote", 0, "say this")]
        assert [c["text"] for c in _chunks(path, notes=False)] == ["title"]

    def test_hidden_slides_are_marked_or_left_out(self, tmp_path):
        slides = [("slide1.xml", _slide("a")), ("slide2.xml", _slide("b", show="0"))]
        path = _pptx(tmp_path / "d.pptx", slides, ["slide1.xml", "slide2.xml"])
        assert [(c["text"], c["hidden"]) for c in _chunks(path)] == [
            ("a", False),
            ("b", True),
        ]
        got = [(c["page_number"], c["text"]) for c in _chunks(path, hidden=False)]
        assert got == [(0, "a")]

    def test_a_table_reads_as_rows_once(self, tmp_path):
        table = (
            "<p:graphicFrame><a:graphic><a:graphicData><a:tbl>"
            "<a:tr><a:tc><a:txBody><a:p><a:r><a:t>h1</a:t></a:r></a:p></a:txBody>"
            "</a:tc><a:tc><a:txBody><a:p><a:r><a:t>h2</a:t></a:r></a:p></a:txBody>"
            "</a:tc></a:tr></a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
        )
        slides = [("slide1.xml", _slide("title", table=table))]
        (chunk,) = _chunks(_pptx(tmp_path / "d.pptx", slides, ["slide1.xml"]))
        assert chunk["text"] == "title\nh1\th2"

    def test_a_slide_without_text_gives_no_chunk_but_keeps_numbering(self, tmp_path):
        slides = [("slide1.xml", _slide()), ("slide2.xml", _slide("b"))]
        path = _pptx(tmp_path / "d.pptx", slides, ["slide1.xml", "slide2.xml"])
        assert [(c["page_number"], c["text"]) for c in _chunks(path)] == [(1, "b")]


# ---------------------------------------------------------------------------
# Hostile and broken input
# ---------------------------------------------------------------------------


class TestUntrustedInput:
    def test_entity_declarations_are_refused(self, tmp_path):
        evil = (
            '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            f'<w:document xmlns:w="{W}"><w:body>{_p("&x;")}</w:body></w:document>'
        )
        path = _write(
            tmp_path / "d.docx",
            {
                "_rels/.rels": _rels(("rId1", "officeDocument", "word/document.xml")),
                "word/document.xml": evil,
            },
        )
        with pytest.raises(ValueError, match="entit"):
            _chunks(path)

    def test_a_relationship_outside_the_package_is_not_followed(self, tmp_path):
        slides = [("slide1.xml", _slide("a"))]
        extra = {
            "ppt/slides/_rels/slide1.xml.rels": _rels(
                ("rN", "notesSlide", "../../../outside.xml")
            ),
            # Present in the ZIP under the name the target resolves to.
            "../outside.xml": _notes("leaked"),
        }
        path = _pptx(tmp_path / "d.pptx", slides, ["slide1.xml"], extra)
        assert [c["text"] for c in _chunks(path)] == ["a"]

    def test_an_external_relationship_is_not_followed(self, tmp_path):
        slides = [("slide1.xml", _slide("a"))]
        extra = {
            "ppt/slides/_rels/slide1.xml.rels": _rels(
                ("rN", "notesSlide", "http://example.com/x.xml", True)
            ),
            # Present under the name the target would resolve to if followed.
            "ppt/slides/http:/example.com/x.xml": _notes("fetched"),
        }
        path = _pptx(tmp_path / "d.pptx", slides, ["slide1.xml"], extra)
        assert [c["text"] for c in _chunks(path)] == ["a"]

    def test_a_part_over_the_limit_is_refused(self, tmp_path):
        path = _docx(tmp_path / "d.docx", _p("x" * 5000))
        with pytest.raises(ValueError, match="max_part_bytes"):
            _chunks(path, max_part_bytes=1000)

    def test_too_many_parts_is_refused(self, tmp_path):
        extra = {f"junk/{i}.xml": "<a/>" for i in range(10)}
        path = _docx(tmp_path / "d.docx", _p("x"), extra=extra)
        with pytest.raises(ValueError, match="max_parts"):
            _chunks(path, max_parts=5)

    def test_a_legacy_or_encrypted_file_is_named(self, tmp_path):
        path = tmp_path / "d.docx"
        path.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 100)
        with pytest.raises(ValueError, match="OLE2"):
            _chunks(path)

    def test_not_a_zip_is_a_value_error(self, tmp_path):
        path = tmp_path / "d.pptx"
        path.write_bytes(b"plain text")
        with pytest.raises(ValueError, match="not a ZIP"):
            _chunks(path)

    def test_a_package_without_a_main_part(self, tmp_path):
        path = _write(tmp_path / "d.docx", {"[Content_Types].xml": "<a/>"})
        with pytest.raises(ValueError, match="no main document part"):
            _chunks(path)

    def test_a_main_part_of_another_kind(self, tmp_path):
        path = _write(
            tmp_path / "d.docx",
            {
                "_rels/.rels": _rels(("rId1", "officeDocument", "x/other.xml")),
                "x/other.xml": '<?xml version="1.0"?><other/>',
            },
        )
        with pytest.raises(
            ValueError, match="not a Word document, a presentation or a workbook"
        ):
            _chunks(path)

    def test_malformed_xml_names_the_part(self, tmp_path):
        path = _write(
            tmp_path / "d.docx",
            {
                "_rels/.rels": _rels(("rId1", "officeDocument", "word/document.xml")),
                "word/document.xml": "<w:document",
            },
        )
        with pytest.raises(ValueError, match=r"word/document\.xml"):
            _chunks(path)

    def test_a_file_over_max_file_bytes(self, tmp_path):
        path = _docx(tmp_path / "d.docx", _p("x"))
        with pytest.raises(ValueError, match="max_file_bytes"):
            _chunks(path, max_file_bytes=10)


@pytest.mark.parametrize(
    ("option", "value", "error"),
    [
        ("notes", "yes", TypeError),
        ("hidden", 1, TypeError),
        ("rows_per_chunk", 0, ValueError),
        ("headings", None, TypeError),
        ("code_files", "ignore", ValueError),
        ("code_files", None, ValueError),
        ("max_part_bytes", 0, ValueError),
        ("max_parts", True, ValueError),
        ("max_file_bytes", -1, ValueError),
    ],
)
def test_bad_options(tmp_path, option, value, error):
    path = _docx(tmp_path / "d.docx", _p("x"))
    with pytest.raises(error):
        OfficeReader(input_path=path, **{option: value})


def test_two_reads_give_the_same_chunks(tmp_path):
    slides = [(f"slide{i}.xml", _slide(f"s{i}")) for i in range(1, 6)]
    path = _pptx(tmp_path / "d.pptx", slides, [n for n, _ in slides])
    assert _chunks(path) == _chunks(path)


# ---------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------

S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def _sheet(rows: str) -> str:
    return f'<?xml version="1.0"?><worksheet xmlns="{S}"><sheetData>{rows}</sheetData></worksheet>'


def _xlsx(path: Path, sheets: list, shared: list | None = None, extra=None) -> Path:
    """``sheets``: (name, xml or None for a chartsheet, state or None)."""
    entries = "".join(
        f'<sheet name="{name}" sheetId="{i + 1}" r:id="rW{i}"'
        + (f' state="{state}"' if state else "")
        + "/>"
        for i, (name, _, state) in enumerate(sheets)
    )
    rels = [
        (
            f"rW{i}",
            "worksheet" if xml is not None else "chartsheet",
            f"worksheets/s{i}.xml",
        )
        for i, (_, xml, _) in enumerate(sheets)
    ]
    parts = {
        "_rels/.rels": _rels(("rId1", "officeDocument", "xl/workbook.xml")),
        "xl/workbook.xml": (
            f'<?xml version="1.0"?><workbook xmlns="{S}" xmlns:r="{REL}">'
            f"<sheets>{entries}</sheets></workbook>"
        ),
    }
    if shared is not None:
        rels.append(("rSS", "sharedStrings", "sharedStrings.xml"))
        parts["xl/sharedStrings.xml"] = (
            f'<?xml version="1.0"?><sst xmlns="{S}">'
            + "".join(f"<si>{item}</si>" for item in shared)
            + "</sst>"
        )
    parts["xl/_rels/workbook.xml.rels"] = _rels(*rels)
    for i, (_, xml, _) in enumerate(sheets):
        if xml is not None:
            parts[f"xl/worksheets/s{i}.xml"] = xml
    parts.update(extra or {})
    return _write(path, parts)


class TestExcel:
    def test_cell_kinds_read_as_stored(self, tmp_path):
        rows = (
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
            '<row r="2"><c r="A2"><v>3.5</v></c><c r="B2" t="b"><v>1</v></c>'
            '<c r="C2" t="str"><f>A2*2</f><v>7</v></c>'
            '<c r="D2" t="inlineStr"><is><t>in</t></is></c>'
            '<c r="E2" t="e"><v>#DIV/0!</v></c><c r="F2"><f>NOW()</f></c></row>'
        )
        shared = ["<t>name</t>", "<r><t>ri</t></r><r><t>ch</t></r><rPh><t>x</t></rPh>"]
        path = _xlsx(tmp_path / "b.xlsx", [("Data", _sheet(rows), None)], shared)
        (chunk,) = _chunks(path)
        assert chunk["text"] == "name\trich\n3.5\tTRUE\t7\tin\t#DIV/0!"
        assert (chunk["section_type"], chunk["sheet"], chunk["page_number"]) == (
            "table",
            "Data",
            0,
        )
        assert (chunk["row_start"], chunk["row_end"]) == (1, 2)

    def test_a_gap_keeps_the_column_and_empty_rows_are_dropped(self, tmp_path):
        rows = (
            '<row r="1"><c r="A1"><v>1</v></c><c r="C1"><v>3</v></c></row>'
            '<row r="2"><c r="B2" t="inlineStr"><is><t> </t></is></c></row>'
            '<row r="5"><c r="B5"><v>2</v></c></row>'
        )
        (chunk,) = _chunks(_xlsx(tmp_path / "b.xlsx", [("S", _sheet(rows), None)]))
        assert chunk["text"] == "1\t\t3\n\t2"
        assert (chunk["row_start"], chunk["row_end"]) == (1, 5)

    @pytest.mark.parametrize(
        ("ref", "column"), [("A1", 0), ("C7", 2), ("XFD1", 16_383), ("7", None)]
    )
    def test_column_index(self, ref, column):
        assert _office._column_index(ref) == column

    def test_a_long_reference_stops_just_past_the_limit(self):
        """A reference of any length is read only until it passes the limit."""
        limit = _office._MAX_COLUMNS
        for ref in ("A" * 200_000 + "1", "Z" * 50 + "1"):
            assert limit <= _office._column_index(ref) < 27 * limit

    def test_the_last_column_is_read(self, tmp_path):
        rows = '<row r="1"><c r="A1"><v>1</v></c><c r="XFD1"><v>2</v></c></row>'
        (chunk,) = _chunks(_xlsx(tmp_path / "b.xlsx", [("S", _sheet(rows), None)]))
        assert chunk["text"] == "1" + "\t" * 16_383 + "2"

    @pytest.mark.parametrize("ref", ["XFE1", "AAAAAAA1", "A" * 200_000 + "1"])
    def test_a_cell_past_the_last_column_is_refused_not_expanded(self, tmp_path, ref):
        """One cell must not allocate a row of millions of columns."""
        rows = f'<row r="3"><c r="{ref}"><v>1</v></c></row>'
        path = _xlsx(tmp_path / "b.xlsx", [("Data", _sheet(rows), None)])
        with pytest.raises(ValueError, match=r"sheet 'Data': row 3 .*column 16,384") as info:
            _chunks(path)
        assert len(str(info.value)) < 300  # the reference is not echoed whole

    def test_sheets_in_workbook_order_chartsheets_skipped(self, tmp_path):
        one = _sheet('<row r="1"><c r="A1"><v>1</v></c></row>')
        two = _sheet('<row r="1"><c r="A1"><v>2</v></c></row>')
        path = _xlsx(
            tmp_path / "b.xlsx",
            [("Z", one, None), ("Chart", None, None), ("A", two, None)],
        )
        assert [(c["page_number"], c["sheet"], c["text"]) for c in _chunks(path)] == [
            (0, "Z", "1"),
            (2, "A", "2"),
        ]

    def test_rows_per_chunk_splits_a_long_sheet(self, tmp_path):
        rows = "".join(
            f'<row r="{i}"><c r="A{i}"><v>{i}</v></c></row>' for i in range(1, 6)
        )
        path = _xlsx(tmp_path / "b.xlsx", [("S", _sheet(rows), None)])
        got = [
            (c["row_start"], c["row_end"], c["text"])
            for c in _chunks(path, rows_per_chunk=2)
        ]
        assert got == [(1, 2, "1\n2"), (3, 4, "3\n4"), (5, 5, "5")]

    @pytest.mark.parametrize("state", ["hidden", "veryHidden"])
    def test_hidden_sheets_are_marked_or_left_out(self, tmp_path, state):
        cell = _sheet('<row r="1"><c r="A1"><v>1</v></c></row>')
        path = _xlsx(tmp_path / "b.xlsx", [("V", cell, None), ("H", cell, state)])
        assert [(c["sheet"], c["hidden"]) for c in _chunks(path)] == [
            ("V", False),
            ("H", True),
        ]
        assert [c["sheet"] for c in _chunks(path, hidden=False)] == ["V"]

    def test_cells_without_references_follow_one_another(self, tmp_path):
        rows = '<row><c t="inlineStr"><is><t>a</t></is></c><c><v>2</v></c></row>'
        (chunk,) = _chunks(_xlsx(tmp_path / "b.xlsx", [("S", _sheet(rows), None)]))
        assert (chunk["text"], chunk["row_start"]) == ("a\t2", 1)

    def test_a_shared_string_index_out_of_range_reads_empty(self, tmp_path):
        rows = '<row r="1"><c r="A1" t="s"><v>9</v></c><c r="B1"><v>1</v></c></row>'
        path = _xlsx(tmp_path / "b.xlsx", [("S", _sheet(rows), None)], ["<t>a</t>"])
        assert [c["text"] for c in _chunks(path)] == ["\t1"]

    def test_an_empty_workbook_gives_no_chunk(self, tmp_path):
        path = _xlsx(tmp_path / "b.xlsx", [("S", _sheet(""), None)])
        assert _chunks(path) == []

    @pytest.mark.parametrize("suffix", [".xlsx", ".xlsm", ".xltx", ".xltm"])
    def test_every_excel_extension_dispatches(self, tmp_path, suffix):
        path = _xlsx(tmp_path / f"b{suffix}", [("S", _sheet(""), None)])
        assert isinstance(DocumentReader.create(path), OfficeReader)


# ---------------------------------------------------------------------------
# Office Open XML: Strict conformance, ambiguous packages, content decides
# ---------------------------------------------------------------------------

STRICT = "http://purl.oclc.org/ooxml"


class TestPackageReality:
    def test_strict_conformance_reads_like_transitional(self, tmp_path):
        w = f"{STRICT}/wordprocessingml/main"
        rel = f"{STRICT}/officeDocument/relationships"
        path = _write(
            tmp_path / "d.docx",
            {
                "_rels/.rels": (
                    f'<?xml version="1.0"?><Relationships xmlns="{PKG}">'
                    f'<Relationship Id="r1" Type="{rel}/officeDocument"'
                    ' Target="word/document.xml"/></Relationships>'
                ),
                "word/document.xml": (
                    f'<?xml version="1.0"?><w:document xmlns:w="{w}"><w:body>'
                    "<w:p><w:r><w:t>strict</w:t></w:r></w:p></w:body></w:document>"
                ),
            },
        )
        assert [c["text"] for c in _chunks(path)] == ["strict"]

    def test_strict_presentation_follows_its_relationship_ids(self, tmp_path):
        p, a = f"{STRICT}/presentationml/main", f"{STRICT}/drawingml/main"
        rel = f"{STRICT}/officeDocument/relationships"

        def rels(*items):
            body = "".join(
                f'<Relationship Id="{i}" Type="{rel}/{k}" Target="{t}"/>'
                for i, k, t in items
            )
            return f'<?xml version="1.0"?><Relationships xmlns="{PKG}">{body}</Relationships>'

        path = _write(
            tmp_path / "d.pptx",
            {
                "_rels/.rels": rels(("r1", "officeDocument", "ppt/presentation.xml")),
                "ppt/presentation.xml": (
                    f'<?xml version="1.0"?><p:presentation xmlns:p="{p}" xmlns:r="{rel}">'
                    '<p:sldIdLst><p:sldId id="256" r:id="rS"/></p:sldIdLst>'
                    "</p:presentation>"
                ),
                "ppt/_rels/presentation.xml.rels": rels(
                    ("rS", "slide", "slides/s.xml")
                ),
                "ppt/slides/s.xml": (
                    f'<?xml version="1.0"?><p:sld xmlns:p="{p}" xmlns:a="{a}"><p:cSld>'
                    "<p:spTree><p:sp><p:txBody><a:p><a:r><a:t>one</a:t></a:r></a:p>"
                    "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
                ),
            },
        )
        assert [(c["page_number"], c["text"]) for c in _chunks(path)] == [(0, "one")]

    def test_a_part_held_twice_is_refused(self, tmp_path):
        path = tmp_path / "d.docx"
        document = f'<w:document xmlns:w="{W}"/>'
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr(
                "_rels/.rels", _rels(("rId1", "officeDocument", "word/document.xml"))
            )
            zf.writestr("word/document.xml", document)
            with pytest.warns(UserWarning, match="Duplicate name"):
                zf.writestr("word/document.xml", document)
        with pytest.raises(ValueError, match="more than once"):
            _chunks(path)

    def test_the_content_decides_not_the_extension(self, tmp_path):
        slides = [("slide1.xml", _slide("a deck"))]
        path = _pptx(tmp_path / "named.docx", slides, ["slide1.xml"])
        assert [(c["page_number"], c["text"]) for c in _chunks(path)] == [(0, "a deck")]


# ---------------------------------------------------------------------------
# OpenDocument
# ---------------------------------------------------------------------------

ODF = "urn:oasis:names:tc:opendocument:xmlns:"
ODF_NS = (
    f'xmlns:office="{ODF}office:1.0" xmlns:text="{ODF}text:1.0"'
    f' xmlns:table="{ODF}table:1.0" xmlns:draw="{ODF}drawing:1.0"'
    f' xmlns:presentation="{ODF}presentation:1.0"'
)


def _content(
    kind: str, inner: str, root: str = "document-content", extra: str = ""
) -> str:
    return (
        f'<?xml version="1.0"?><office:{root} {ODF_NS}>{extra}<office:body>'
        f"<office:{kind}>{inner}</office:{kind}></office:body></office:{root}>"
    )


def _odf(path: Path, kind: str, inner: str, extra: dict | None = None) -> Path:
    parts = {
        "mimetype": "application/vnd.oasis.opendocument",
        "content.xml": _content(kind, inner),
    }
    parts.update(extra or {})
    return _write(path, parts)


def _cell(text: str = "", repeat: int | None = None) -> str:
    attr = f' table:number-columns-repeated="{repeat}"' if repeat else ""
    body = f"<text:p>{text}</text:p>" if text else ""
    return f"<table:table-cell{attr}>{body}</table:table-cell>"


def _row(cells: str, repeat: int | None = None) -> str:
    attr = f' table:number-rows-repeated="{repeat}"' if repeat else ""
    return f"<table:table-row{attr}>{cells}</table:table-row>"


class TestOpenDocumentText:
    def test_paragraphs_headings_lists_tables_in_order(self, tmp_path):
        inner = (
            "<text:h>Title</text:h><text:p>one</text:p>"
            "<text:list><text:list-item><text:p>item</text:p></text:list-item></text:list>"
            '<table:table table:name="T">'
            + _row(_cell("a") + _cell("b"))
            + _row(_cell() + _cell())
            + _row(_cell("c") + _cell("d"))
            + "</table:table><text:section><text:p>last</text:p></text:section>"
        )
        got = [
            (c["section_type"], c["text"])
            for c in _chunks(_odf(tmp_path / "d.odt", "text", inner))
        ]
        assert got == [
            ("text", "Title\none\nitem"),
            ("table", "a\tb\nc\td"),
            ("text", "last"),
        ]

    def test_spaces_tabs_breaks_spans_and_tails(self, tmp_path):
        inner = (
            '<text:p>a<text:s text:c="3"/>b<text:tab/>c<text:line-break/>'
            "<text:span>d</text:span>e<text:s/>f</text:p>"
        )
        (chunk,) = _chunks(_odf(tmp_path / "d.odt", "text", inner))
        assert chunk["text"] == "a   b\tc\nde f"

    def test_notes_comments_and_tracked_deletions(self, tmp_path):
        inner = (
            "<text:tracked-changes><text:changed-region><text:deletion>"
            "<text:p>gone</text:p></text:deletion></text:changed-region>"
            "</text:tracked-changes>"
            "<text:p>body<text:note><text:note-citation>1</text:note-citation>"
            "<text:note-body><text:p>a note</text:p></text:note-body></text:note>"
            "<office:annotation><text:p>comment</text:p></office:annotation> end</text:p>"
        )
        path = _odf(tmp_path / "d.odt", "text", inner)
        got = [(c["section_type"], c["text"]) for c in _chunks(path)]
        assert got == [("text", "body end"), ("footnote", "a note")]
        assert [c["text"] for c in _chunks(path, notes=False)] == ["body end"]

    def test_a_text_box_inside_a_paragraph_is_read_once(self, tmp_path):
        inner = (
            "<text:p>frame <draw:frame><draw:text-box><text:p>boxed</text:p>"
            "</draw:text-box></draw:frame></text:p>"
        )
        (chunk,) = _chunks(_odf(tmp_path / "d.odt", "text", inner))
        assert chunk["text"] == "frame boxed"

    def test_a_huge_space_count_is_capped(self, tmp_path):
        inner = '<text:p>a<text:s text:c="999999999999"/>b</text:p>'
        (chunk,) = _chunks(_odf(tmp_path / "d.odt", "text", inner))
        assert chunk["text"] == "a" + " " * 1000 + "b"


class TestOpenDocumentSpreadsheet:
    def test_repeats_gaps_and_filler(self, tmp_path):
        table = (
            '<table:table table:name="Data">'
            + _row(_cell("h1") + _cell("x", 2) + _cell(repeat=16381))
            + _row(_cell(repeat=16384), 3)
            + _row(
                _cell(repeat=2)
                + _cell("v")
                + "<table:covered-table-cell/>"
                + _cell("w"),
                2,
            )
            + _row(_cell(repeat=16384), 1048570)
            + "</table:table>"
            '<table:table table:name="Empty">'
            + _row(_cell(repeat=16384), 1048576)
            + "</table:table>"
        )
        chunks = _chunks(_odf(tmp_path / "b.ods", "spreadsheet", table))
        (chunk,) = chunks
        assert chunk["text"] == "h1\tx\tx\n\t\tv\t\tw\n\t\tv\t\tw"
        assert (chunk["sheet"], chunk["page_number"]) == ("Data", 0)
        assert (chunk["row_start"], chunk["row_end"]) == (1, 6)
        assert "hidden" not in chunk

    def test_rows_per_chunk_applies(self, tmp_path):
        table = '<table:table table:name="S">' + _row(_cell("r"), 5) + "</table:table>"
        path = _odf(tmp_path / "b.ods", "spreadsheet", table)
        got = [(c["row_start"], c["row_end"]) for c in _chunks(path, rows_per_chunk=2)]
        assert got == [(1, 2), (3, 4), (5, 5)]

    def test_a_value_repeated_past_the_sheet_is_refused(self, tmp_path):
        wide = (
            '<table:table table:name="S">' + _row(_cell("x", 10**9)) + "</table:table>"
        )
        with pytest.raises(ValueError, match="past column"):
            _chunks(_odf(tmp_path / "w.ods", "spreadsheet", wide))
        tall = (
            '<table:table table:name="S">' + _row(_cell("x"), 10**12) + "</table:table>"
        )
        with pytest.raises(ValueError, match="past row"):
            _chunks(_odf(tmp_path / "t.ods", "spreadsheet", tall))


class TestOpenDocumentPages:
    @pytest.mark.parametrize(
        ("suffix", "kind"), [(".odp", "presentation"), (".odg", "drawing")]
    )
    def test_a_chunk_per_page_then_its_notes(self, tmp_path, suffix, kind):
        def page(text: str, notes: str = "") -> str:
            spoken = (
                f"<presentation:notes><draw:frame><draw:text-box><text:p>{notes}</text:p>"
                "</draw:text-box></draw:frame></presentation:notes>"
                if notes
                else ""
            )
            return (
                f"<draw:page><draw:frame><draw:text-box><text:p>{text}</text:p>"
                f"</draw:text-box></draw:frame>{spoken}</draw:page>"
            )

        inner = page("first", "say") + page("") + page("third")
        path = _odf(tmp_path / f"d{suffix}", kind, inner)
        got = [(c["section_type"], c["page_number"], c["text"]) for c in _chunks(path)]
        assert got == [
            ("text", 0, "first"),
            ("footnote", 0, "say"),
            ("text", 2, "third"),
        ]
        assert [c["text"] for c in _chunks(path, notes=False)] == ["first", "third"]


class TestOpenDocumentPackage:
    def test_flat_xml_reads_like_the_package(self, tmp_path):
        inner = "<text:p>flat</text:p>"
        path = tmp_path / "d.fodt"
        path.write_text(_content("text", inner, root="document"), encoding="utf-8")
        (chunk,) = _chunks(path)
        assert (chunk["text"], chunk["part"], chunk["has_macros"]) == (
            "flat",
            "flat",
            False,
        )
        (packaged,) = _chunks(_odf(tmp_path / "d.odt", "text", inner))
        assert packaged["text"] == chunk["text"]

    def test_flat_xml_with_a_byte_order_mark_and_scripts(self, tmp_path):
        scripts = "<office:scripts><office:script/></office:scripts>"
        xml = _content("text", "<text:p>x</text:p>", root="document", extra=scripts)
        path = tmp_path / "d.fodt"
        path.write_bytes(b"\xef\xbb\xbf" + xml.encode("utf-8"))
        assert [c["has_macros"] for c in _chunks(path)] == [True]

    def test_other_xml_is_refused(self, tmp_path):
        path = tmp_path / "d.fodt"
        path.write_text('<?xml version="1.0"?><html/>', encoding="utf-8")
        with pytest.raises(ValueError, match="not a flat OpenDocument file"):
            _chunks(path)

    def test_flat_xml_entities_are_refused(self, tmp_path):
        path = tmp_path / "d.fodt"
        path.write_text(
            '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY x "y">]>'
            + _content("text", "<text:p>&x;</text:p>", root="document").split("?>", 1)[
                1
            ],
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="entit"):
            _chunks(path)

    def test_flat_xml_over_the_part_limit(self, tmp_path):
        path = tmp_path / "d.fodt"
        path.write_text(
            _content("text", "<text:p>x</text:p>", root="document"), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="max_part_bytes"):
            _chunks(path, max_part_bytes=20)

    def test_an_encrypted_package_is_refused(self, tmp_path):
        manifest = (
            f'<?xml version="1.0"?><manifest:manifest xmlns:manifest="{ODF}manifest:1.0">'
            '<manifest:file-entry manifest:full-path="content.xml">'
            "<manifest:encryption-data/></manifest:file-entry></manifest:manifest>"
        )
        path = _odf(tmp_path / "d.odt", "text", "", {"META-INF/manifest.xml": manifest})
        with pytest.raises(ValueError, match="encrypted with a password"):
            _chunks(path)

    def test_basic_macros_are_flagged(self, tmp_path):
        path = _odf(
            tmp_path / "d.odt",
            "text",
            "<text:p>x</text:p>",
            {"Basic/Standard/M.xml": "<a/>"},
        )
        assert [c["has_macros"] for c in _chunks(path)] == [True]

    def test_a_formula_gives_its_annotation(self, tmp_path):
        math = "http://www.w3.org/1998/Math/MathML"
        xml = (
            f'<?xml version="1.0"?><math xmlns="{math}"><semantics><mrow/>'
            '<annotation encoding="StarMath 5.0">a over b</annotation></semantics></math>'
        )
        path = _write(tmp_path / "f.odf", {"content.xml": xml})
        assert [c["text"] for c in _chunks(path)] == ["a over b"]

    def test_a_body_of_another_kind(self, tmp_path):
        with pytest.raises(ValueError, match="not a text document"):
            _chunks(_odf(tmp_path / "d.odt", "chart", ""))

    def test_no_body(self, tmp_path):
        path = _write(
            tmp_path / "d.odt", {"content.xml": f"<office:document-content {ODF_NS}/>"}
        )
        with pytest.raises(ValueError, match="no office:body"):
            _chunks(path)

    @pytest.mark.parametrize(
        "suffix",
        [
            ".odt",
            ".ott",
            ".ods",
            ".ots",
            ".odp",
            ".otp",
            ".odg",
            ".otg",
            ".odf",
            ".fodt",
            ".fods",
            ".fodp",
            ".fodg",
        ],
    )
    def test_every_extension_dispatches(self, tmp_path, suffix):
        path = _odf(tmp_path / f"d{suffix}", "text", "")
        assert isinstance(DocumentReader.create(path), OfficeReader)


# ---------------------------------------------------------------------------
# The rest of corpus knows the extensions the reader reads
# ---------------------------------------------------------------------------


class TestExtensionsAreKnownElsewhere:
    def test_a_url_with_any_office_extension_is_a_download(self):
        for known in (
            DocumentReader._DOWNLOADABLE_EXTENSIONS,
            _url_handler._DOWNLOADABLE_EXTENSIONS,
        ):
            # Add-ins are code: a URL naming one is not fetched as a document.
            documents = set(OfficeReader.file_types) - set(_CODE_EXTENSIONS)
            assert documents <= set(known)

    @pytest.mark.parametrize(
        ("suffixes", "expected"),
        [
            (
                [
                    *(".docx", ".docm", ".dotx", ".dotm"),
                    *(".odt", ".ott", ".fodt"),
                    *(".doc", ".dot", ".wbk"),
                ],
                "article",
            ),
            (
                [
                    *(".xlsx", ".xlsm", ".xltx", ".xltm"),
                    *(".ods", ".ots", ".fods"),
                    *(".xls", ".xlt"),
                ],
                "spreadsheet",
            ),
        ],
    )
    def test_text_and_sheet_extensions_infer_a_source_type(self, suffixes, expected):
        for suffix in suffixes:
            assert SourceType.infer(Path(f"file{suffix}")).value == expected


# ---------------------------------------------------------------------------
# Headings: a chunk keeps the section it belongs to
# ---------------------------------------------------------------------------


def _styled(text: str, style: str | None = None, outline: int | None = None) -> str:
    properties = ""
    if style is not None:
        properties += f'<w:pStyle w:val="{style}"/>'
    if outline is not None:
        properties += f'<w:outlineLvl w:val="{outline}"/>'
    if properties:
        properties = f"<w:pPr>{properties}</w:pPr>"
    return f"<w:p>{properties}<w:r><w:t>{text}</w:t></w:r></w:p>"


def _style(style_id: str, name: str, based: str | None = None, outline=None) -> str:
    inner = f'<w:name w:val="{name}"/>'
    if based:
        inner += f'<w:basedOn w:val="{based}"/>'
    if outline is not None:
        inner += f'<w:pPr><w:outlineLvl w:val="{outline}"/></w:pPr>'
    return f'<w:style w:type="paragraph" w:styleId="{style_id}">{inner}</w:style>'


STYLES = (
    f'<?xml version="1.0"?><w:styles xmlns:w="{W}">'
    + _style("Nadpis1", "heading 1")
    + _style("Nadpis2", "heading 2")
    + _style("Sub", "My sub", based="Mid")
    + _style("Mid", "My mid", based="Nadpis2")
    + _style("Outl", "Custom", outline=2)
    + _style("LoopA", "a", based="LoopB")
    + _style("LoopB", "b", based="LoopA")
    + _style("Body", "heading text")
    + _style("Linked", "heading 1 char")
    + '<w:style w:type="character" w:styleId="Chr"><w:name w:val="heading 1"/></w:style>'
    + "</w:styles>"
)


def _headed_docx(path: Path, body: str) -> Path:
    return _docx(
        path,
        body,
        extra={"word/styles.xml": STYLES},
        doc_rels=[("rSt", "styles", "styles.xml")],
    )


class TestHeadings:
    def test_word_headings_split_and_label_chunks(self, tmp_path):
        table = "<w:tbl><w:tr><w:tc>" + _p("cell") + "</w:tc></w:tr></w:tbl>"
        body = (
            _p("preface")
            + _styled("One", "Nadpis1")
            + _p("a")
            + table
            + _p("b")
            + _styled("Two", "Nadpis2")
            + _p("c")
        )
        got = [
            (c["section_type"], c["text"], c.get("heading"), c.get("heading_level"))
            for c in _chunks(_headed_docx(tmp_path / "d.docx", body))
        ]
        assert got == [
            ("text", "preface", None, None),
            ("text", "One\na", "One", 1),
            ("table", "cell", "One", 1),
            ("text", "b", "One", 1),
            ("text", "Two\nc", "Two", 2),
        ]

    @pytest.mark.parametrize(
        ("style", "outline", "level"),
        [
            ("Nadpis2", None, 2),
            ("Sub", None, 2),  # based on a style based on heading 2
            ("Outl", None, 3),  # the style sets outline level 2 (0-based)
            (None, 0, 1),  # set on the paragraph itself
            ("Nadpis1", 4, 5),  # the paragraph's own level wins
            ("Nadpis1", 9, None),  # level 9 is body text
            ("LoopA", None, None),  # styles based on each other
            ("Body", None, None),  # a name that only starts like a heading
            ("Linked", None, None),  # "heading 1 char": more than the built-in name
            ("Chr", None, None),  # a character style of that name
            ("Missing", None, None),
        ],
    )
    def test_how_a_word_heading_is_found(self, tmp_path, style, outline, level):
        body = _styled("H", style, outline) + _p("x")
        (chunk,) = _chunks(_headed_docx(tmp_path / "d.docx", body))
        assert chunk.get("heading_level") == level
        assert chunk["text"] == "H\nx"

    def test_without_a_styles_part_only_direct_levels_count(self, tmp_path):
        body = _styled("A", "Nadpis1") + _styled("B", None, 1) + _p("x")
        got = [
            (c["text"], c.get("heading_level"))
            for c in _chunks(_docx(tmp_path / "d.docx", body))
        ]
        assert got == [("A", None), ("B\nx", 2)]

    def test_headings_off_reads_them_as_paragraphs(self, tmp_path):
        body = _p("a") + _styled("One", "Nadpis1") + _p("b")
        (chunk,) = _chunks(_headed_docx(tmp_path / "d.docx", body), headings=False)
        assert chunk["text"] == "a\nOne\nb"
        assert "heading" not in chunk

    def test_an_empty_heading_does_not_start_a_section(self, tmp_path):
        body = _p("a") + _styled(" ", "Nadpis1") + _p("b")
        (chunk,) = _chunks(_headed_docx(tmp_path / "d.docx", body))
        assert "heading" not in chunk

    def test_opendocument_headings(self, tmp_path):
        inner = (
            "<text:p>preface</text:p>"
            '<text:h text:outline-level="1">One</text:h><text:p>a</text:p>'
            '<table:table table:name="T">' + _row(_cell("cell")) + "</table:table>"
            '<text:h text:outline-level="3">Deep</text:h><text:p>b</text:p>'
            "<text:h>Plain</text:h>"
            '<text:h text:outline-level="99">Far</text:h>'
        )
        path = _odf(tmp_path / "d.odt", "text", inner)
        got = [
            (c["text"], c.get("heading"), c.get("heading_level")) for c in _chunks(path)
        ]
        assert got == [
            ("preface", None, None),
            ("One\na", "One", 1),
            ("cell", "One", 1),
            ("Deep\nb", "Deep", 3),
            ("Plain", "Plain", 1),
            ("Far", "Far", 10),
        ]
        joined = "\n".join(c["text"] for c in _chunks(path, headings=False))
        assert joined == "preface\nOne\na\ncell\nDeep\nb\nPlain\nFar"


# ---------------------------------------------------------------------------
# Every piece of text is read once
# ---------------------------------------------------------------------------

MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"


def _alternate(choice: str, fallback: str) -> str:
    return (
        f'<mc:AlternateContent xmlns:mc="{MC}"><mc:Choice Requires="x">{choice}'
        f"</mc:Choice><mc:Fallback>{fallback}</mc:Fallback></mc:AlternateContent>"
    )


class TestReadOnce:
    def test_a_word_text_box_is_not_read_from_its_fallback_too(self, tmp_path):
        box = "<w:txbxContent>" + _p("box") + "</w:txbxContent>"
        body = (
            "<w:p><w:r><w:t>body </w:t></w:r><w:r>"
            + _alternate(box, f"<w:pict>{box}</w:pict>")
            + "</w:r></w:p>"
        )
        (chunk,) = _chunks(_docx(tmp_path / "d.docx", body))
        assert chunk["text"] == "body box"

    def test_moved_text_is_read_at_its_new_place_only(self, tmp_path):
        body = (
            "<w:p><w:moveFrom><w:r><w:t>moved</w:t></w:r></w:moveFrom>"
            "<w:r><w:t>stay</w:t></w:r></w:p>"
            "<w:p><w:moveTo><w:r><w:t>moved</w:t></w:r></w:moveTo></w:p>"
        )
        (chunk,) = _chunks(_docx(tmp_path / "d.docx", body))
        assert chunk["text"] == "stay\nmoved"

    def test_a_nested_word_table_is_its_cells_text(self, tmp_path):
        inner = "<w:tbl><w:tr><w:tc>" + _p("inner") + "</w:tc></w:tr></w:tbl>"
        body = (
            "<w:tbl><w:tr><w:tc>"
            + _p("outer")
            + inner
            + "</w:tc><w:tc>"
            + _p("b")
            + "</w:tc></w:tr></w:tbl>"
        )
        (chunk,) = _chunks(_docx(tmp_path / "d.docx", body))
        assert chunk["text"] == "outer\ninner\tb"

    def test_rows_and_cells_inside_content_controls_are_found(self, tmp_path):
        body = (
            "<w:tbl><w:sdt><w:sdtContent><w:tr><w:sdt><w:sdtContent><w:tc>"
            + _p("a")
            + "</w:tc></w:sdtContent></w:sdt><w:tc>"
            + _p("b")
            + "</w:tc></w:tr></w:sdtContent></w:sdt></w:tbl>"
        )
        (chunk,) = _chunks(_docx(tmp_path / "d.docx", body))
        assert chunk["text"] == "a\tb"

    def test_a_text_box_in_a_table_cell_paragraph_is_read_once(self, tmp_path):
        cell = (
            "<w:p><w:r><w:t>cell </w:t></w:r><w:r><w:txbxContent>"
            + _p("box")
            + "</w:txbxContent></w:r></w:p>"
        )
        body = f"<w:tbl><w:tr><w:tc>{cell}</w:tc></w:tr></w:tbl>"
        (chunk,) = _chunks(_docx(tmp_path / "d.docx", body))
        assert chunk["text"] == "cell box"

    def test_a_slide_shape_is_not_read_from_its_fallback_too(self, tmp_path):
        def shape(text: str) -> str:
            return f"<p:sp><p:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp>"

        slides = [
            ("slide1.xml", _slide("title", table=_alternate(shape("m"), shape("m"))))
        ]
        (chunk,) = _chunks(_pptx(tmp_path / "d.pptx", slides, ["slide1.xml"]))
        assert chunk["text"] == "title\nm"

    def test_a_nested_opendocument_table_is_its_cells_text(self, tmp_path):
        inner = "<table:table>" + _row(_cell("inner")) + "</table:table>"
        outer_cell = (
            f"<table:table-cell><text:p>outer</text:p>{inner}</table:table-cell>"
        )
        body = "<table:table>" + _row(outer_cell + _cell("b")) + "</table:table>"
        (chunk,) = _chunks(_odf(tmp_path / "d.odt", "text", body))
        assert chunk["text"] == "outer\ninner\tb"


class TestDamagedPackage:
    def _flagged(self, source: Path, target: Path) -> Path:
        """Copy *source* with every member marked encrypted at the ZIP level."""
        raw = bytearray(source.read_bytes())
        for signature, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
            at = raw.find(signature)
            while at >= 0:
                raw[at + offset] |= 1
                at = raw.find(signature, at + 4)
        target.write_bytes(bytes(raw))
        return target

    def test_a_member_encrypted_at_the_zip_level_is_a_value_error(self, tmp_path):
        plain = _docx(tmp_path / "plain.docx", _p("x"))
        with pytest.raises(ValueError, match="cannot be read from the package"):
            _chunks(self._flagged(plain, tmp_path / "d.docx"))

    def test_a_damaged_member_is_a_value_error_naming_the_part(self, tmp_path):
        path = tmp_path / "d.docx"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
            zf.writestr(
                "_rels/.rels", _rels(("rId1", "officeDocument", "word/document.xml"))
            )
            zf.writestr("word/document.xml", f'<w:document xmlns:w="{W}"/>' + " " * 200)
        raw = bytearray(path.read_bytes())
        at = raw.find(b"<w:document")
        raw[at + 60 : at + 70] = (
            b"\xff" * 10
        )  # the stored bytes no longer match the CRC
        path.write_bytes(bytes(raw))
        with pytest.raises(ValueError, match=r"word/document\.xml"):
            _chunks(path)


# ---------------------------------------------------------------------------
# Word hidden text is flagged, and left out on request
# ---------------------------------------------------------------------------


def _run(text: str, vanish: str | None = None) -> str:
    if vanish is None:
        return f"<w:r><w:t>{text}</w:t></w:r>"
    value = "" if vanish == "" else f' w:val="{vanish}"'
    return f"<w:r><w:rPr><w:vanish{value}/></w:rPr><w:t>{text}</w:t></w:r>"


class TestHiddenText:
    @pytest.mark.parametrize("vanish", ["", "1", "true", "on"])
    def test_hidden_runs_are_read_and_flagged(self, tmp_path, vanish):
        body = f"<w:p>{_run('seen ')}{_run('secret', vanish)}</w:p>"
        (chunk,) = _chunks(_docx(tmp_path / "d.docx", body))
        assert (chunk["text"], chunk["has_hidden_text"]) == ("seen secret", True)

    @pytest.mark.parametrize("vanish", ["0", "false", "off"])
    def test_vanish_turned_off_is_ordinary_text(self, tmp_path, vanish):
        body = f"<w:p>{_run('seen ')}{_run('shown', vanish)}</w:p>"
        (chunk,) = _chunks(_docx(tmp_path / "d.docx", body))
        assert chunk["text"] == "seen shown"
        assert "has_hidden_text" not in chunk

    def test_hidden_false_leaves_hidden_runs_out(self, tmp_path):
        body = (
            f"<w:p>{_run('seen')}{_run(' secret', '')}</w:p>"
            f"<w:p>{_run('all hidden', '')}</w:p>"
        )
        (chunk,) = _chunks(_docx(tmp_path / "d.docx", body), hidden=False)
        assert chunk["text"] == "seen"
        assert "has_hidden_text" not in chunk

    def test_tables_footnotes_and_headings_carry_the_flag(self, tmp_path):
        table = f"<w:tbl><w:tr><w:tc><w:p>{_run('x', '')}</w:p></w:tc></w:tr></w:tbl>"
        heading = f'<w:p><w:pPr><w:outlineLvl w:val="0"/></w:pPr>{_run("H", "")}</w:p>'
        notes = (
            f'<?xml version="1.0"?><w:footnotes xmlns:w="{W}"><w:footnote w:id="1">'
            f"<w:p>{_run('n', '')}</w:p></w:footnote></w:footnotes>"
        )
        path = _docx(
            tmp_path / "d.docx",
            _p("plain") + table + heading + _p("under"),
            extra={"word/footnotes.xml": notes},
            doc_rels=[("rF", "footnotes", "footnotes.xml")],
        )
        got = [
            (c["section_type"], c["text"], c.get("has_hidden_text"))
            for c in _chunks(path)
        ]
        assert got == [
            ("text", "plain", None),
            ("table", "x", True),
            ("text", "H\nunder", True),
            ("footnote", "n", True),
        ]
        hidden_out = [
            (c["section_type"], c["text"]) for c in _chunks(path, hidden=False)
        ]
        assert hidden_out == [("text", "plain"), ("text", "under")]

    def test_a_hidden_run_without_text_sets_no_flag(self, tmp_path):
        body = f"<w:p>{_run('seen')}<w:r><w:rPr><w:vanish/></w:rPr><w:tab/></w:r></w:p>"
        (chunk,) = _chunks(_docx(tmp_path / "d.docx", body))
        assert "has_hidden_text" not in chunk


class TestOpenDocumentHiddenText:
    def test_conditional_hidden_text_is_read_and_flagged(self, tmp_path):
        inner = (
            '<text:p>seen <text:hidden-text text:condition="x" text:string-value="secret"'
            ' text:is-hidden="true"/></text:p>'
        )
        path = _odf(tmp_path / "d.odt", "text", inner)
        (chunk,) = _chunks(path)
        assert (chunk["text"], chunk["has_hidden_text"]) == ("seen secret", True)
        (out,) = _chunks(path, hidden=False)
        assert out["text"] == "seen"
        assert "has_hidden_text" not in out

    def test_hidden_text_shown_by_its_condition_is_ordinary(self, tmp_path):
        inner = (
            '<text:p>seen <text:hidden-text text:string-value="shown"'
            ' text:is-hidden="false"/></text:p>'
        )
        (chunk,) = _chunks(_odf(tmp_path / "d.odt", "text", inner), hidden=False)
        assert chunk["text"] == "seen shown"
        assert "has_hidden_text" not in chunk

    def test_a_hidden_paragraph(self, tmp_path):
        inner = (
            "<text:p>seen</text:p>"
            '<text:p><text:hidden-paragraph text:is-hidden="true"/>secret</text:p>'
            '<text:p><text:hidden-paragraph text:is-hidden="false"/>shown</text:p>'
        )
        path = _odf(tmp_path / "d.odt", "text", inner)
        (chunk,) = _chunks(path)
        assert (chunk["text"], chunk["has_hidden_text"]) == (
            "seen\nsecret\nshown",
            True,
        )
        assert [c["text"] for c in _chunks(path, hidden=False)] == ["seen\nshown"]

    @pytest.mark.parametrize(
        ("attributes", "is_hidden"),
        [
            ('text:display="none"', True),
            ('text:display="condition" text:is-hidden="true"', True),
            ('text:display="condition" text:is-hidden="false"', False),
            ('text:display="true"', False),
            ("", False),
        ],
    )
    def test_sections(self, tmp_path, attributes, is_hidden):
        inner = (
            f"<text:p>seen</text:p><text:section {attributes}>"
            "<text:section><text:p>inside</text:p></text:section></text:section>"
            "<text:p>after</text:p>"
        )
        path = _odf(tmp_path / "d.odt", "text", inner)
        (chunk,) = _chunks(path)
        assert chunk["text"] == "seen\ninside\nafter"
        assert chunk.get("has_hidden_text") == (True if is_hidden else None)
        expected = "seen\nafter" if is_hidden else "seen\ninside\nafter"
        assert [c["text"] for c in _chunks(path, hidden=False)] == [expected]

    def test_after_a_hidden_section_text_is_not_flagged(self, tmp_path):
        inner = (
            '<text:section text:display="none"><text:p>secret</text:p></text:section>'
            '<text:h text:outline-level="1">Next</text:h><text:p>after</text:p>'
        )
        chunks = _chunks(_odf(tmp_path / "d.odt", "text", inner))
        assert [(c["text"], c.get("has_hidden_text")) for c in chunks] == [
            ("secret", True),
            ("Next\nafter", None),
        ]

    def test_hidden_text_in_a_note_is_flagged(self, tmp_path):
        inner = (
            "<text:p>body<text:note><text:note-body><text:p>"
            '<text:hidden-text text:string-value="n"/></text:p>'
            "</text:note-body></text:note></text:p>"
        )
        chunks = _chunks(_odf(tmp_path / "d.odt", "text", inner))
        assert [
            (c["section_type"], c["text"], c.get("has_hidden_text")) for c in chunks
        ] == [
            ("text", "body", None),
            ("footnote", "n", True),
        ]


# ---------------------------------------------------------------------------
# Word hiding set by a style
# ---------------------------------------------------------------------------


def _hiding_styles(default_vanish: bool = False) -> str:
    def style(kind, style_id, vanish=None, based=None):
        rpr = ""
        if vanish is not None:
            value = "" if vanish == "on" else f' w:val="{vanish}"'
            rpr = f"<w:rPr><w:vanish{value}/></w:rPr>"
        base = f'<w:basedOn w:val="{based}"/>' if based else ""
        return f'<w:style w:type="{kind}" w:styleId="{style_id}">{base}{rpr}</w:style>'

    defaults = (
        "<w:docDefaults><w:rPrDefault><w:rPr><w:vanish/></w:rPr></w:rPrDefault>"
        "</w:docDefaults>"
        if default_vanish
        else ""
    )
    return (
        f'<?xml version="1.0"?><w:styles xmlns:w="{W}">{defaults}'
        + style("character", "HiddenChar", "on")
        + style("character", "ChildChar", None, "HiddenChar")
        + style("character", "ShownChar", "0", "HiddenChar")
        + style("paragraph", "HiddenPara", "on")
        + style("paragraph", "LoopA", None, "LoopB")
        + style("paragraph", "LoopB", None, "LoopA")
        + "</w:styles>"
    )


def _styled_docx(path: Path, body: str, default_vanish: bool = False) -> Path:
    return _docx(
        path,
        body,
        extra={"word/styles.xml": _hiding_styles(default_vanish)},
        doc_rels=[("rSt", "styles", "styles.xml")],
    )


def _styled_run(
    text: str, char_style: str | None = None, vanish: str | None = None
) -> str:
    props = ""
    if char_style:
        props += f'<w:rStyle w:val="{char_style}"/>'
    if vanish is not None:
        props += f'<w:vanish w:val="{vanish}"/>'
    rpr = f"<w:rPr>{props}</w:rPr>" if props else ""
    return f"<w:r>{rpr}<w:t>{text}</w:t></w:r>"


class TestHiddenByStyle:
    @pytest.mark.parametrize(
        ("run", "hidden"),
        [
            (_styled_run("s", "HiddenChar"), True),
            (_styled_run("s", "ChildChar"), True),  # based on a hiding style
            (_styled_run("s", "ShownChar"), False),  # its own w:val="0" wins
            (_styled_run("s", "HiddenChar", "0"), False),  # the run's own setting wins
            (_styled_run("s", "Missing"), False),
        ],
    )
    def test_a_character_style(self, tmp_path, run, hidden):
        body = f"<w:p>{_styled_run('seen ')}{run}</w:p>"
        path = _styled_docx(tmp_path / "d.docx", body)
        (chunk,) = _chunks(path)
        assert chunk.get("has_hidden_text") == (True if hidden else None)
        (out,) = _chunks(path, hidden=False)
        assert out["text"] == ("seen" if hidden else "seen s")

    def test_a_paragraph_style_hides_its_runs_unless_a_run_says_otherwise(
        self, tmp_path
    ):
        body = (
            _p("seen")
            + '<w:p><w:pPr><w:pStyle w:val="HiddenPara"/></w:pPr>'
            + _styled_run("secret ")
            + _styled_run("shown", vanish="0")
            + "</w:p>"
        )
        path = _styled_docx(tmp_path / "d.docx", body)
        (chunk,) = _chunks(path)
        assert (chunk["text"], chunk["has_hidden_text"]) == ("seen\nsecret shown", True)
        assert [c["text"] for c in _chunks(path, hidden=False)] == ["seen\nshown"]

    def test_the_document_default(self, tmp_path):
        body = f"<w:p>{_styled_run('secret ')}{_styled_run('shown', vanish='0')}</w:p>"
        path = _styled_docx(tmp_path / "d.docx", body, default_vanish=True)
        assert [c["text"] for c in _chunks(path, hidden=False)] == ["shown"]

    def test_styles_based_on_each_other_end(self, tmp_path):
        body = (
            '<w:p><w:pPr><w:pStyle w:val="LoopA"/></w:pPr>'
            + _styled_run("x")
            + "</w:p>"
        )
        (chunk,) = _chunks(_styled_docx(tmp_path / "d.docx", body))
        assert "has_hidden_text" not in chunk

    def test_an_empty_styles_part_with_headings_reads(self, tmp_path):
        path = _docx(
            tmp_path / "d.docx",
            _p("x"),
            extra={"word/styles.xml": f'<w:styles xmlns:w="{W}"/>'},
            doc_rels=[("rSt", "styles", "styles.xml")],
        )
        assert [c["text"] for c in _chunks(path)] == ["x"]


# ---------------------------------------------------------------------------
# OpenDocument hiding set by a style
# ---------------------------------------------------------------------------

ODF_STYLE = f'xmlns:style="{ODF}style:1.0"'


def _odf_style(family: str, name: str, display: str | None = None, parent=None) -> str:
    props = f'<style:text-properties text:display="{display}"/>' if display else ""
    base = f' style:parent-style-name="{parent}"' if parent else ""
    return f'<style:style style:name="{name}" style:family="{family}"{base}>{props}</style:style>'


def _odf_styled(path: Path, inner: str, automatic: str = "", shared: str = "") -> Path:
    content = (
        f'<?xml version="1.0"?><office:document-content {ODF_NS} {ODF_STYLE}>'
        f"<office:automatic-styles>{automatic}</office:automatic-styles>"
        f"<office:body><office:text>{inner}</office:text></office:body>"
        "</office:document-content>"
    )
    styles = (
        f'<?xml version="1.0"?><office:document-styles {ODF_NS} {ODF_STYLE}>'
        f"<office:styles>{shared}</office:styles></office:document-styles>"
    )
    return _write(path, {"content.xml": content, "styles.xml": styles})


class TestOpenDocumentHiddenByStyle:
    def test_a_span_style_in_content(self, tmp_path):
        inner = '<text:p>seen <text:span text:style-name="T1">secret</text:span> end</text:p>'
        path = _odf_styled(tmp_path / "d.odt", inner, _odf_style("text", "T1", "none"))
        (chunk,) = _chunks(path)
        assert (chunk["text"], chunk["has_hidden_text"]) == ("seen secret end", True)
        (out,) = _chunks(path, hidden=False)
        assert out["text"] == "seen  end"
        assert "has_hidden_text" not in out

    def test_a_paragraph_style_in_styles_xml_through_a_parent(self, tmp_path):
        inner = '<text:p>seen</text:p><text:p text:style-name="P1">secret</text:p>'
        path = _odf_styled(
            tmp_path / "d.odt",
            inner,
            automatic=_odf_style("paragraph", "P1", parent="Hidden"),
            shared=_odf_style("paragraph", "Hidden", "none"),
        )
        (chunk,) = _chunks(path)
        assert chunk.get("has_hidden_text") is True
        assert [c["text"] for c in _chunks(path, hidden=False)] == ["seen"]

    @pytest.mark.parametrize(
        ("styles", "hidden"),
        [
            (_odf_style("text", "T1", "true"), False),
            (
                _odf_style("text", "T1", "none")
                + _odf_style("text", "T2", "true", "T1"),
                False,
            ),
            (_odf_style("paragraph", "T2", "none"), False),  # another family
            (
                _odf_style("text", "T2", parent="T3")
                + _odf_style("text", "T3", parent="T2"),
                False,
            ),
        ],
    )
    def test_shown_styles(self, tmp_path, styles, hidden):
        inner = '<text:p>seen <text:span text:style-name="T2">x</text:span></text:p>'
        path = _odf_styled(tmp_path / "d.odt", inner, styles)
        (chunk,) = _chunks(path)
        assert chunk.get("has_hidden_text") == (True if hidden else None)

    def test_flat_file_styles(self, tmp_path):
        xml = (
            f'<?xml version="1.0"?><office:document {ODF_NS} {ODF_STYLE}>'
            "<office:automatic-styles>"
            + _odf_style("text", "T1", "none")
            + "</office:automatic-styles><office:body><office:text>"
            '<text:p>a<text:span text:style-name="T1">b</text:span></text:p>'
            "</office:text></office:body></office:document>"
        )
        path = tmp_path / "d.fodt"
        path.write_text(xml, encoding="utf-8")
        assert [c["text"] for c in _chunks(path, hidden=False)] == ["a"]


# ---------------------------------------------------------------------------
# The outline above a chunk, and slide titles
# ---------------------------------------------------------------------------


def _titled_slide(title: str | None, body: str, kind: str = "title") -> str:
    def shape(text: str, ph: str | None) -> str:
        nv = f'<p:nvSpPr><p:nvPr><p:ph type="{ph}"/></p:nvPr></p:nvSpPr>' if ph else ""
        return f"<p:sp>{nv}<p:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp>"

    shapes = (shape(title, kind) if title is not None else "") + shape(body, None)
    return (
        f'<?xml version="1.0"?><p:sld xmlns:p="{P}" xmlns:a="{A}"><p:cSld><p:spTree>'
        f"{shapes}</p:spTree></p:cSld></p:sld>"
    )


class TestOutline:
    def test_the_heading_path_follows_the_outline(self, tmp_path):
        inner = (
            '<text:h text:outline-level="1">A</text:h><text:p>a</text:p>'
            '<text:h text:outline-level="2">A1</text:h><text:p>a1</text:p>'
            '<text:h text:outline-level="4">deep</text:h><text:p>d</text:p>'
            '<text:h text:outline-level="2">A2</text:h><text:p>a2</text:p>'
            '<text:h text:outline-level="1">B</text:h><text:p>b</text:p>'
        )
        chunks = _chunks(_odf(tmp_path / "d.odt", "text", inner))
        assert [c["heading_path"] for c in chunks] == [
            ["A"],
            ["A", "A1"],
            ["A", "A1", "deep"],  # a skipped level does not leave a gap
            ["A", "A2"],
            ["B"],
        ]

    def test_the_heading_path_in_word(self, tmp_path):
        body = _styled("One", "Nadpis1") + _styled("Two", "Nadpis2") + _p("x")
        chunks = _chunks(_headed_docx(tmp_path / "d.docx", body))
        assert [c["heading_path"] for c in chunks] == [["One"], ["One", "Two"]]

    def test_slides_carry_their_title(self, tmp_path):
        slides = [
            ("slide1.xml", _titled_slide("Intro", "hello")),
            ("slide2.xml", _titled_slide("Cover", "x", kind="ctrTitle")),
            ("slide3.xml", _titled_slide(None, "untitled")),
            ("slide4.xml", _titled_slide("  ", "blank title")),
        ]
        extra = {
            "ppt/slides/_rels/slide1.xml.rels": _rels(
                ("rN", "notesSlide", "../notesSlides/notesSlide1.xml")
            ),
            "ppt/notesSlides/notesSlide1.xml": _notes("say"),
        }
        path = _pptx(tmp_path / "d.pptx", slides, [n for n, _ in slides], extra)
        got = [
            (c["text"], c.get("heading"), c.get("heading_level")) for c in _chunks(path)
        ]
        assert got == [
            ("Intro\nhello", "Intro", 1),
            ("say", "Intro", 1),
            ("Cover\nx", "Cover", 1),
            ("untitled", None, None),
            ("blank title", None, None),
        ]
        assert _chunks(path)[0]["heading_path"] == ["Intro"]

    def test_a_title_reads_on_one_line(self, tmp_path):
        title = (
            '<p:sp><p:nvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:txBody>'
            "<a:p><a:r><a:t>Two </a:t></a:r><a:br/><a:r><a:t> lines</a:t></a:r></a:p>"
            "<a:p><a:r><a:t>and more</a:t></a:r></a:p></p:txBody></p:sp>"
        )
        xml = (
            f'<?xml version="1.0"?><p:sld xmlns:p="{P}" xmlns:a="{A}"><p:cSld>'
            f"<p:spTree>{title}</p:spTree></p:cSld></p:sld>"
        )
        path = _pptx(tmp_path / "d.pptx", [("slide1.xml", xml)], ["slide1.xml"])
        assert _chunks(path)[0]["heading"] == "Two lines and more"
        assert all("heading" not in c for c in _chunks(path, headings=False))


# ---------------------------------------------------------------------------
# Legacy names and add-ins
# ---------------------------------------------------------------------------

OLE2 = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 504


class TestLegacyAndCode:
    @pytest.mark.parametrize(
        "suffix", [".doc", ".dot", ".wbk", ".xls", ".xlt", ".ppt", ".pot", ".pps"]
    )
    def test_a_legacy_binary_file_is_refused_with_the_reason(self, tmp_path, suffix):
        path = tmp_path / f"old{suffix}"
        path.write_bytes(OLE2)
        reader = DocumentReader.create(path)
        assert isinstance(reader, OfficeReader)
        with pytest.raises(ValueError, match="legacy binary document"):
            list(reader.get_raw_chunks())

    def test_a_modern_package_under_a_legacy_name_is_read(self, tmp_path):
        path = _docx(tmp_path / "saved-as.doc", _p("modern"))
        assert [c["text"] for c in _chunks(path)] == ["modern"]

    @pytest.mark.parametrize(
        ("suffix", "kind"),
        [
            (".wll", "Word add-in"),
            (".wwl", "Word add-in"),
            (".xll", "program library"),
            (".xll_", "program library"),
            (".xla", "Excel add-in"),
            (".xla_", "Excel add-in"),
            (".xla5", "Excel add-in"),
            (".xla8", "Excel add-in"),
            (".xlam", "Excel add-in"),
            (".xlm", "macro sheet"),
            (".xlw", "workspace"),
            (".ppa", "PowerPoint add-in"),
            (".ppam", "PowerPoint add-in"),
            (".XLAM", "Excel add-in"),
        ],
    )
    def test_add_ins_are_refused_by_name_whatever_the_content(
        self, tmp_path, suffix, kind
    ):
        # A readable package: the name, not the content, decides here.
        path = _docx(tmp_path / f"tool{suffix}", _p("looks like text"))
        reader = DocumentReader.create(path)
        assert isinstance(reader, OfficeReader)
        with pytest.raises(ValueError, match=f"{kind}.*not a document"):
            list(reader.get_raw_chunks())

    def test_every_registered_extension_is_known_to_the_reader(self):
        registered = set(OfficeReader.file_types)
        assert set(_LEGACY_EXTENSIONS) <= registered
        assert set(_CODE_EXTENSIONS) <= registered

    def test_code_files_skip_passes_over_an_add_in_with_a_warning(
        self, tmp_path, caplog, captured_logger
    ):
        path = _docx(tmp_path / "tool.xlam", _p("looks like text"))
        with captured_logger(logging.WARNING, _office.__name__):
            assert _chunks(path, code_files="skip") == []
        (record,) = caplog.records
        assert "an Excel add-in (macros), not a document" in record.getMessage()
        assert "code_files='skip'" in record.getMessage()

    def test_code_files_skip_changes_nothing_for_documents(self, tmp_path):
        path = _docx(tmp_path / "d.docx", _p("x"))
        assert _chunks(path, code_files="skip") == _chunks(path)
        old = tmp_path / "old.doc"
        old.write_bytes(OLE2)
        with pytest.raises(ValueError, match="legacy binary"):
            _chunks(old, code_files="skip")

    def test_the_refusal_names_the_skip_option(self, tmp_path):
        path = _docx(tmp_path / "tool.ppam", _p("x"))
        with pytest.raises(ValueError, match="code_files='skip'"):
            _chunks(path)

    def test_an_add_in_inside_a_zip_follows_the_policy(self, tmp_path):
        inner = _docx(tmp_path / "tool.xlam", _p("x")).read_bytes()
        archive = tmp_path / "bundle.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("tool.xlam", inner)
            zf.writestr("note.txt", "a plain note")
        texts = [
            c["text"]
            for c in ZipReader(
                input_path=archive, reader_kwargs={".xlam": {"code_files": "skip"}}
            ).get_raw_chunks()
        ]
        assert texts == ["a plain note"]


def _bounded(path: Path, **kwargs) -> list:
    """Chunks as ``get_documents`` sees them (the text budget applies here)."""
    return list(OfficeReader(input_path=path, **kwargs)._iter_raw_chunks())


class TestTextLimit:
    """``max_text_chars`` bounds the text one file yields (repeat amplification)."""

    @staticmethod
    def _repeated(tmp_path, cols, rows, name="b.ods"):
        inner = (
            '<table:table table:name="T">'
            + _row(_cell("x", cols), rows)
            + "</table:table>"
        )
        return _odf(tmp_path / name, "spreadsheet", inner)

    def test_the_default_refuses_a_tiny_file_that_repeats_into_billions(self, tmp_path):
        """481 bytes, within both repeat limits, would yield ~34e9 characters."""
        path = self._repeated(tmp_path, 16_384, 1_048_575)
        assert path.stat().st_size < 1_000
        # By default the ratio stops it first, at the 1 Mi floor ...
        with pytest.raises(ValueError, match=r"max_text_chars_per_byte=50"):
            for _ in OfficeReader(input_path=path)._iter_raw_chunks():
                pass
        # ... and without the ratio, the absolute limit still does.
        reader = OfficeReader(input_path=path, max_text_chars_per_byte=None)
        with pytest.raises(ValueError, match=r"max_text_chars=268,435,456"):
            for _ in reader._iter_raw_chunks():
                pass

    def test_within_the_limit_nothing_changes(self, tmp_path):
        path = self._repeated(tmp_path, 3, 4)
        total = sum(len(c["text"]) for c in _bounded(path))
        # Exactly at the limit is within it; one character less is not.
        assert _bounded(path, max_text_chars=total) == _bounded(path)
        assert all("text_truncated" not in c for c in _bounded(path))
        with pytest.raises(ValueError, match="max_text_chars"):
            _bounded(path, max_text_chars=total - 1)

    def test_refuse_names_the_file_and_the_ways_out(self, tmp_path):
        path = self._repeated(tmp_path, 3, 4)
        with pytest.raises(ValueError, match="b.ods") as info:
            _bounded(path, max_text_chars=10)
        assert "on_text_limit='truncate'" in str(info.value)

    def test_truncate_keeps_exactly_the_limit_and_warns(
        self, tmp_path, caplog, captured_logger
    ):
        path = self._repeated(tmp_path, 3, 1_000)
        with captured_logger(logging.WARNING, "scikitplot.corpus._base"):
            chunks = _bounded(
                path, max_text_chars=2_000, on_text_limit="truncate", rows_per_chunk=100
            )
        assert sum(len(c["text"]) for c in chunks) == 2_000
        assert [c.get("text_truncated", False) for c in chunks] == [False, False, False, True]
        assert chunks[-1]["raw_text"] == chunks[-1]["text"]
        (record,) = caplog.records
        assert "truncated" in record.getMessage()

    def test_none_disables_the_limit(self, tmp_path):
        path = self._repeated(tmp_path, 3, 50)
        assert _bounded(path, max_text_chars=None) == _bounded(path)

    def test_a_flat_opendocument_file_is_bounded_too(self, tmp_path):
        inner = '<table:table table:name="T">' + _row(_cell("x", 10), 10) + "</table:table>"
        path = tmp_path / "b.fods"
        path.write_text(_content("spreadsheet", inner, root="document"), encoding="utf-8")
        with pytest.raises(ValueError, match="max_text_chars=5"):
            _bounded(path, max_text_chars=5)

    @pytest.mark.parametrize(
        ("option", "value"),
        [
            ("max_text_chars", 0),
            ("max_text_chars", -1),
            ("max_text_chars", True),
            ("max_text_chars", 1.5),
            ("on_text_limit", "skip"),
        ],
    )
    def test_bad_options_are_refused(self, tmp_path, option, value):
        path = self._repeated(tmp_path, 1, 1)
        with pytest.raises(ValueError, match=option):
            OfficeReader(input_path=path, **{option: value})


class TestChunkSizeUnderTheLimit:
    """No row or chunk is built much past the text limit (memory)."""

    LIMIT = 1_000
    CELL = 100
    #: A chunk stops growing once past the limit, and a line once past it:
    #: at most the limit, one more line (limit + one cell), and separators.
    BOUND = 2 * LIMIT + CELL + 8

    def _largest(self, path, **kwargs) -> int:
        reader = OfficeReader(input_path=path, max_text_chars=self.LIMIT, **kwargs)
        return max(len(c["text"]) for c in reader.get_raw_chunks())

    @pytest.mark.parametrize(
        ("cap", "expected"),
        [
            (None, "ab\tcd\tef"),
            (8, "ab\tcd\tef"),  # exactly the limit: complete
            (5, "ab\tcd\tef"),  # "ab\tcd" is 5: not past it yet, so one more
            (4, "ab\tcd"),  # cut short only once strictly past the limit
            (1, "ab"),
        ],
    )
    def test_a_line_cut_short_is_always_past_the_limit(self, cap, expected):
        assert _office._join_capped(["ab", "cd", "ef"], "\t", cap) == expected

    def test_opendocument_repeated_cells_and_rows(self, tmp_path):
        inner = (
            '<table:table table:name="T">'
            + _row(_cell("x" * self.CELL, 1_000), 500)
            + "</table:table>"
        )
        path = _odf(tmp_path / "b.ods", "spreadsheet", inner)
        assert self._largest(path) <= self.BOUND

    def test_excel_cells_sharing_one_string(self, tmp_path):
        cells = "".join('<c t="s"><v>0</v></c>' for _ in range(1_000))
        rows = "".join(f'<row r="{i}">{cells}</row>' for i in range(1, 41))
        path = _xlsx(
            tmp_path / "b.xlsx",
            [("S", _sheet(rows), None)],
            [f"<t>{'x' * self.CELL}</t>"],
        )
        assert self._largest(path) <= self.BOUND

    def test_a_table_in_a_text_document(self, tmp_path):
        inner = (
            '<table:table table:name="T">'
            + _row(_cell("x" * self.CELL, 1_000), 500)
            + "</table:table>"
        )
        path = _odf(tmp_path / "b.odt", "text", inner)
        assert self._largest(path) <= self.BOUND

    def test_within_the_limit_chunks_are_unchanged(self, tmp_path):
        inner = '<table:table table:name="T">' + _row(_cell("ab", 3), 7) + "</table:table>"
        path = _odf(tmp_path / "b.ods", "spreadsheet", inner)
        plain = _chunks(path, max_text_chars=None, max_text_chars_per_byte=None)
        assert _chunks(path, rows_per_chunk=500) == plain
        assert len(plain) == 1

    def test_the_budget_still_decides_refuse_or_truncate(self, tmp_path):
        inner = (
            '<table:table table:name="T">'
            + _row(_cell("x" * self.CELL, 1_000), 500)
            + "</table:table>"
        )
        path = _odf(tmp_path / "b.ods", "spreadsheet", inner)
        with pytest.raises(ValueError, match="max_text_chars=1,000"):
            _bounded(path, max_text_chars=self.LIMIT)
        kept = _bounded(path, max_text_chars=self.LIMIT, on_text_limit="truncate")
        assert sum(len(c["text"]) for c in kept) == self.LIMIT


# ---------------------------------------------------------------------------
# The part limit in proportion to the file (max_part_bytes_per_byte, CX-39)
# ---------------------------------------------------------------------------

_MI = 1024 * 1024


def _part_size(path: Path, part: str) -> int:
    with zipfile.ZipFile(path) as zf:
        return zf.getinfo(part).file_size


def _docx_with_part_of(path: Path, size: int) -> Path:
    """A ``.docx`` whose ``word/document.xml`` is exactly *size* bytes."""
    empty = _part_size(_docx(path, _p("")), "word/document.xml")
    _docx(path, _p("x" * (size - empty)))
    assert _part_size(path, "word/document.xml") == size
    return path


class TestPartRatio:
    """A part may inflate to ``max(ratio x file size, 1 Mi)`` bytes."""

    def test_default_is_50(self, tmp_path):
        reader = OfficeReader(input_path=_docx(tmp_path / "d.docx", _p("x")))
        assert reader.max_part_bytes_per_byte == 50

    @pytest.mark.parametrize(
        ("size", "kwargs", "limit", "option"),
        [
            (0, {}, _MI, "max_part_bytes_per_byte=50"),
            (_MI // 50, {}, _MI, "max_part_bytes_per_byte=50"),
            (_MI // 50 + 1, {}, 50 * (_MI // 50 + 1), "max_part_bytes_per_byte=50"),
            (3 * _MI + 1, {"max_part_bytes_per_byte": 0.5}, 3 * _MI // 2 + 1, "=0.5"),
            (10 * _MI, {}, 256 * _MI, "max_part_bytes=268,435,456"),
            (_MI, {"max_part_bytes": 1000}, 1000, "max_part_bytes=1,000"),
            (1, {"max_part_bytes_per_byte": None}, 256 * _MI, "max_part_bytes="),
        ],
    )
    def test_the_limit_in_force(self, tmp_path, size, kwargs, limit, option):
        path = _docx(tmp_path / "d.docx", _p("x"))
        found, described = OfficeReader(input_path=path, **kwargs)._part_limit(size)
        assert found == limit
        assert option in described

    def test_a_part_of_exactly_the_floor_is_read(self, tmp_path):
        path = _docx_with_part_of(tmp_path / "d.docx", _MI)
        assert path.stat().st_size * 50 < _MI  # the floor decides
        assert len(_chunks(path)) == 1

    def test_a_part_one_byte_past_the_floor_is_refused(self, tmp_path):
        path = _docx_with_part_of(tmp_path / "d.docx", _MI + 1)
        size = path.stat().st_size
        with pytest.raises(ValueError) as caught:
            _chunks(path)
        message = str(caught.value)
        assert "'word/document.xml'" in message
        assert f"{_MI + 1:,} bytes" in message
        assert f"{_MI:,} bytes for a file of {size:,} bytes" in message
        assert "max_part_bytes_per_byte=50" in message

    @pytest.mark.parametrize("kwargs", [{"max_part_bytes_per_byte": None}, {"max_part_bytes_per_byte": 5000}])
    def test_none_or_a_larger_ratio_reads_it(self, tmp_path, kwargs):
        path = _docx_with_part_of(tmp_path / "d.docx", _MI + 1)
        assert len(_chunks(path, **kwargs)) == 1

    def test_the_limit_follows_the_file_size(self, tmp_path):
        # The same part is read once the package is large enough for it.
        path = _docx_with_part_of(tmp_path / "d.docx", _MI + 1)
        with zipfile.ZipFile(path, "a", zipfile.ZIP_STORED) as zf:
            zf.writestr("docProps/thumbnail.bin", bytes(range(256)) * 128)
        assert path.stat().st_size * 50 > _MI + 1
        assert len(_chunks(path)) == 1

    def test_every_package_kind_is_bounded(self, tmp_path):
        body = "x" * (_MI + 1)
        slides = [("s.xml", _slide(body))]
        for path in (
            _pptx(tmp_path / "d.pptx", slides, ["s.xml"]),
            _odf(tmp_path / "d.odt", "text", f"<text:p>{body}</text:p>"),
            _xlsx(tmp_path / "d.xlsx", [("S", _sheet(f"<!--{body}-->"), None)]),
        ):
            with pytest.raises(ValueError, match="max_part_bytes_per_byte=50"):
                _chunks(path)

    def test_a_flat_file_is_not_compressed_so_the_ratio_does_not_apply(self, tmp_path):
        path = tmp_path / "d.fodt"
        text = "x" * (2 * _MI)
        path.write_text(
            _content("text", f"<text:p>{text}</text:p>", root="document"),
            encoding="utf-8",
        )
        chunks = _chunks(path, max_part_bytes_per_byte=0.25)
        assert [len(c["text"]) for c in chunks] == [2 * _MI]

    @pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "50"])
    def test_bad_ratios_are_refused(self, tmp_path, value):
        path = _docx(tmp_path / "d.docx", _p("x"))
        with pytest.raises(ValueError, match="max_part_bytes_per_byte"):
            OfficeReader(input_path=path, max_part_bytes_per_byte=value)


LOOK = "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0"
SVG = "urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"


def _font_run(text: str, *fonts: str, style: str = "") -> str:
    """A Word run; *fonts* are attributes of ``w:rFonts`` such as ``ascii=Symbol``."""
    pairs = "".join(' w:{}="{}"'.format(*font.split("=")) for font in fonts)
    style = f'<w:rStyle w:val="{style}"/>' if style else ""
    properties = f"<w:rPr>{style}{f'<w:rFonts{pairs}/>' if pairs else ''}</w:rPr>"
    return f'<w:r>{properties}<w:t xml:space="preserve">{text}</w:t></w:r>'


class TestFontsOfSigns:
    """In the fonts Symbol and Wingdings a letter draws a sign: 10 μg is not 10 mg."""

    BOTH = ("ascii=Symbol", "hAnsi=Symbol")

    def _word(self, tmp_path, inner, **options):
        fonts = '<w:rPr><w:rFonts w:ascii="{0}" w:hAnsi="{0}"/></w:rPr>'
        styles = "".join(
            f'<w:style w:type="{kind}" w:styleId="{name}">{based}{properties}</w:style>'
            for kind, name, based, properties in (
                ("character", "Greek", "", fonts.format("Symbol")),
                ("character", "Child", '<w:basedOn w:val="Greek"/>', ""),
                ("character", "Plain", '<w:basedOn w:val="Greek"/>', fonts.format("Arial")),
                ("character", "Bold", "", "<w:rPr><w:b/></w:rPr>"),
                ("paragraph", "Ticks", "", fonts.format("Wingdings")),
            )
        )
        path = _docx(
            tmp_path / "a.docx",
            inner,
            {"word/styles.xml": f'<w:styles xmlns:w="{W}">{styles}</w:styles>'},
            [("rId1", "styles", "styles.xml")],
        )
        return [chunk["text"] for chunk in _chunks(path, **options)]

    @pytest.mark.parametrize(
        ("run", "text"),
        [
            (_font_run("m", *BOTH), "μ"),
            (_font_run("\uf06d", *BOTH), "μ"),
            (_font_run("m\u00b3", *BOTH), "μ≥"),
            (_font_run("m\u00b3", "ascii=Symbol"), "μ\u00b3"),
            (_font_run("m\u00b3", "hAnsi=Symbol"), "m≥"),
            (_font_run("m\uf06d", "ascii=Symbol"), "μμ"),
            (_font_run("m\uf06d", "hAnsi=Symbol"), "mμ"),
            (_font_run("m", "ascii=Symbol", "asciiTheme=minorHAnsi"), "m"),
            (_font_run("m", "eastAsia=Symbol", "cs=Symbol"), "m"),
            (_font_run("m", "ascii=Arial", "hAnsi=Arial"), "m"),
            (_font_run("m", style="Greek"), "μ"),
            (_font_run("m", style="Child"), "μ"),
            (_font_run("m", style="Plain"), "m"),
            (_font_run("m", "ascii=Arial", style="Greek"), "m"),
            (_font_run("m", style="None"), "m"),
        ],
    )
    def test_the_font_of_a_word_run(self, tmp_path, run, text):
        body = f"<w:p>{_font_run('10 ')}{run}{_font_run('g')}</w:p>"
        assert self._word(tmp_path, body) == [f"10 {text}g"]

    def test_a_word_file_without_styles(self, tmp_path):
        path = _docx(tmp_path / "b.docx", f"<w:p>{_font_run('m', *self.BOTH)}{_font_run('g')}</w:p>")
        assert [chunk["text"] for chunk in _chunks(path)] == ["μg"]

    def test_the_font_of_a_word_paragraph(self, tmp_path):
        inner = (
            _font_run("\u00fc")
            + _font_run("\u00fc", style="Bold")
            + _font_run(" done", "ascii=Arial", "hAnsi=Arial")
            + _font_run("m", style="Greek")
        )
        body = f'<w:p><w:pPr><w:pStyle w:val="Ticks"/></w:pPr>{inner}</w:p>'
        assert self._word(tmp_path, body) == ["✓✓ doneμ"]

    @pytest.mark.parametrize(
        ("sign", "text"),
        [
            ('w:font="Symbol" w:char="F06D"', "μ"),
            ('w:font="Symbol" w:char="006D"', "μ"),
            ('w:font="Wingdings" w:char="f0fe"', "☑"),
            ('w:font="Webdings" w:char="F061"', "\uf061"),
            ('w:font="Arial" w:char="00B5"', "µ"),
            ('w:char="F06D"', "\uf06d"),
            ('w:font="Symbol"', "\ufffd"),
            ('w:font="Symbol" w:char="zz"', "\ufffd"),
            ('w:font="Symbol" w:char="-6D"', "\ufffd"),
            ('w:font="Symbol" w:char="FFFFFFFFFFFFFFFFFF"', "\ufffd"),
        ],
    )
    def test_a_sign_that_was_put_in(self, tmp_path, sign, text):
        body = f"<w:p><w:r><w:t>10</w:t><w:sym {sign}/><w:t>g</w:t></w:r></w:p>"
        assert self._word(tmp_path, body) == [f"10{text}g"]

    def test_a_hidden_sign(self, tmp_path):
        sign = '<w:sym w:font="Symbol" w:char="F06D"/>'
        body = f"<w:p>{_font_run('a')}<w:r><w:rPr><w:vanish/></w:rPr>{sign}</w:r></w:p>"
        path = _docx(tmp_path / "b.docx", body)
        (chunk,) = _chunks(path)
        assert (chunk["text"], chunk["has_hidden_text"]) == ("aμ", True)
        (chunk,) = _chunks(path, hidden=False)
        assert chunk["text"] == "a"
        assert "has_hidden_text" not in chunk

    def test_a_text_box_does_not_change_the_font_around_it(self, tmp_path):
        box = f"<w:pict><w:txbxContent><w:p>{_font_run('m', 'ascii=Arial')}</w:p></w:txbxContent></w:pict>"
        run = _font_run("m", *self.BOTH).replace("</w:r>", box + "<w:t>m</w:t></w:r>")
        assert self._word(tmp_path, f"<w:p>{run}</w:p>") == ["μmμ"]

    @pytest.mark.parametrize(
        ("fonts", "text", "expected"),
        [
            ('<a:latin typeface="Symbol"/>', "m\uf06d", "μμ"),
            ('<a:sym typeface="Wingdings"/>', "\uf0e0", "→"),
            ('<a:sym typeface="Wingdings"/>', "next", "next"),  # it stays on later words
            ('<a:latin typeface="Symbol"/><a:sym typeface="Wingdings"/>', "m\uf0e0", "μ→"),
            ('<a:latin typeface="+mn-lt"/>', "m", "m"),
            ('<a:cs typeface="Symbol"/>', "m", "m"),
        ],
    )
    @pytest.mark.parametrize("tag", ["r", "fld"])
    def test_powerpoint(self, tmp_path, fonts, text, expected, tag):
        run = f"<a:{tag}><a:rPr>{fonts}</a:rPr><a:t>{text}</a:t></a:{tag}><a:r><a:t>m</a:t></a:r>"
        slide = _slide("@").replace("<a:r><a:t>@</a:t></a:r>", run)
        assert run in slide
        path = _pptx(tmp_path / "a.pptx", [("s1.xml", slide)], ["s1.xml"])
        assert [chunk["text"] for chunk in _chunks(path)] == [expected + "m"]

    def test_excel(self, tmp_path):
        names = ("Arial", "Wingdings", "Symbol")
        fonts = "".join(f'<font><name val="{name}"/></font>' for name in names)
        formats = "".join(f'<xf fontId="{i}"/>' for i in (0, 1, 2, 0)) + '<xf/><xf fontId="x"/>'
        styles = (
            f'<styleSheet xmlns="{S}"><fonts>{fonts}<font/></fonts>'
            f'<cellStyleXfs><xf fontId="1"/></cellStyleXfs><cellXfs>{formats}</cellXfs></styleSheet>'
        )

        def run(text, font=""):
            font = f'<rPr><rFont val="{font}"/></rPr>' if font else ""
            return f"<r>{font}<t>{text}</t></r>"

        shared = [
            "<t>\u00fc</t>",
            run("10 ") + run("m", "Symbol") + run("g"),
            run("m") + run("g", "Arial"),
        ]
        cells = [
            ('s="1" t="s"', "<v>0</v>", "✓"),
            ('s="0" t="s"', "<v>0</v>", "\u00fc"),
            ('t="s"', "<v>0</v>", "\u00fc"),
            ('s="4" t="s"', "<v>0</v>", "\u00fc"),
            ('s="5" t="s"', "<v>0</v>", "\u00fc"),
            ('s="99" t="s"', "<v>0</v>", "\u00fc"),
            ('s="0" t="s"', "<v>1</v>", "10 μg"),
            ('s="2" t="s"', "<v>2</v>", "μg"),
            ('s="2" t="inlineStr"', "<is><t>m</t></is>", "μ"),
            ('s="1" t="str"', "<f>CHAR(252)</f><v>\u00fc</v>", "✓"),
            ('s="1"', "<v>5</v>", "5"),
            ('s="1" t="b"', "<v>1</v>", "TRUE"),
        ]
        row = "".join(f"<c {attributes}>{value}</c>" for attributes, value, _ in cells)
        path = _xlsx(
            tmp_path / "a.xlsx",
            [("One", _sheet(f'<row r="1">{row}</row>'), None)],
            shared,
            {"xl/styles.xml": styles},
        )
        with zipfile.ZipFile(path) as book:
            parts = {name: book.read(name) for name in book.namelist()}
        rels = "xl/_rels/workbook.xml.rels"
        parts[rels] = _rels(
            ("rW0", "worksheet", "worksheets/s0.xml"),
            ("rSS", "sharedStrings", "sharedStrings.xml"),
            ("rST", "styles", "styles.xml"),
        )
        (chunk,) = _chunks(_write(path, parts))
        assert chunk["text"].split("\t") == [expected for _, _, expected in cells]

    def _opendocument(self, tmp_path, kind, inner):
        def style(name, family, font="", parent=""):
            parent = f' style:parent-style-name="{parent}"' if parent else ""
            font = f"<style:text-properties {font}/>" if font else ""
            return f'<style:style style:name="{name}" style:family="{family}"{parent}>{font}</style:style>'

        symbol = 'style:font-name="Symbol1"'
        styles = (
            '<style:font-face style:name="Symbol1" svg:font-family="&apos;Symbol&apos;"/>'
            '<style:font-face style:name="Arial" svg:font-family="Arial"/>'
            + style("T1", "text", symbol)
            + style("T2", "text", parent="T1")
            + style("T3", "text", 'style:font-name="Arial"')
            + style("T4", "text", "look:font-family=\"'Wingdings'\"")
            + style("P1", "paragraph", symbol)
            + style("T1", "paragraph", 'style:font-name="Arial"')
            + style("C1", "table-cell", 'style:font-name="Wingdings"')
            + style("C2", "table-cell", 'style:font-name="Arial"')
        )
        path = _odf(tmp_path / f"a.{kind}", {"odt": "text", "ods": "spreadsheet"}[kind], inner)
        with zipfile.ZipFile(path) as package:
            parts = {name: package.read(name).decode() for name in package.namelist()}
        content = parts["content.xml"]
        at = content.index("<office:body")
        spaces = "".join(
            f' xmlns:{name}="{uri}"'
            for name, uri in (("look", LOOK), ("svg", SVG), ("style", _office._O_STYLE))
        )
        automatic = f"<office:automatic-styles{spaces}>{styles}</office:automatic-styles>"
        parts["content.xml"] = content[:at] + automatic + content[at:]
        return [chunk["text"] for chunk in _chunks(_write(path, parts))]

    @pytest.mark.parametrize(
        ("inner", "text"),
        [
            ('<text:p>10 <text:span text:style-name="T1">m</text:span>g</text:p>', "10 μg"),
            ('<text:p>10 <text:span text:style-name="T1">\uf06d</text:span>g</text:p>', "10 μg"),
            ('<text:p><text:span text:style-name="T2">m</text:span></text:p>', "μ"),
            ('<text:p><text:span text:style-name="T4">\u00fc</text:span></text:p>', "✓"),
            ('<text:p text:style-name="P1">m<text:s/>m</text:p>', "μ μ"),
            ('<text:h text:style-name="P1">m</text:h>', "μ"),
            (
                '<text:p text:style-name="P1">m<text:span text:style-name="T3">m</text:span>m</text:p>',
                "μmμ",
            ),
            (
                '<text:p><text:span text:style-name="T1"><text:span text:style-name="no">m</text:span>'
                "<text:a>m</text:a></text:span>m</text:p>",
                "μμm",
            ),
            (
                '<text:p text:style-name="P1"><text:hidden-text text:string-value="m" text:is-hidden="{}"/></text:p>'.format(
                    "false"
                ),
                "μ",
            ),
            (
                '<text:p text:style-name="P1"><text:hidden-text text:string-value="m"/></text:p>',
                "μ",
            ),
            ('<text:p text:style-name="T1">m</text:p>', "m"),  # the family counts
        ],
    )
    def test_opendocument_text(self, tmp_path, inner, text):
        assert self._opendocument(tmp_path, "odt", inner) == [text]

    def test_opendocument_cells(self, tmp_path):
        tick = "<text:p>\u00fc</text:p>"
        cells = (
            f'<table:table-cell table:style-name="C1">{tick}</table:table-cell>'
            f"<table:table-cell>{tick}</table:table-cell>"
            f'<table:table-cell table:number-columns-repeated="3">{tick}</table:table-cell>'
            f"<table:table-cell>{tick}</table:table-cell>"
            f'<table:table-cell table:style-name="C2">{tick}</table:table-cell>'
            f'<table:table-cell><text:p text:style-name="P1">m</text:p></table:table-cell>'
            f"<table:covered-table-cell/><table:table-cell>{tick}</table:table-cell>"
            '<table:table-cell table:style-name="C1" office:value-type="float"><text:p>5</text:p></table:table-cell>'
            f'<table:table-cell table:style-name="C1" office:value-type="string">{tick}</table:table-cell>'
        )
        row = f"<table:table-row>{cells}</table:table-row>"
        table = (
            '<table:table table:name="One"><table:table-column table:number-columns-repeated="2"/>'
            '<table:table-column-group><table:table-column table:default-cell-style-name="C1"'
            ' table:number-columns-repeated="3"/></table:table-column-group><table:table-column/>'
            f"{row}{row}</table:table>"
        )
        line = "✓\t\u00fc\t✓\t✓\t✓\t\u00fc\t\u00fc\tμ\t\t\u00fc\t5\t✓"
        assert self._opendocument(tmp_path, "ods", table) == [f"{line}\n{line}"]
