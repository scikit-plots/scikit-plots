# scikitplot/corpus/_readers/tests/test__epub.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Tests for :class:`EPUBReader`.

Every book is made in the test, so no binary fixture is needed: EPUB 2 and
3, books with a missing, locked or damaged part, and paths that lead astray.
"""

from __future__ import annotations

import logging
import random
import sys
import warnings
import zipfile
from pathlib import Path

import pytest

from ... import _readers
from ..._base import DocumentReader
from ..._schema import SectionType, SourceType
from .._epub import _MAX_LABEL_CHARS, EPUBReader, _list_names
from .._html import _html_chunks
from .._zip import ArchiveBudgetError

_OPF = "http://www.idpf.org/2007/opf"
_OPS = "http://www.idpf.org/2007/ops"
_PAGE = "application/xhtml+xml"


def _container(package: str = "OEBPS/content.opf", kind: str | None = None) -> str:
    kind = kind or "application/oebps-package+xml"
    return (
        "<?xml version='1.0'?><container version='1.0'"
        " xmlns='urn:oasis:names:tc:opendocument:xmlns:container'><rootfiles>"
        f"<rootfile full-path='{package}' media-type='{kind}'/>"
        "</rootfiles></container>"
    )


def _xhtml(body: str, head: str = "<title>The Book</title>") -> str:
    return (
        "<?xml version='1.0' encoding='utf-8'?><!DOCTYPE html>"
        f"<html xmlns='http://www.w3.org/1999/xhtml' xmlns:epub='{_OPS}'>"
        f"<head>{head}</head><body>{body}</body></html>"
    )


def _opf(items: list, spine: list, metadata: str = "", extra: str = "", toc: str = "") -> str:
    """A package file. *items*: ``(id, href[, media type[, more]])``; *spine*: ids or ``(id, more)``."""
    manifest = "".join(
        f"<item id='{i[0]}' href='{i[1]}' media-type='{i[2] if len(i) > 2 else _PAGE}'"
        f" {i[3] if len(i) > 3 else ''}/>"
        for i in items
    )
    refs = "".join(
        f"<itemref idref='{r}'/>" if isinstance(r, str) else f"<itemref idref='{r[0]}' {r[1]}/>"
        for r in spine
    )
    return (
        f"<?xml version='1.0' encoding='utf-8'?><package xmlns='{_OPF}'"
        " xmlns:dc='http://purl.org/dc/elements/1.1/' version='3.0'>"
        f"<metadata xmlns:opf='{_OPF}'>{metadata}</metadata>"
        f"<manifest>{manifest}</manifest><spine {toc}>{refs}</spine>{extra}</package>"
    )


def _write(path: Path, files: dict, container: str | None = None) -> Path:
    """Write a book. *files* names are inside ``OEBPS/`` unless they begin with ``/``."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as book:
        book.writestr("mimetype", "application/epub+zip", zipfile.ZIP_STORED)
        book.writestr("META-INF/container.xml", container or _container())
        for name, content in files.items():
            book.writestr(name[1:] if name.startswith("/") else f"OEBPS/{name}", content)
    return path


def _simple(tmp_path: Path, bodies: dict, spine: list | None = None, **more) -> Path:
    """A book with one page for each of *bodies*, in that order unless *spine* says other."""
    files = {name: _xhtml(body) for name, body in bodies.items()}
    files.update(more.pop("files", {}))
    items = [(name, name) for name in bodies] + more.pop("items", [])
    files["content.opf"] = _opf(items, spine or list(bodies), **more)
    return _write(tmp_path / "book.epub", files)


def _read(path: Path, **options) -> tuple[EPUBReader, list[dict]]:
    reader = DocumentReader.create(path, **options)
    assert type(reader) is EPUBReader
    return reader, list(reader.get_raw_chunks())


def _texts(chunks: list[dict]) -> list[str]:
    return [chunk["text"] for chunk in chunks]


def _nav(entries: str, more: str = "") -> str:
    return _xhtml(f"<nav epub:type='toc'><h1><span>Contents</span></h1><ol>{entries}</ol></nav>{more}")


_NAV_ITEM = ("nav", "nav.xhtml", _PAGE, "properties='nav'")


@pytest.fixture(autouse=True)
def _needs_beautifulsoup(request):
    if "without_beautifulsoup" not in request.node.name:
        pytest.importorskip("bs4")


# ---------------------------------------------------------------------------
# The reading order
# ---------------------------------------------------------------------------


def test_the_reader_is_registered_and_public():
    assert DocumentReader.subclass_by_type()[".epub"] is EPUBReader
    assert "EPUBReader" in _readers.__all__


def test_chapters_come_in_the_order_of_the_spine_not_of_the_file_names(tmp_path):
    path = _simple(
        tmp_path,
        {"a.xhtml": "<h1>Second chapter</h1>", "b.xhtml": "<h1>First chapter</h1>"},
        spine=["b.xhtml", "a.xhtml"],
    )
    reader, chunks = _read(path)
    assert _texts(chunks) == ["First chapter", "Second chapter"]
    assert [c["epub_part"] for c in chunks] == ["OEBPS/b.xhtml", "OEBPS/a.xhtml"]
    assert [c["spine_index"] for c in chunks] == [0, 1]
    assert [c["input_path"] for c in chunks] == [
        "book.epub/OEBPS/b.xhtml",
        "book.epub/OEBPS/a.xhtml",
    ]
    assert reader.coverage.summary() == "2 read, 0 empty of 2 part(s)"
    assert reader.part_problems == {}


def test_a_part_in_the_manifest_alone_is_not_read(tmp_path):
    path = _simple(
        tmp_path, {"a.xhtml": "<p>In.</p>", "b.xhtml": "<p>Out.</p>"}, spine=["a.xhtml"]
    )
    assert _texts(_read(path)[1]) == ["In."]


def test_a_part_named_twice_is_read_once_at_its_first_place(tmp_path):
    path = _simple(
        tmp_path,
        {"a.xhtml": "<p>One.</p>", "b.xhtml": "<p>Two.</p>"},
        spine=["a.xhtml", "b.xhtml", "a.xhtml"],
    )
    reader, chunks = _read(path)
    assert _texts(chunks) == ["One.", "Two."]
    assert reader.coverage.skipped == {"duplicate": 1}
    assert reader.part_problems == {}


def test_reading_twice_gives_the_same(tmp_path):
    path = _simple(tmp_path, {"a.xhtml": "<h1>One</h1><div>x</div>"}, spine=["a.xhtml", "gone"])
    reader, first = _read(path)
    seen = reader.coverage.summary(), dict(reader.part_problems)
    assert list(reader.get_raw_chunks()) == first
    assert (reader.coverage.summary(), reader.part_problems) == seen


def test_a_part_beside_the_main_text_is_read_where_it_stands_and_marked(tmp_path):
    path = _simple(
        tmp_path,
        {
            "a.xhtml": "<h1>One</h1>",
            "n.xhtml": "<p>A note.</p>",
            "m.xhtml": "<h1>Answers</h1>",
            "b.xhtml": "<p>Goes on.</p>",
        },
        spine=["a.xhtml", ("n.xhtml", "linear='no'"), ("m.xhtml", "linear='No '"), "b.xhtml"],
    )
    chunks = _read(path)[1]
    assert [(c["text"], c["linear"]) for c in chunks] == [
        ("One", True),
        ("A note.", False),
        ("Answers", False),
        ("Goes on.", True),
    ]
    # The note is no part of chapter One; the part after both is.
    assert "heading" not in chunks[1]
    assert (chunks[3]["heading"], chunks[3]["heading_source"]) == ("One", "before")


# ---------------------------------------------------------------------------
# Parts that are not read
# ---------------------------------------------------------------------------


def test_a_missing_chapter_is_named(tmp_path, caplog):
    path = _simple(
        tmp_path,
        {"ch6.xhtml": "<p>Six.</p>", "ch8.xhtml": "<p>Eight.</p>"},
        spine=["ch6.xhtml", "c7", "ch8.xhtml"],
        items=[("c7", "ch7.xhtml")],
    )
    with caplog.at_level(logging.WARNING):
        reader, chunks = _read(path)
    assert _texts(chunks) == ["Six.", "Eight."]
    assert [c["spine_index"] for c in chunks] == [0, 2]
    assert reader.coverage.summary() == "2 read, 0 empty, 1 skipped (1 missing) of 3 part(s)"
    assert reader.part_problems == {"ch7.xhtml": "missing"}
    assert "1 of the 3 parts of its reading order cannot be read: 'ch7.xhtml' (missing)" in caplog.text


def test_a_spine_entry_the_manifest_does_not_know_is_missing(tmp_path):
    path = _simple(tmp_path, {"a.xhtml": "<p>One.</p>"}, spine=["a.xhtml", "ghost"])
    assert _read(path)[0].part_problems == {"ghost": "missing"}


def test_messages_name_the_first_parts_and_count_the_rest():
    assert _list_names(["a", "b"]) == "'a', 'b'"
    assert _list_names(map(str, range(12))).endswith("'8', '9' and 2 more")
    assert len(_list_names(["x" * 10_000])) < 300


@pytest.mark.parametrize(
    ("href", "reason"),
    [
        ("../../secret.xhtml", "unsafe-path"),
        ("%2e%2e/%2e%2e/secret.xhtml", "unsafe-path"),
        ("https://example.org/a.xhtml", "remote"),
        ("//example.org/a.xhtml", "remote"),
        ("data:text/html,x", "remote"),
        ("/../../secret.xhtml", "missing"),
        ("", "missing"),
    ],
)
def test_a_path_never_leaves_the_book(tmp_path, href, reason):
    (tmp_path / "secret.xhtml").write_text("<p>Secret.</p>", encoding="utf-8")
    path = _simple(
        tmp_path, {"a.xhtml": "<p>One.</p>"}, spine=["a.xhtml", "x"], items=[("x", href)]
    )
    reader, chunks = _read(path)
    assert _texts(chunks) == ["One."]
    assert reader.coverage.skipped == {reason: 1}


@pytest.mark.parametrize(
    ("href", "stored"),
    [
        ("my%20chapter.xhtml", "my chapter.xhtml"),
        ("my chapter.xhtml", "my chapter.xhtml"),
        ("100%.xhtml", "100%.xhtml"),
        ("a%20b.xhtml", "a%20b.xhtml"),
        ("text/../c.xhtml", "c.xhtml"),
        ("../c.xhtml", "/c.xhtml"),
        ("/top.xhtml", "/top.xhtml"),
        ("c.xhtml#part", "c.xhtml"),
        ("%C3%A9t%C3%A9.xhtml", "\u00e9t\u00e9.xhtml"),
    ],
)
def test_a_path_is_read_as_the_url_it_is(tmp_path, href, stored):
    path = _write(
        tmp_path / "book.epub",
        {stored: _xhtml("<p>Found.</p>"), "content.opf": _opf([("x", href)], ["x"])},
    )
    reader, chunks = _read(path)
    assert _texts(chunks) == ["Found."], reader.part_problems


def test_a_picture_in_the_spine_gives_way_to_its_fallback(tmp_path):
    svg = "image/svg+xml"
    path = _simple(
        tmp_path,
        {"alt.xhtml": "<p>In words.</p>"},
        spine=["p1", "p2", "p3", "p4"],
        items=[
            ("p1", "1.svg", svg, "fallback='p1b'"),
            ("p1b", "1.png", "image/png", "fallback='alt.xhtml'"),
            ("p2", "2.svg", svg),
            ("p3", "3.svg", svg, "fallback='p3'"),
            ("p4", "4.svg", svg, "fallback='ghost'"),
        ],
        files={name: "<svg/>" for name in ("1.svg", "1.png", "2.svg", "3.svg", "4.svg")},
    )
    reader, chunks = _read(path)
    assert _texts(chunks) == ["In words."]
    assert reader.coverage.skipped == {"unsupported": 3}


def test_a_long_chain_of_fallbacks_is_followed_once(tmp_path):
    png = "image/png"
    items = [(f"i{i}", "a.png", png, f"fallback='i{i + 1}'") for i in range(3_000)]
    items += [("i3000", "a.xhtml")]
    path = _simple(
        tmp_path, {}, spine=[f"i{i}" for i in range(3_001)], items=items,
        files={"a.png": "x", "a.xhtml": _xhtml("<p>One.</p>")},
    )
    reader, chunks = _read(path)
    assert _texts(chunks) == ["One."]
    assert reader.coverage.skipped == {"duplicate": 3_000}


def test_a_page_with_a_wrong_media_type_is_a_page(tmp_path):
    path = _simple(
        tmp_path, {}, spine=["a"], items=[("a", "a.html", "text/plain")],
        files={"a.html": _xhtml("<p>One.</p>")},
    )
    assert _texts(_read(path)[1]) == ["One."]


def test_a_book_of_pictures_says_that_no_page_has_text(tmp_path, caplog):
    pages = {f"{i}.xhtml": "<img src='p.jpg'/>" for i in range(40)}
    path = _simple(
        tmp_path, pages, metadata="<meta property='rendition:layout'>pre-paginated</meta>"
    )
    with caplog.at_level(logging.WARNING):
        reader, chunks = _read(path)
    assert chunks == []
    assert reader.coverage.summary() == "0 read, 40 empty of 40 part(s)"
    assert "0 of its 40 parts have text" in caplog.text
    assert "its layout is fixed" in caplog.text


def test_text_outside_the_elements_that_are_read_is_told(tmp_path, caplog):
    path = _simple(
        tmp_path,
        {
            "whole.xhtml": "<!-- note --><h1>One</h1> \n <p>Two <b>three</b></p><hr/>",
            "before.xhtml": "<div>Lost.</div><p>Two.</p>",
            "after.xhtml": "<p>Two.</p><table><tr><th>Lost.</th></tr></table>",
            "only.xhtml": "<div>Lost.</div>",
        },
    )
    with caplog.at_level(logging.WARNING):
        reader, _ = _read(path)
    assert reader.part_problems == {
        f"OEBPS/{name}.xhtml": "text-left-out" for name in ("before", "after", "only")
    }
    assert reader.coverage.summary() == "3 read, 1 empty of 4 part(s)"
    assert "3 part(s) hold text outside the elements" in caplog.text


def test_elements_the_caller_names_are_read_without_that_message(tmp_path):
    path = _simple(tmp_path, {"a.xhtml": "<div>Kept.</div><p>Not asked for.</p>"})
    reader, chunks = _read(path, extract_tags=["div"])
    assert _texts(chunks) == ["Kept."]
    assert reader.part_problems == {}


# ---------------------------------------------------------------------------
# Chapter titles
# ---------------------------------------------------------------------------


def _headings(chunks: list[dict]) -> list[tuple]:
    return [(c["text"], c.get("heading_path"), c.get("heading_source")) for c in chunks]


def test_titles_come_from_the_navigation_page_of_epub_3(tmp_path):
    nav = _nav(
        "<li><span>Part I</span><ol>"
        "<li><a href='a.xhtml'>The <i>first</i>\n chapter</a></li>"
        "<li><p><a href='b.xhtml'>The second</a></p></li></ol></li>"
        "<li><a href='c.xhtml'>Afterword</a></li><li><a href='gone.xhtml'>Gone</a></li>"
    )
    path = _simple(
        tmp_path,
        {"a.xhtml": "<h2>I</h2>", "b.xhtml": "<p>It rose.</p>", "c.xhtml": "<p>End.</p>"},
        items=[_NAV_ITEM],
        files={"nav.xhtml": nav},
    )
    chunks = _read(path)[1]
    assert _headings(chunks) == [
        ("I", ["Part I", "The first chapter"], "contents"),
        ("It rose.", ["Part I", "The second"], "contents"),
        ("End.", ["Afterword"], "contents"),
    ]
    assert [(c["heading"], c["heading_level"]) for c in chunks] == [
        ("The first chapter", 2),
        ("The second", 2),
        ("Afterword", 1),
    ]


_NCX = (
    "<?xml version='1.0'?><!DOCTYPE ncx PUBLIC '-//NISO//DTD ncx 2005-1//EN'"
    " 'http://www.daisy.org/z3986/2005/ncx-2005-1.dtd'>"
    "<ncx xmlns='http://www.daisy.org/z3986/2005/ncx/' version='2005-1'>"
    "<docTitle><text>The Book</text></docTitle><navMap>"
    "<navPoint id='1' playOrder='1'><navLabel><text>Part I</text></navLabel>"
    "<content src='a.xhtml'/>"
    "<navPoint id='2' playOrder='2'><navLabel><text>Second &amp; last</text></navLabel>"
    "<content src='b.xhtml#start'/></navPoint></navPoint></navMap></ncx>"
)
_NCX_ITEM = ("ncx", "toc.ncx", "application/x-dtbncx+xml")


def test_titles_come_from_the_ncx_of_epub_2(tmp_path):
    path = _simple(
        tmp_path,
        {"a.xhtml": "<p>One.</p>", "b.xhtml": "<h1 id='start'>Two.</h1>"},
        items=[_NCX_ITEM],
        files={"toc.ncx": _NCX},
        toc="toc='ncx'",
    )
    assert _headings(_read(path)[1]) == [
        ("One.", ["Part I"], "contents"),
        ("Two.", ["Part I", "Second & last"], "contents"),
    ]


def test_the_navigation_page_wins_over_the_ncx_and_an_empty_one_does_not(tmp_path):
    bodies = {"a.xhtml": "<p>One.</p>"}
    for entries, expected in (("<li><a href='a.xhtml'>New</a></li>", "New"), ("", "Part I")):
        path = _simple(
            tmp_path, bodies, items=[_NCX_ITEM, _NAV_ITEM],
            files={"toc.ncx": _NCX, "nav.xhtml": _nav(entries)},
        )
        assert _read(path)[1][0]["heading"] == expected


def test_an_unreadable_table_of_contents_is_told_and_the_headings_are_used(tmp_path, caplog):
    path = _simple(
        tmp_path, {"a.xhtml": "<p>Motto.</p><h2>One</h2>"}, items=[_NCX_ITEM],
        files={"toc.ncx": "<ncx><navMap>"},
    )
    with caplog.at_level(logging.WARNING):
        chunks = _read(path)[1]
    assert _headings(chunks) == [
        ("Motto.", ["One"], "heading"),
        ("One", ["One"], "heading"),
    ]
    assert chunks[0]["heading_level"] == 2
    assert "table of contents 'toc.ncx' is not used" in caplog.text


def test_several_chapters_in_one_part_each_keep_their_title(tmp_path):
    nav = _nav(
        "<li><a href='1.xhtml#c1'>One</a></li><li><a href='1.xhtml#c2'>Two</a></li>"
        "<li><a href='2.xhtml#c3'>Three</a></li>"
    )
    path = _simple(
        tmp_path,
        {
            "1.xhtml": "<p>Front.</p><h2><a id='c1'></a>I</h2><p>a</p>"
            "<p><a id='other' name='c2'></a></p><h2>II</h2><p>b</p>",
            "2.xhtml": "<p>b goes on</p><div id='c3'><h2>III</h2><p>c</p></div>",
        },
        items=[_NAV_ITEM],
        files={"nav.xhtml": nav},
    )
    chunks = _read(path)[1]
    assert [(c["text"], c.get("heading"), c.get("heading_source")) for c in chunks] == [
        ("Front.", None, None),
        ("I", "One", "contents"),
        ("a", "One", "contents"),
        ("II", "Two", "contents"),
        ("b", "Two", "contents"),
        ("b goes on", "Two", "before"),
        ("III", "Three", "contents"),
        ("c", "Three", "contents"),
    ]


def test_an_entry_whose_anchor_is_not_there_names_the_part(tmp_path):
    path = _simple(
        tmp_path, {"a.xhtml": "<p>x</p><h1>I</h1>"}, items=[_NAV_ITEM],
        files={"nav.xhtml": _nav("<li><a href='a.xhtml#gone'>One</a></li>")},
    )
    assert [c["heading"] for c in _read(path)[1]] == ["One", "One"]


def test_a_part_the_contents_do_not_name(tmp_path):
    path = _simple(
        tmp_path,
        {
            "a.xhtml": "<p>One.</p>",
            "a2.xhtml": "<h1><img src='x'/></h1><p>Goes on.</p>",
            "b.xhtml": "<p>Notes to it.</p><h1>Sources</h1>",
        },
        items=[_NAV_ITEM],
        files={"nav.xhtml": _nav("<li><a href='a.xhtml'>One</a></li>")},
    )
    assert _headings(_read(path)[1]) == [
        ("One.", ["One"], "contents"),
        ("Goes on.", ["One"], "before"),
        ("Notes to it.", ["Sources"], "heading"),
        ("Sources", ["Sources"], "heading"),
    ]


def test_deep_and_long_titles_are_cut(tmp_path):
    deep = "".join(f"<li><span>{i}</span><ol>" for i in range(200))
    nav = _nav(f"{deep}<li><a href='a.xhtml'>x</a></li>")
    path = _simple(
        tmp_path, {"a.xhtml": "<p>One.</p>"}, items=[_NAV_ITEM], files={"nav.xhtml": nav}
    )
    assert _read(path)[1][0]["heading_path"] == [str(i) for i in range(32)]
    path = _simple(tmp_path, {"a.xhtml": f"<h1>{'y' * 5000}</h1>"})
    chunk = _read(path)[1][0]
    assert (len(chunk["text"]), len(chunk["heading"])) == (5000, _MAX_LABEL_CHARS)


# ---------------------------------------------------------------------------
# What the book says a piece is
# ---------------------------------------------------------------------------


def test_landmarks_and_types_mark_the_cover_the_contents_and_the_index(tmp_path):
    landmarks = (
        "<nav epub:type='landmarks'><ol><li><a epub:type='cover' href='c.xhtml'>x</a></li>"
        "<li><a epub:type='toc' href='a.xhtml#toc'>x</a></li></ol></nav>"
    )
    path = _simple(
        tmp_path,
        {
            "c.xhtml": "<p>Cover.</p>",
            "a.xhtml": "<div epub:type='bodymatter'><section epub:type='Chapter bodymatter'>"
            "<p>Text.</p></section></div><p>Bare.</p>",
            "i.xhtml": "<section role='doc-index'><p>Apple, 7</p></section>",
        },
        items=[_NAV_ITEM],
        spine=["c.xhtml", "nav", "a.xhtml", "i.xhtml"],
        files={"nav.xhtml": _nav("<li><a href='a.xhtml'>One</a></li>", landmarks)},
    )
    found = {c["text"]: c["epub_types"] for c in _read(path)[1]}
    assert found["Cover."] == ["cover"]
    assert found["One"] == ["toc"]
    assert found["Text."] == ["bodymatter", "chapter"]
    assert found["Bare."] == []  # the landmark is a place in the part, not the part
    assert found["Apple, 7"] == ["index"]


def test_the_guide_of_epub_2_marks_parts_too(tmp_path):
    path = _simple(
        tmp_path,
        {"c.xhtml": "<p>Cover.</p>", "n.xhtml": "<p>Note.</p>"},
        extra="<guide><reference type='cover' href='c.xhtml'/>"
        "<reference type='notes' href='n.xhtml'/><reference type='x' href='gone'/></guide>",
    )
    assert [c["epub_types"] for c in _read(path)[1]] == [["cover"], ["notes"]]


def test_footnotes_are_kept_and_marked(tmp_path):
    path = _simple(
        tmp_path,
        {
            "a.xhtml": "<h1>One</h1><p>It rose.</p>"
            "<aside epub:type='footnote'><p>In May.</p></aside>"
            "<p role='doc-footnote'>In June.</p>"
            "<section epub:type='endnotes'><h2>Notes</h2><ol><li>In July.</li></ol></section>"
            "<p>After.</p>"
        },
    )
    kinds = {c["text"]: c["section_type"] for c in _read(path)[1]}
    note = SectionType.FOOTNOTE.value
    assert kinds == {
        "One": "title",
        "It rose.": "text",
        "In May.": note,
        "In June.": note,
        "Notes": "header",
        "In July.": note,
        "After.": "text",
    }


# ---------------------------------------------------------------------------
# Title and author
# ---------------------------------------------------------------------------


def _fields(tmp_path: Path, metadata: str, **options) -> tuple:
    path = _simple(tmp_path, {"a.xhtml": "<p>It rose by 3 percent in May.</p>"}, metadata=metadata)
    (doc,) = DocumentReader.create(path, **options).get_documents()
    return doc.source_title, doc.source_author, doc.source_type


@pytest.mark.parametrize(
    ("metadata", "title", "author"),
    [
        ("", None, None),
        ("<dc:title>  The\n Book </dc:title><dc:creator>Ana B</dc:creator>", "The Book", "Ana B"),
        ("<dc:creator>Ana B</dc:creator><dc:creator>C D</dc:creator>", None, "Ana B; C D"),
        (
            "<dc:creator opf:role='trl'>T</dc:creator><dc:creator opf:role='aut'>A</dc:creator>",
            None,
            "A",
        ),
        (
            "<dc:creator id='t'>T</dc:creator><meta refines='#t' property='role'>trl</meta>"
            "<dc:creator>A</dc:creator>",
            None,
            "A",
        ),
        ("<dc:creator opf:role='edt'>E</dc:creator>", None, "E"),
        (
            "<dc:title id='s'>A tale</dc:title><dc:title id='m'>Main</dc:title>"
            "<meta refines='#s' property='title-type'>subtitle</meta>"
            "<meta refines='#m' property='title-type'>main</meta>",
            "Main",
            None,
        ),
        (
            "<dc-metadata><dc:Title>Old</dc:Title><dc:Creator>O</dc:Creator></dc-metadata>",
            "Old",
            "O",
        ),
    ],
)
def test_title_and_author_of_the_book(tmp_path, metadata, title, author):
    assert _fields(tmp_path, metadata) == (title, author, SourceType.BOOK)


def test_what_the_caller_states_about_the_source_stands(tmp_path):
    metadata = "<dc:title>The Book</dc:title><dc:creator>Ana</dc:creator>"
    given = {"source_title": "Mine", "source_type": SourceType.RESEARCH}
    assert _fields(tmp_path, metadata, **given) == ("Mine", "Ana", SourceType.RESEARCH)


def test_the_chapter_reaches_the_document(tmp_path):
    path = _simple(tmp_path, {"a.xhtml": "<h1>Prices</h1><p>It rose by 3 percent in May.</p>"})
    (doc,) = DocumentReader.create(path).get_documents()
    assert doc.text == "It rose by 3 percent in May."
    assert doc.metadata["heading_path"] == ["Prices"]
    assert doc.metadata["epub_part"] == "OEBPS/a.xhtml"


# ---------------------------------------------------------------------------
# Locked books
# ---------------------------------------------------------------------------


def _encryption(*names: str, algorithm: str = "http://www.idpf.org/2008/embedding") -> str:
    data = "".join(
        "<enc:EncryptedData xmlns:enc='http://www.w3.org/2001/04/xmlenc#'>"
        f"<enc:EncryptionMethod Algorithm='{algorithm}'/><enc:CipherData>"
        f"<enc:CipherReference URI='{name}'/></enc:CipherData></enc:EncryptedData>"
        for name in names
    )
    return (
        "<encryption xmlns='urn:oasis:names:tc:opendocument:xmlns:container'>"
        f"{data}</encryption>"
    )


def test_a_locked_chapter_refuses_the_book_in_one_sentence(tmp_path):
    path = _simple(
        tmp_path,
        {"a.xhtml": "<p>One.</p>", "my b.xhtml": "<p>Two.</p>"},
        files={"/META-INF/encryption.xml": _encryption("OEBPS/f.otf", "OEBPS/my%20b.xhtml")},
    )
    with pytest.raises(ValueError, match=r"book.epub is locked: 1 of the 2 parts"):
        _read(path)


def test_a_book_with_only_changed_fonts_is_read(tmp_path):
    path = _simple(
        tmp_path,
        {"a.xhtml": "<p>One.</p>"},
        files={
            "f.otf": b"\x00",
            "/META-INF/encryption.xml": _encryption("OEBPS/f.otf", "OEBPS/gone.otf"),
        },
    )
    reader, chunks = _read(path)
    assert _texts(chunks) == ["One."]
    assert reader.part_problems == {}


def test_an_unreadable_list_of_locked_parts_refuses_the_book(tmp_path):
    path = _simple(
        tmp_path, {"a.xhtml": "<p>One.</p>"}, files={"/META-INF/encryption.xml": "<enc"}
    )
    with pytest.raises(ValueError, match=r"'META-INF/encryption.xml' is not readable XML"):
        _read(path)


# ---------------------------------------------------------------------------
# Damaged files, and files that are no book
# ---------------------------------------------------------------------------


def _bare(path: Path, files: dict) -> Path:
    with zipfile.ZipFile(path, "w") as book:
        for name, content in files.items():
            book.writestr(name, content)
    return path


_ONE = {"a.xhtml": _xhtml("<p>One.</p>")}


@pytest.mark.parametrize(
    "files",
    [
        {"mimetype": "text/plain", "META-INF/container.xml": _container("x/The Book.xml"),
         "x/The Book.xml": _opf([("a", "../a.xhtml")], ["a"]), **_ONE},
        {"META-INF/container.xml": _container("book.opf", "text/xml"),
         "book.opf": _opf([("a", "a.xhtml")], ["a"]), **_ONE},
        {"Book.OPF": _opf([("a", "a.xhtml")], ["a"]), **_ONE},
    ],
    ids=["wrong-mimetype-other-name", "wrong-media-type", "no-container-one-package"],
)
def test_an_untidy_book_is_still_a_book(tmp_path, files):
    assert _texts(_read(_bare(tmp_path / "b.epub", files))[1]) == ["One."]


def test_the_first_package_file_is_the_book(tmp_path):
    other = "<rootfile full-path='book.pdf' media-type='application/pdf'/>"
    container = _container("one.opf").replace(
        "<rootfiles>", f"<rootfiles>{other}"
    ).replace("</rootfiles>", "<rootfile full-path='two.opf'"
              " media-type='application/oebps-package+xml'/></rootfiles>")
    files = {"META-INF/container.xml": container, "book.pdf": "x", **_ONE,
             "one.opf": _opf([("a", "a.xhtml")], ["a"]), "two.opf": _opf([("b", "b")], ["b"])}
    assert _texts(_read(_bare(tmp_path / "b.epub", files))[1]) == ["One."]


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({"a.txt": "x"}, "it has no META-INF/container.xml"),
        ({"1.opf": "<a/>", "2.opf": "<a/>"}, "it has no META-INF/container.xml"),
        ({"META-INF/container.xml": _container("gone.opf")}, "'gone.opf', which is not in the book"),
        ({"META-INF/container.xml": _container("../x.opf")}, "'../x.opf', which is not in the book"),
        ({"META-INF/container.xml": "<container/>"}, "'', which is not in the book"),
        ({"b.opf": "<package>"}, "'b.opf' is not readable XML"),
        ({"b.opf": "<package/>"}, "names no reading order"),
        ({"b.opf": _opf([("a", "a.xhtml")], [])}, "names no reading order"),
        (
            {"b.opf": "<!DOCTYPE p [<!ENTITY e 'x'>]><package>&e;</package>"},
            "'b.opf' is not readable XML",
        ),
        (
            {"b.opf": b"<?xml version='1.0' encoding='shift_jis'?><package/>"},
            "'b.opf' is not readable XML",
        ),
    ],
)
def test_a_file_that_is_no_book_is_refused_with_the_reason(tmp_path, files, message):
    with pytest.raises(ValueError) as caught:
        _read(_bare(tmp_path / "b.epub", files))
    assert message in str(caught.value)
    assert str(caught.value).startswith("EPUBReader: b.epub")


@pytest.mark.parametrize("content", [b"", b"no zip", b"PK\x03\x04" + b"\x00" * 60])
def test_a_file_that_is_no_zip_is_refused(tmp_path, content):
    path = tmp_path / "b.epub"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=r"b\.epub"):
        _read(path)


def test_a_damaged_list_of_files_is_refused(tmp_path):
    path = _bare(tmp_path / "b.epub", {"b.opf": _opf([("a", "a.xhtml")], ["a"]), **_ONE})
    data = bytearray(path.read_bytes())
    at = data.rindex(b"PK\x05\x06")
    data[at + 12 : at + 16] = b"\xff\xff\xff\x00"  # the size of the list
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match=r"b\.epub is not an EPUB book, or it is damaged"):
        _read(path)


def test_a_list_of_files_that_lost_a_chapter_is_refused(tmp_path):
    items = [("a", "a.xhtml"), ("z", "z.xhtml")]
    files = {"b.opf": _opf(items, ["a", "z"]), **_ONE, "z.xhtml": _xhtml("<p>Two.</p>")}
    path = _bare(tmp_path / "b.epub", files)
    assert _texts(_read(path)[1]) == ["One.", "Two."]
    data = bytearray(path.read_bytes())
    last = data.rindex(b"PK\x01\x02")
    before = data.rindex(b"PK\x01\x02", 0, last)
    # The comment of the entry before the last one takes the last one.
    data[before + 32 : before + 34] = (data.rindex(b"PK\x05\x06") - last).to_bytes(2, "little")
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match=r"^EPUBReader: 'b\.epub' is damaged: its end states"):
        _read(path)


def test_a_damaged_chapter_is_an_error_not_a_gap(tmp_path):
    path = tmp_path / "b.epub"
    files = {"b.opf": _opf([("a", "a.xhtml")], ["a"]), **_ONE}
    data = _bare(path, files).read_bytes()
    assert data.count(b"<p>One.</p>") == 1
    path.write_bytes(data.replace(b"<p>One.</p>", b"<p>Oni.</p>"))
    with pytest.raises(ValueError, match=r"b.epub is damaged: its part 'a.xhtml'"):
        _read(path)


def test_a_damaged_part_of_any_compression_is_an_error(tmp_path):
    pytest.importorskip("lzma")
    path = tmp_path / "b.epub"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_LZMA) as book:
        book.writestr("b.opf", _opf([("a", "a.xhtml")], ["a"]))
        book.writestr("a.xhtml", _xhtml("<p>One.</p>" * 50))
    data = bytearray(path.read_bytes())
    at = data.index(b"a.xhtml") + len("a.xhtml")
    data[at + 30 : at + 60] = b"\xff" * 30
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match=r"b.epub is damaged: its part 'a.xhtml'"):
        _read(path)


def test_a_part_with_a_password_is_an_error(tmp_path):
    path = _bare(tmp_path / "b.epub", {**_ONE, "b.opf": _opf([("a", "a.xhtml")], ["a"])})
    data = bytearray(path.read_bytes())
    at = data.index(b"PK\x01\x02")
    data[at + 8] |= 1  # the flag of an encrypted file, in the archive's list
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match=r"its part 'a.xhtml' cannot be opened \(.*encrypted"):
        _read(path)


@pytest.mark.parametrize(
    ("codec", "stated"), [("cp1251", "windows-1251"), ("utf-16", "utf-16"), ("utf-8", "bogus")]
)
def test_the_encoding_a_part_states_is_used(tmp_path, codec, stated):
    text = "\u041f\u0440\u0438\u0432\u0435\u0442"
    page = f"<?xml version='1.0' encoding='{stated}'?><html><p>{text}</p></html>"
    path = _simple(
        tmp_path, {}, spine=["a"], items=[("a", "a.xhtml")],
        files={"a.xhtml": page.encode(codec)},
    )
    assert _texts(_read(path)[1]) == [text]


@pytest.mark.parametrize("start", ["", "\ufeff", "\n "])
def test_a_talking_book_page_is_read_without_advice_from_the_parser(tmp_path, start):
    page = f"{start}<?xml version='1.0'?><dtbook><h1>One</h1></dtbook>"
    path = _simple(
        tmp_path, {}, spine=["a"], items=[("a", "a.xml", "application/x-dtbook+xml")],
        files={"a.xml": page},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reader, chunks = _read(path)
    assert _texts(chunks) == ["One"]
    assert reader.part_problems == {}


# ---------------------------------------------------------------------------
# Limits, other readers, and the optional package
# ---------------------------------------------------------------------------


def test_the_limits_of_archives_hold(tmp_path):
    path = _simple(tmp_path, {"a.xhtml": "<p>One.</p>", "b.xhtml": f"<p>{'x' * 9000}</p>"})
    with pytest.raises(ValueError, match=r"holds 5 files, more than max_files=4"):
        _read(path, max_files=4)
    reader = DocumentReader.create(path, max_total_bytes=5000)
    with pytest.raises(ArchiveBudgetError, match=r"max_total_bytes=5,000"):
        list(reader.get_raw_chunks())
    assert reader.coverage.skipped == {"over-budget": 1}
    reader = DocumentReader.create(path, max_total_bytes=5000, on_text_limit="truncate")
    assert _texts(reader.get_raw_chunks()) == ["One."]


def test_markup_counts_against_the_limit(tmp_path):
    path = _simple(tmp_path, {"a.xhtml": f"<p>{'<i></i>' * 25_000}x</p>"})
    with pytest.raises(ArchiveBudgetError, match=r"more than 43,690 signs of markup"):
        _read(path)
    assert _texts(_read(path, max_text_chars_per_byte=None)[1]) == ["x"]


def test_a_book_of_tables_is_within_the_limit_on_markup(tmp_path):
    number = random.Random(1).randrange
    rows = "".join(
        "<tr>" + "".join(f"<td>{number(1000)}</td>" for _ in range(12)) + "</tr>"
        for _ in range(4_000)
    )
    path = _simple(tmp_path, {"a.xhtml": f"<table>{rows}</table>"})
    assert len(_read(path)[1]) == 48_000


def test_a_book_in_an_archive_is_read(tmp_path):
    book = _simple(
        tmp_path, {"b.xhtml": "<p>One.</p>", "a.xhtml": "<p>Two.</p>"},
        spine=["b.xhtml", "a.xhtml", "gone"],
    )
    path = tmp_path / "shelf.zip"
    with zipfile.ZipFile(path, "w") as shelf:
        shelf.write(book, "novels/book.epub")
    reader = DocumentReader.create(path)
    chunks = list(reader.get_raw_chunks())
    assert _texts(chunks) == ["One.", "Two."]
    assert chunks[0]["input_path"] == "shelf.zip/novels/book.epub/OEBPS/b.xhtml"
    assert reader.coverage.skipped == {"missing": 1}


def test_a_book_in_an_archive_keeps_its_own_limit_and_that_of_the_archive(tmp_path):
    long = "x" * 3000
    book = _simple(tmp_path, {"a.xhtml": f"<p>{long}</p>", "b.xhtml": f"<p>{long}</p>"})
    path = tmp_path / "shelf.zip"
    with zipfile.ZipFile(path, "w") as shelf:
        shelf.write(book, "book.epub")
    own = DocumentReader.create(path, reader_kwargs={".epub": {"max_total_bytes": 5000}})
    with pytest.raises(ArchiveBudgetError, match=r"max_total_bytes=5,000"):
        list(own.get_raw_chunks())
    around = book.stat().st_size + 5000
    shared = DocumentReader.create(path, max_total_bytes=around)
    with pytest.raises(ArchiveBudgetError, match=rf"max_total_bytes={around:,}"):
        list(shared.get_raw_chunks())
    assert len(list(DocumentReader.create(path).get_raw_chunks())) == 2


def test_describe_adds_to_a_chunk_and_nothing_changes_without_it():
    from bs4 import BeautifulSoup

    html = "<h1>One</h1><p></p><p>Two</p>"
    plain = list(_html_chunks(html, None, BeautifulSoup))
    seen = []

    def describe(element):
        seen.append(element.name)
        return {"section_type": "x", "more": 1}

    told = list(_html_chunks(html, None, BeautifulSoup, describe))
    assert seen == ["h1", "p"]
    assert told == [{**chunk, "section_type": "x", "more": 1} for chunk in plain]


def test_without_beautifulsoup_one_sentence_says_what_to_install(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "bs4", None)
    path = _simple(tmp_path, {"a.xhtml": "<p>One.</p>"})
    with pytest.raises(ImportError, match=r"required for EPUBReader.*\s+pip install"):
        _read(path)
