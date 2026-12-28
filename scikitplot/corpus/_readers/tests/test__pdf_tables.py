# scikitplot/corpus/_readers/tests/test__pdf_tables.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
PDFReader gives the tables of a page as chunks of their own (``tables="lines"``).

Every page is written here as a content stream, so the answer is known to the
letter. :func:`_read` checks two things for each of them: that no character is
lost or doubled, and that a second read gives the same chunks.

Run with::

    pytest scikitplot/corpus/_readers/tests/test__pdf_tables.py -v
"""

from __future__ import annotations

import logging
import time
from collections import Counter

import pytest

pytest.importorskip("pdfminer.high_level")

from .. import _pdf, _pdf_tables  # noqa: E402
from .._pdf import PDFReader  # noqa: E402

ROWS = [["Region", "Units", "Price"], ["North", "120", "3.50"], ["South", "95", "4.10"]]

#: F1, F2 (bold), and F3, which states a descent of 2.5 times its size as Cambria does.
FONTS = [
    b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    b"<< /Type /Font /Subtype /TrueType /BaseFont /Tall /FirstChar 32 /LastChar 126 /Widths [%s]"
    b" /Encoding /WinAnsiEncoding /FontDescriptor << /Type /FontDescriptor /FontName /Tall /Flags 32"
    b" /FontBBox [0 -2463 1000 3000] /Ascent 950 /Descent -2463 /CapHeight 700 /ItalicAngle 0 /StemV 80 >> >>"
    % b" ".join([b"500"] * 95),
]


# -- writing a PDF file -----------------------------------------------------


def _pdf_file(path, *streams, rotate=0, forms=()):
    """Write a PDF file with one page for each content stream; its fonts are in ``FONTS``."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", *FONTS]

    def add(head, stream):
        # An older pdfminer.six drops the last word of a stream without a line break.
        data = stream.encode("latin-1") + b"\n"
        head = head + b" /Length %d >>\nstream\n" % len(data)
        objects.append(head + data + b"\nendstream")
        return b"%d 0 R" % len(objects)

    fonts = b"/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >>"
    shown = [
        b"/X%d %s" % (n, add(b"<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] " + fonts + b" >>", form))
        for n, form in enumerate(forms)
    ]
    kids = []
    for stream in streams:
        content = add(b"<<", stream)
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate %d" % rotate
            + b" /Contents " + content + b" " + fonts
            + b" /XObject << " + b" ".join(shown) + b" >> >> >>"
        )
        kids.append(b"%d 0 R" % len(objects))
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(kids), len(kids))
    out, places = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        places.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    size, start = len(objects) + 1, len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % size
    out += b"".join(b"%010d 00000 n \n" % place for place in places)
    out += b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (size, start)
    path.write_bytes(out)
    return path


def _line(x0, y0, x1, y1):
    return f"{x0} {y0} m {x1} {y1} l S"


def _box(x0, y0, x1, y1, how="S"):
    return f"{x0} {y0} {x1 - x0} {y1 - y0} re {how}"


def _say(x, y, text, size=10, turn=0, font=1):
    a, b = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}[turn]
    text = text.replace("\\", "\\\\").replace("(", r"\(").replace(")", r"\)")
    return f"BT /F{font} {size} Tf {a} {b} {-b} {a} {x} {y} Tm ({text}) Tj ET"


# How the lines of a grid are drawn: from its columns *xs* and its rows *ys*.


def _long_lines(xs, ys):
    return [_line(xs[0], y, xs[-1], y) for y in ys] + [
        _line(x, ys[0], x, ys[-1]) for x in xs
    ]


def _boxes(xs, ys):
    return [
        _box(x0, y1, x1, y0) for y0, y1 in zip(ys, ys[1:]) for x0, x1 in zip(xs, xs[1:])
    ]


def _thin_areas(xs, ys):
    return [_box(xs[0], y - 0.4, xs[-1], y + 0.4, "f") for y in ys] + [
        _box(x - 0.4, ys[-1], x + 0.4, ys[0], "f") for x in xs
    ]


def _dots(xs, ys):
    level = [(x, y) for y in ys for x in range(xs[0], xs[-1] + 1, 2)]
    upright = [(x, y) for x in xs for y in range(ys[-1], ys[0] + 1, 2)]
    return [_box(x, y, x + 0.5, y + 0.5, "f") for x, y in level + upright]


def _round_dots(xs, ys):
    """Lines of small circles, each of four curves."""
    level = [(x, y) for y in ys for x in range(xs[0], xs[-1] + 1, 3)]
    upright = [(x, y) for x in xs for y in range(ys[-1], ys[0] + 1, 3)]
    return [
        f"{x - 1} {y} m {x - 1} {y + 0.5} {x - 0.5} {y + 1} {x} {y + 1} c"
        f" {x + 0.5} {y + 1} {x + 1} {y + 0.5} {x + 1} {y} c"
        f" {x + 1} {y - 0.5} {x + 0.5} {y - 1} {x} {y - 1} c"
        f" {x - 0.5} {y - 1} {x - 1} {y - 0.5} {x - 1} {y} c h f"
        for x, y in level + upright
    ]


def _shaded_cells(xs, ys):
    return [
        ".9 g",
        *(
            _box(x0 + 0.5, y1 + 0.5, x1 - 0.5, y0 - 0.5, "f")
            for y0, y1 in zip(ys, ys[1:])
            for x0, x1 in zip(xs, xs[1:])
        ),
        "0 g",
    ]


def _lines_with_gaps(xs, ys):
    return [
        _line(x0 + 4, y, x1 - 4, y) for y in ys[1:-1] for x0, x1 in zip(xs, xs[1:])
    ] + [_line(xs[0], y, xs[-1], y) for y in (ys[0], ys[-1])] + [
        _line(x, ys[0], x, ys[-1]) for x in xs
    ]


def _small_gaps(xs, ys):
    return [
        _line(x0 + 2, y, x1 - 2, y) for y in ys for x0, x1 in zip(xs, xs[1:])
    ] + [_line(x, y0 - 2, x, y1 + 2) for x in xs for y0, y1 in zip(ys, ys[1:])]


def _slanted_ends(xs, ys):
    """Each side of a cell as a border of a web page: a thin shape with cut corners."""
    level = [
        f"{x0 - 1} {y - 1} m {x1 + 1} {y - 1} l {x1 - 1} {y + 1} l {x0 + 1} {y + 1} l h f"
        for y in ys
        for x0, x1 in zip(xs, xs[1:])
    ]
    return level + [
        f"{x - 1} {y1 - 1} m {x - 1} {y0 + 1} l {x + 1} {y0 - 1} l {x + 1} {y1 + 1} l h f"
        for x in xs
        for y0, y1 in zip(ys, ys[1:])
    ]


def _inner_lines(xs, ys):
    return [_line(xs[0], y, xs[-1], y) for y in ys[1:-1]] + [
        _line(x, ys[0], x, ys[-1]) for x in xs[1:-1]
    ]


def _open_sides(xs, ys):
    return [_line(xs[0], y, xs[-1], y) for y in ys] + [
        _line(x, ys[0], x, ys[-1]) for x in xs[1:-1]
    ]


def _no_row_lines(xs, ys):
    return [_line(xs[0], y, xs[-1], y) for y in (ys[0], ys[1], ys[-1])] + [
        _line(x, ys[0], x, ys[-1]) for x in xs
    ]


def _column_lines(xs, ys):
    return [_line(xs[0], y, xs[-1], y) for y in (ys[0], ys[-1])] + [
        _line(x, ys[0], x, ys[-1]) for x in xs
    ]


def _shaded_header(xs, ys):
    header = [_box(x0, ys[1], x1, ys[0], "f") for x0, x1 in zip(xs, xs[1:])]
    return [".8 g", *header, "0 g"] + [_line(xs[0], y, xs[-1], y) for y in ys[1:]]


def _table(rows, x=50, top=700, width=100, height=20, draw=_long_lines, order=None):
    """Return a table as a content stream; a line break in a cell starts a line."""
    xs = [x + n * width for n in range(len(rows[0]) + 1)]
    ys = [top - n * height for n in range(len(rows) + 1)]
    words = [
        (r, c, _say(xs[c] + 5, ys[r] - 14 - 9 * n, line, size=9))
        for r, row in enumerate(rows)
        for c, cell in enumerate(row)
        for n, line in enumerate(cell.split("\n"))
        if line
    ]
    if order:
        words.sort(key=order)
    return "\n".join([*draw(xs, ys), *(word for _, _, word in words)])


def _merged(rows, x=50, top=700, width=100, bold=lambda row, column: False):
    """
    Return a table with merged cells; *bold* says which cells have bold letters.

    ``None`` joins the cell on its left, ``...`` the one above.
    """
    lines = [max(cell.count("\n") + 1 for cell in row if isinstance(cell, str)) for row in rows]
    ys = [top - sum(9 * n + 9 for n in lines[:r]) for r in range(len(rows) + 1)]
    xs = [x + n * width for n in range(len(rows[0]) + 1)]
    out = []
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if isinstance(cell, str):
                last = next((k for k in range(c + 1, len(row)) if row[k] is not None), len(row))
                below = next((k for k in range(r + 1, len(rows)) if rows[k][c] is not ...), len(rows))
                out.append(_box(xs[c], ys[below], xs[last], ys[r]))
                out += [
                    _say(xs[c] + 5, ys[r] - 11 - 9 * n, line, size=9, font=1 + bold(r, c))
                    for n, line in enumerate(cell.split("\n"))
                    if line
                ]
    return "\n".join(out)


# -- reading it -------------------------------------------------------------


def _characters(chunks, without=()):
    """Count the characters of *chunks*; a header from an earlier page is not on it."""
    count = Counter("".join("".join(chunk["text"].split()) for chunk in chunks))
    for header in without:
        count -= Counter("".join(header.split()))
    return count


def _read(path, carried=(), **options):
    """Read *path*, and check that nothing is lost, doubled or left to chance."""
    options.setdefault("tables", "lines")
    chunks = list(PDFReader(input_path=path, **options).get_raw_chunks())
    assert chunks == list(PDFReader(input_path=path, **options).get_raw_chunks())
    plain = list(PDFReader(input_path=path).get_raw_chunks())
    assert _characters(chunks, carried) == _characters(plain)
    return chunks


def _tables(chunks):
    """Return the tables of *chunks* as rows of cells."""
    return [
        [line.split("\t") for line in chunk["text"].split("\n")]
        for chunk in chunks
        if chunk["section_type"] == "table"
    ]


def _texts(chunks):
    return [chunk["text"] for chunk in chunks if chunk["section_type"] == "text"]


@pytest.fixture
def page(tmp_path):
    """Return a function that writes content streams as pages and reads them."""

    def read(*streams, rotate=0, forms=(), **options):
        path = _pdf_file(tmp_path / "a.pdf", *streams, rotate=rotate, forms=forms)
        return _read(path, **options)

    return read


@pytest.fixture
def refused(page, caplog):
    """Return a function that gives why the grids of a page are no tables."""

    def read(stream, **options):
        with caplog.at_level(logging.DEBUG, logger=_pdf.logger.name):
            caplog.clear()
            chunks = page(stream, **options)
        assert _tables(chunks) == []
        return {
            record.getMessage().split("read as one: ")[1].rstrip(".")
            for record in caplog.records
            if "read as one: " in record.getMessage()
        }

    return read


class TestOneTable:
    def test_it_is_a_chunk_with_a_header_rows_and_places(self, page):
        stream = "\n".join([_say(50, 730, "Before."), _table(ROWS), _say(50, 600, "After.")])
        text, table = page(stream)
        assert text["text"] == "Before.\nAfter."
        assert (text["section_type"], text["page_number"]) == ("text", 0)
        assert table == {
            "text": "Region\tUnits\tPrice\nNorth\t120\t3.50\nSouth\t95\t4.10",
            "section_type": "table",
            "header": "Region\tUnits\tPrice",
            "row_start": 2,
            "row_end": 3,
            "page_number": 0,
            "table_index": 0,
            "bbox": (50, 640, 350, 700),
            "row_bounds": [[660, 680], [640, 660]],
            "column_bounds": [[50, 150], [150, 250], [250, 350]],
        }

    def test_without_the_option_nothing_changes(self, tmp_path):
        path = _pdf_file(tmp_path / "a.pdf", _table(ROWS))
        (chunk,) = PDFReader(input_path=path).get_raw_chunks()
        assert chunk["section_type"] == "text"
        assert set(chunk) == {"text", "raw_text", "section_type", "page_number"}
        assert "120" in chunk["text"].split("\n")

    def test_a_page_that_is_only_a_table_gives_no_empty_text(self, page):
        chunks = page(_table(ROWS))
        assert [chunk["section_type"] for chunk in chunks] == ["table"]

    def test_the_document_carries_the_place_and_the_rows(self, tmp_path):
        path = _pdf_file(tmp_path / "a.pdf", _table(ROWS))
        (doc,) = PDFReader(input_path=path, tables="lines").get_documents()
        assert doc.section_type.value == "table"
        assert (doc.page_number, doc.bbox) == (0, (50, 640, 350, 700))
        assert doc.metadata["row_bounds"] == [[660, 680], [640, 660]]
        assert doc.metadata["header"] == "Region\tUnits\tPrice"

    def test_a_page_without_lines_is_read_as_before(self, page):
        (chunk,) = page(_say(50, 700, "No lines here."))
        assert chunk["text"] == "No lines here."


class TestHowLinesAreDrawn:
    @pytest.mark.parametrize(
        "draw",
        [
            _long_lines,
            _boxes,
            _thin_areas,
            _dots,
            _round_dots,
            _shaded_cells,
            _lines_with_gaps,
            _small_gaps,
            _slanted_ends,
            _inner_lines,
            _open_sides,
            _no_row_lines,
            _column_lines,
            _shaded_header,
        ],
    )
    def test_every_way_gives_the_same_rows(self, page, draw):
        rows = [*ROWS, ["East", "7", "12.00"], ["West", "1,204", "0.99"]]
        assert _tables(page(_table(rows, draw=draw))) == [rows]

    def test_the_order_of_the_lines_does_not_matter(self, page):
        def backwards(xs, ys):
            return _boxes(xs, ys)[::-1]

        assert _tables(page(_table(ROWS, draw=backwards))) == [ROWS]

    @pytest.mark.parametrize("draw", [_long_lines, _lines_with_gaps, _small_gaps])
    def test_cells_drawn_column_by_column(self, page, draw):
        # Only the lines tell the rows here, not the order of the words.
        def by_column(word):
            return word[1]

        assert _tables(page(_table(ROWS, draw=draw, order=by_column))) == [ROWS]

    def test_words_that_touch_the_line_between_two_cells_stay_apart(self, page):
        # "Region" ends 0.4 points before the line, "Units" begins 0.3 after it.
        lines = _long_lines([50, 80, 110], [700, 688, 676])
        words = [
            _say(51.1, 691, "Region", 9),
            _say(80.3, 691, "Units", 9),
            _say(51.1, 679, "North", 9),
            _say(80.3, 679, "120", 9),
        ]
        assert _tables(page("\n".join(lines + words))) == [[["Region", "Units"], ["North", "120"]]]

    def test_a_line_elsewhere_on_the_page_parts_no_word(self, page):
        # The gap between "N" and "orth" is at x = 61.5 to 62.1.
        lines = [*_long_lines([50, 150, 250], [700, 680, 660]), _line(61.8, 500, 61.8, 400)]
        words = [_say(55, 686, "A"), _say(155, 686, "B"), _say(155, 666, "2")]
        words += [_say(55, 666, "N", 9), _say(62.1, 666, "orth", 9)]
        assert _tables(page("\n".join(lines + words))) == [[["A", "B"], ["North", "2"]]]

    def test_a_line_elsewhere_on_the_page_makes_no_word_shorter(self, page):
        # "altogether" had no room beside "Some", but its first two letters had.
        rows = [["Name", "Value"], ["Some\naltogether", "\n1"], ["Other", "2"]]
        far = _line(62, 500, 62, 400)
        found = _tables(page(_table(rows, width=60, height=30, draw=_column_lines) + "\n" + far))
        assert found == [[["Name", "Value"], ["Some altogether", "1"], ["Other", "2"]]]

    def test_a_row_written_as_one_string_with_spaces(self, page):
        lines = _long_lines([50, 150, 250], [700, 680, 660])
        words = [_say(55, 686, " Region" + " " * 30 + "Units "), _say(55, 666, "North" + " " * 33 + "120")]
        assert _tables(page("\n".join(lines + words))) == [[["Region", "Units"], ["North", "120"]]]

    def test_a_table_in_a_figure(self, page):
        assert _tables(page("/X0 Do", forms=[_table(ROWS)])) == [ROWS]
        assert _tables(
            page("/X0 Do", forms=[_table(ROWS)], pdfminer_kwargs={"laparams": {"all_texts": False}})
        ) == [ROWS]

    def test_an_underline_and_a_box_in_a_cell_change_nothing(self, page):
        extra = [
            _line(55, 663, 120, 663),  # under "North"
            _line(155, 669, 180, 669),  # through "120"
            _box(320, 665, 328, 673),  # a box to tick
        ]
        assert _tables(page("\n".join([_table(ROWS), *extra]))) == [ROWS]

    @pytest.mark.parametrize(("start", "end"), [(55, 110), (90, 145)])
    def test_an_underlined_line_in_a_cell_is_no_border(self, page, start, end):
        # One end of the line is near to a side of the cell, the other is not.
        rows = [["Kind", "Units"], ["North\nand east", "120"], ["South", "95"]]
        extra = _line(start, 654.5, end, 654.5)
        found = _tables(page("\n".join([_table(rows, height=30), extra])))
        assert found == [[["Kind", "Units"], ["North and east", "120"], ["South", "95"]]]

    def test_a_background_behind_words_changes_nothing(self, page):
        marks = [".9 g", _box(54, 684, 90, 696, "f"), _box(154, 664, 180, 676, "f"), "0 g"]
        assert _tables(page("\n".join([*marks, _table(ROWS)]))) == [ROWS]

    @pytest.mark.parametrize("ground", ["rows", "a column"])
    def test_rows_and_columns_that_are_painted_in_one_piece(self, page, ground):
        def painted(xs, ys):
            rows = [_box(xs[0], y1, xs[-1], y0, "f") for y0, y1 in zip(ys[1::2], ys[2::2])]
            lines = _column_lines(xs, ys) if ground == "rows" else _shaded_header(xs, ys)
            return [".9 g", *(rows if ground == "rows" else [_box(xs[1], ys[-1], xs[2], ys[0], "f")]), "0 g", *lines]

        rows = [*ROWS, ["East", "7", "12.00"], ["West", "1,204", "0.99"]]
        assert _tables(page(_table(rows, draw=painted))) == [rows]

    @pytest.mark.parametrize(
        ("labels", "width", "indent"),
        [
            (["Region", "North", "South"], 100, 5),
            (["Region", "North", "South"], 100, 2),
            (["Region", "North", "South"], 60, 28),
            (["1000", "2000", "3000"], 30, 7),
            (["1000", "2000", "3000"], 24, 2),  # in higher rows
        ],
    )
    def test_shaded_names_of_the_rows_part_the_first_column(self, page, labels, width, indent):
        """The names stand at the left or the right of their cell, or fill it."""
        ys = [700, 680, 660, 640] if width == 24 else [700, 687, 674, 661]
        stream = [".9 g", *(_box(50, y1, 50 + width, y0, "f") for y0, y1 in zip(ys, ys[1:])), "0 g"]
        stream += [_line(50, y, 250, y) for y in ys]
        for y, label, value in zip(ys, labels, ["Units", "120", "95"]):
            stream += [_say(50 + indent, y - 10, label, 9), _say(60 + width, y - 10, value, 9)]
        assert _tables(page("\n".join(stream))) == [[*map(list, zip(labels, ["Units", "120", "95"]))]]

    def test_painted_rows_whose_cells_are_drawn_column_by_column(self, page):
        """Only the grounds, one below the other, tell the rows; each is as wide as its text."""
        rows = [["Kind", "Units", "100"], ["North", "120", "200"], ["South", "95", "300"], ["East", "7", "400"]]
        xs, ys = [50, 150, 250, 272], [700, 687, 674, 661, 648]
        grounds = [".9 g", *(_box(50, y1, 272, y0, "f") for y0, y1 in zip(ys, ys[1:])), "0 g"]
        words = [
            _say(x, y - 10, row[c], 9) for c, x in enumerate((52, 155, 254)) for y, row in zip(ys, rows)
        ]
        assert _tables(page("\n".join([*grounds, *_column_lines(xs, ys), *words]))) == [rows]

    def test_a_box_around_a_part_of_a_word_parts_it_not(self, page):
        # "(see http://)" with a box around the address.
        words = [_say(155, 666, "(see ", 9), _say(175, 666, "http://", 9), _say(197.5, 666, ") now", 9)]
        lines = [*_long_lines([50, 150, 250], [700, 680, 660]), _box(175, 664, 197.5, 674)]
        words += [_say(55, 686, "A"), _say(155, 686, "B"), _say(55, 666, "1")]
        assert _tables(page("\n".join(lines + words))) == [[["A", "B"], ["1", "(see http://) now"]]]

    def test_marks_behind_the_lines_of_a_cell_hide_no_table(self, page):
        # The upper mark touches the line of the table, and the lower one the upper.
        rows = [["Kind", "Units"], ["North\nand east", "120"], ["South", "95"]]
        marks = [_box(55, 654, 77, 668, "f"), _box(55, 641, 89.5, 654, "f")]
        stream = "\n".join(["1 1 0 rg", *marks, "0 g", _table(rows, height=30)])
        assert _tables(page(stream)) == [[["Kind", "Units"], ["North and east", "120"], ["South", "95"]]]
        assert _tables(page(stream + "\n" + _table(ROWS, top=500, draw=_shaded_cells)))[1] == ROWS

    def test_marks_in_a_turned_table(self, page):
        rows = [["Kind", "Units"], ["North\nand east", "120"], ["South", "95"]]
        marks = ["1 1 0 rg", _box(55, 654, 77, 668, "f"), _box(55, 641, 89.5, 654, "f"), "0 g"]
        stream = "\n".join([*marks, _table(rows, height=30)])
        assert _tables(page(f"q 0 1 -1 0 750 100 cm\n{stream}\nQ")) == [
            [["Kind", "Units"], ["North and east", "120"], ["South", "95"]]
        ]

    def test_areas_that_hide_a_table_are_left_out_at_a_second_look(self, page, caplog):
        """A white ground is painted as two halves, and they meet in a row of the table."""
        ground = ["1 g", _box(40, 590, 360, 668, "f"), _box(40, 668, 360, 720, "f"), "0 g"]
        others = [_table([["A", "B"], ["1", "2"]], top=y, draw=d) for y, d in ((500, _shaded_cells), (400, _boxes))]
        with caplog.at_level(logging.DEBUG, logger=_pdf.logger.name):
            found = _tables(page("\n".join([*ground, _table(ROWS), *others])))
        assert found == [ROWS, [["A", "B"], ["1", "2"]], [["A", "B"], ["1", "2"]]]
        assert "not read as one" not in caplog.text  # it was found in the end

    def test_a_shaded_row_as_wide_as_its_text_is_no_mark(self, page):
        """The rows of the body show by their colour alone, and every other one has it."""

        def striped(xs, ys):
            header = [_box(x0, ys[1], x1, ys[0], "f") for x0, x1 in zip(xs, xs[1:])]
            rows = [_box(xs[0] + 4, y1, xs[-1] - 72, y0, "f") for y0, y1 in zip(ys[1::2], ys[2::2])]
            return [".9 g", *header, *rows, "0 g", _line(xs[0], ys[-1], xs[-1], ys[-1])]

        rows = [*ROWS, ["East", "7", "12.00"]]
        assert _tables(page(_table(rows, draw=striped))) == [rows]

    def test_a_background_painted_twice_is_one_background(self, page):
        # It begins at the line of the table, so its sides would be a part of the grid.
        rows = [["Kind", "Units"], ["North\nand east", "120"], ["South", "95"]]
        mark = _box(52, 652, 90, 665, "f")  # behind the second line of a cell
        found = _tables(page("\n".join([".9 g", mark, mark, "0 g", _table(rows, height=30)])))
        assert found == [[["Kind", "Units"], ["North and east", "120"], ["South", "95"]]]


class TestCells:
    def test_a_line_break_in_a_cell_is_a_space(self, page):
        rows = [["Name", "What it is"], ["Valve", "a long text\nin a narrow\ncolumn"], ["Pump", "short"]]
        (table,) = _tables(page(_table(rows, height=40)))
        assert table[1] == ["Valve", "a long text in a narrow column"]

    def test_a_word_broken_at_a_hyphen_is_joined_and_keeps_it(self, page):
        rows = [["Name", "Kind"], ["Box", "single-\nthreaded"], ["From", "1 -\n2"], ["Num", "1-\n2"]]
        (table,) = _tables(page(_table(rows, height=40)))
        assert [row[1] for row in table] == ["Kind", "single-threaded", "1 - 2", "1- 2"]

    def test_empty_cells_keep_their_column(self, page):
        rows = [["A", "B", "C"], ["", "1", ""], ["2", "", "3"]]
        (chunk,) = page(_table(rows))
        assert chunk["text"] == "A\tB\tC\n\t1\n2\t\t3"

    def test_an_empty_row_or_column_is_left_out(self, page):
        rows = [["A", "", "C"], ["", "", ""], ["2", "", "3"]]
        (chunk,) = page(_table(rows))
        assert chunk["text"] == "A\tC\n2\t3"
        assert (chunk["row_start"], chunk["row_end"]) == (2, 2)
        assert chunk["row_bounds"] == [[640, 660]]
        assert chunk["column_bounds"] == [[50, 150], [250, 350]]

    def test_merged_cells_stand_in_their_first_row_and_column(self, page):
        lines = [
            *(_line(50, y, 350, y) for y in (700, 660, 640, 620)),
            _line(150, 680, 350, 680),  # not under "Region", which is two rows high
            *(_line(x, 700, x, 620) for x in (50, 150, 350)),
            _line(250, 680, 250, 620),  # not beside "2023", which is two columns wide
        ]
        words = [
            _say(55, 676, "Region"),
            _say(230, 686, "2023"),
            _say(155, 666, "Q1"),
            _say(255, 666, "Q2"),
        ]
        body = [_say(55, 646, "North"), _say(155, 646, "1"), _say(255, 646, "2")]
        body += [_say(55, 626, "South"), _say(155, 626, "3"), _say(255, 626, "4")]
        (chunk,) = page("\n".join(lines + words + body))
        assert chunk["text"] == "Region\t2023\n\tQ1\tQ2\nNorth\t1\t2\nSouth\t3\t4"

    def test_a_word_in_an_open_corner_is_no_cell(self, page):
        lines = [_line(150, 700, 350, 700), _line(50, 680, 350, 680), _line(50, 660, 350, 660)]
        lines += [_line(50, 680, 50, 660), *(_line(x, 700, x, 660) for x in (150, 250, 350))]
        words = [_say(55, 686, "EUR"), _say(155, 686, "Q1"), _say(255, 686, "Q2")]
        words += [_say(55, 666, "North"), _say(155, 666, "1"), _say(255, 666, "2")]
        chunks = page("\n".join(lines + words))
        assert _tables(chunks) == [[["", "Q1", "Q2"], ["North", "1", "2"]]]
        assert _texts(chunks) == ["EUR"]

    def test_lines_of_a_cell_are_read_from_the_top_whatever_was_drawn_first(self, page):
        words = [_say(55, 686, "first line"), _say(55, 676, "second line")]
        others = [_say(155, 686, "x"), _say(55, 646, "y"), _say(155, 646, "z")]
        lines = _long_lines([50, 150, 250], [700, 660, 640])
        for drawn in (words, words[::-1]):
            (table,) = _tables(page("\n".join([*lines, *drawn, *others])))
            assert table == [["first line second line", "x"], ["y", "z"]]

    def test_words_drawn_out_of_order_are_read_from_left_to_right(self, page):
        words = [_say(80, 686, "1,234"), _say(55, 686, "$"), _say(155, 686, "x")]
        others = [_say(55, 666, "y"), _say(155, 666, "z")]
        lines = _long_lines([50, 150, 250], [700, 680, 660])
        (table,) = _tables(page("\n".join([*lines, *words, *others])))
        assert table[0] == ["$ 1,234", "x"]

    def test_letters_of_a_font_that_states_a_wrong_height(self, page):
        """By the descent that F3 states, its letters would stand in the next row."""
        rows = [["Region", "Units"], ["North", "120"], ["South", "95"], ["West", "7"]]
        lines = _long_lines([50, 150, 250], [700, 678, 656, 634, 612])
        for turn, there in ((0, lambda x, y: (x, y)), (1, lambda x, y: (612 - y + 90, x))):
            words = [
                _say(*there(55 + 100 * c, 684 - 22 * r), cell, 9, turn, font=3)
                for r, row in enumerate(rows)
                for c, cell in enumerate(row)
            ]
            drawn = lines if not turn else [f"q 0 1 -1 0 702 0 cm {line} Q" for line in lines]
            assert _tables(page("\n".join(drawn + words))) == [rows]

    def test_a_raised_character_stays_in_its_line(self, page):
        words = [_say(55, 686, "x"), _say(60.5, 690, "2", 6), _say(70, 686, "area"), _say(155, 686, "B")]
        others = [_say(55, 666, "1"), _say(155, 666, "2")]
        lines = _long_lines([50, 150, 250], [700, 680, 660])
        (table,) = _tables(page("\n".join([*lines, *words, *others])))
        assert table[0] == ["x2 area", "B"]

    def test_a_table_in_a_cell_is_part_of_that_cell(self, page):
        inner = _table([["a", "b"], ["c", "d"]], x=170, top=670, width=30, height=16)
        outer = _long_lines([50, 150, 250], [700, 630, 600])
        words = [_say(55, 680, "Outer"), _say(55, 610, "Next"), _say(155, 610, "x")]
        assert _tables(page("\n".join([*outer, *words, inner]))) == [
            [["Outer", "a b c d"], ["Next", "x"]]
        ]

    def test_the_word_margin_of_the_layout_is_used(self, page):
        lines = _long_lines([50, 150, 250], [700, 680, 660])
        words = [_say(55, 686, "wide"), _say(78, 686, "gap"), _say(155, 686, "B")]
        others = [_say(55, 666, "1"), _say(155, 666, "2")]
        stream = "\n".join([*lines, *words, *others])
        assert _tables(page(stream))[0][0][0] == "wide gap"
        options = {"pdfminer_kwargs": {"laparams": {"word_margin": 0.5}}}
        assert _tables(page(stream, **options))[0][0][0] == "widegap"
        # A space that is written stays one, whatever the margin.
        spaced = _table([["two words", "B"], ["1", "2"]])
        assert _tables(page(spaced, **options))[0][0][0] == "two words"


class TestHeader:
    TITLE = [["Sales", None, None], ["Region", "2023", None], [..., "Units", "Price"]]
    ROWS = [["North", "1", "2"], ["South", "3", "4"]]
    TEXT = "Sales\nRegion\t2023\n\tUnits\tPrice"
    #: Each row has a merged cell, so no row ends a header.
    FORM = [["Name", "Ann", None, "A"], ["Street", None, "Main 4", "B"], ["City", "Rome", None, "C"]]

    def test_a_title_and_groups_of_columns_have_more_of_it_below(self, page):
        (chunk,) = page(_merged([*self.TITLE, *self.ROWS]))
        assert chunk["text"] == self.TEXT + "\nNorth\t1\t2\nSouth\t3\t4"
        assert chunk["header"] == self.TEXT
        assert (chunk["row_start"], chunk["row_end"]) == (4, 5)
        assert chunk["row_bounds"] == [[628, 646], [610, 628]]

    #: One row and seven groups of columns that go down to it, one below the other.
    DEEP = [[f"G{n}", None, "x"] for n in range(7)]

    @pytest.mark.parametrize(
        ("rows", "n_rows"),
        [
            ([["Region", "Units"], ["North", "1"], ["South", "3"]], 1),
            # A cell that is only higher is no group of columns.
            ([["Europe", "North", "1"], [..., "South", "2"], ["Asia", "East", "3"]], 1),
            ([["No.", "Size", None], [..., "cm", "kg"], ["1", "2", "3"], ["4", "5", "6"]], 2),
            # "No." reaches to the row of the units.
            ([["No.", "Size", None], [..., "Long", "Heavy"], [..., "cm", "kg"], ["1", "2", "3"], ["4", "5", "6"]], 3),
            (FORM, 1),
            ([*DEEP[:4], ["A", "B", "C"], *[["1", "2", "3"]] * 6], 5),
            ([*DEEP[:5], ["A", "B", "C"], *[["1", "2", "3"]] * 6], 1),
        ],
    )
    def test_how_many_rows_it_has(self, page, rows, n_rows):
        (chunk,) = page(_merged(rows))
        assert chunk["header"].count("\n") + 1 == n_rows
        assert (chunk["row_start"], chunk["row_end"]) == (n_rows + 1, len(rows))
        assert chunk["text"].startswith(chunk["header"] + "\n")

    @pytest.mark.parametrize(
        ("bold", "n_rows"),
        [
            (lambda row, column: row < 3, 3),
            (lambda row, column: row == 2, 1),
            (lambda row, column: row == 1, 2),
            # The names of the columns look like all other rows: only the title is sure.
            (lambda row, column: row == 0, 1),
            # So they do where each row begins with a bold name.
            (lambda row, column: row < 2 or column == 0, 1),
            # One cell in another font is not enough.
            (lambda row, column: row == 1 or (row, column) == (2, 0), 2),
            # One row that is set apart further down changes nothing.
            (lambda row, column: row in (0, 1, 2, 3), 3),
        ],
    )
    def test_below_a_title_the_letters_tell_the_names(self, page, bold, n_rows):
        rows = [["Sales", None, None], ["in euro", None, None], ["Region", "Units", "Price"]]
        rows += [["North", "1", "2"], ["South", "3", "4"], ["East", "5", "6"], ["West", "7", "8"]]
        (chunk,) = page(_merged(rows, bold=bold))
        assert chunk["header"].count("\n") + 1 == n_rows
        assert chunk["row_start"] == n_rows + 1

    def test_the_next_page_has_all_of_it(self, page):
        first, second = _merged([*self.TITLE, *self.ROWS], top=100), [["East", "5", "6"], ["West", "7", "8"]]
        one, two = page(first, _merged(second), carried=[self.TEXT])
        assert two["text"] == self.TEXT + "\nEast\t5\t6\nWest\t7\t8"
        assert (two["header"], two["row_start"], two["row_end"]) == (one["header"], 6, 7)

    def test_a_page_of_a_form_is_none(self, page):
        first = _merged(self.FORM, top=100)
        _, two = page(first, _merged([["Land", "IT", "", "D"], ["Job", "Cook", "4", "E"]]), carried=["Name\tAnn\tA"])
        assert (two["header"], two["row_start"]) == ("Name\tAnn\t\tA", 4)

    @pytest.mark.parametrize("again", [1, 3])
    def test_what_the_next_page_repeats_of_it_is_no_row(self, tmp_path, again):
        first = _merged([*self.TITLE, *self.ROWS], top=100)
        second = _merged([*self.TITLE[:again], ["East", "5", "6"], ["West", "7", "8"]])
        path = _pdf_file(tmp_path / "a.pdf", first, second)
        _, two = PDFReader(input_path=path, tables="lines").get_raw_chunks()
        assert two["text"] == self.TEXT + "\nEast\t5\t6\nWest\t7\t8"
        assert (two["row_start"], two["row_end"], len(two["row_bounds"])) == (6, 7, 2)

    def test_alone_on_the_first_page_its_first_row_stands_for_it(self, page):
        header = [["Sales", None, None], ["Region", "Units", "Price"]]
        text = "Sales\nRegion\tUnits\tPrice"
        one, two = page(_merged(header, top=100), _merged(self.ROWS), carried=[text])
        assert (one["text"], one["header"]) == (text, "Sales")
        assert (one["row_start"], one["row_end"]) == (2, 2)
        assert (two["header"], two["row_start"], two["row_end"]) == (text, 3, 4)
        assert one["table_index"] == two["table_index"] == 0

    def test_alone_on_a_later_page_it_is_text(self, page):
        header = [["Sales", None, None], ["Region", "Units", "Price"]]
        text = "Sales\nRegion\tUnits\tPrice"
        first = _merged([*header, *self.ROWS], top=100, bold=lambda row, column: row < 2)
        chunks = page(first, _merged(header), _merged([["East", "5", "6"]]), carried=[text])
        assert [chunk["section_type"] for chunk in chunks] == ["table", "text", "table"]
        assert (chunks[2]["header"], chunks[2]["row_start"]) == (text, 5)


class TestFrameAroundText:
    """The pages of a form: a line around the text, and a few cells at one side."""

    BODY = "\n".join(f"Line {n} of the text." for n in range(5))
    TITLE = [["ACME", "Order", "No. 7"], ["Rev. 3", "May 4", "Page 1"]]

    @pytest.mark.parametrize("above", [True, False])
    def test_the_text_in_it_is_no_cell(self, page, above):
        body = [self.BODY, None, None]
        chunks = page(_merged([*self.TITLE, body] if above else [body, *self.TITLE]))
        assert _tables(chunks) == [self.TITLE]
        assert _texts(chunks) == [self.BODY]
        table = chunks[1]
        assert table["bbox"] == ((50, 664, 350, 700) if above else (50, 610, 350, 646))

    def test_a_frame_with_letters_at_its_sides(self, page):
        rows = [["1", "2", "3", "4"], ["A", self.BODY, None, "A"], ["B", ..., ..., "B"]]
        chunks = page(_merged(rows))
        assert _tables(chunks) == [[rows[0], ["A", "", "", "A"], ["B", "", "", "B"]]]
        assert _texts(chunks) == [self.BODY]

    @pytest.mark.parametrize("text", ["One line.", BODY])
    def test_a_table_in_it_is_a_table(self, page, text):
        body = text + "\n" * 16
        inner = _table(ROWS, x=60, top=600, width=80)
        chunks = page(_merged([*self.TITLE, [body, None, None]]) + "\n" + inner)
        assert _tables(chunks) == [self.TITLE, ROWS]
        assert _texts(chunks) == [text]

    def test_one_row_of_cells_at_it_is_no_table(self, refused):
        rows = [self.TITLE[0], [self.BODY, None, None]]
        assert refused(_merged(rows)) == {"it has text in one row only"}

    @pytest.mark.parametrize(("n_rows", "n_lines"), [(2, 4), (6, 6)])
    def test_a_note_is_a_row(self, page, n_rows, n_lines):
        """It has four lines, or no more than all other cells."""
        rows = [[f"A{n}", f"B{n}", f"C{n}"] for n in range(n_rows)]
        note = [f"Line {n} of the note." for n in range(n_lines)]
        (chunk,) = page(_merged([*rows, ["\n".join(note), None, None]]))
        assert _tables([chunk]) == [[*rows, [" ".join(note)]]]

    def test_a_box_in_a_note_is_no_table(self, page):
        note = _merged([*self.TITLE, ["Tick here", None, None], ["A", "B", "C"]])
        chunks = page(note + "\n" + _box(100, 650, 112, 660) + "\n" + _say(103, 652, "x", 8))
        assert _tables(chunks) == [[*self.TITLE, ["Tick here x"], ["A", "B", "C"]]]

    def test_notes_over_the_columns_are_no_text_across_them(self, page):
        note = "This note goes on over all of the columns of the table, as a note does"
        rows = [["Kind", "Units", "Price"], [note, None, None], ["A", "1", "2"], [note, None, None], [note, None, None]]
        assert _tables(page(_merged(rows))) == [[[cell for cell in row if cell] for row in rows]]

    def test_a_long_text_beside_its_label_is_a_cell(self, page):
        rows = [*self.TITLE, ["Remarks", self.BODY, None]]
        assert _tables(page(_merged(rows)))[0][2] == ["Remarks", self.BODY.replace("\n", " ")]


class TestRowsWithoutLines:
    def test_wrapped_text_is_no_new_row(self, page):
        rows = [
            ["Name", "What", "Who"],
            ["Valve", "text that is\nwrapped", "Ann"],
            ["Pump", "short", "Bo"],
        ]

        def draw(xs, ys):
            return _no_row_lines(xs, ys)

        assert _tables(page(_table(rows, height=30, draw=draw))) == [
            [["Name", "What", "Who"], ["Valve", "text that is wrapped", "Ann"], ["Pump", "short", "Bo"]]
        ]

    def test_wrapped_text_in_the_last_column(self, page):
        # Each line fills the column, so its next word had no room.
        rows = [["Name", "What"], ["Valve", "a long text that is\nlonger than the cell"], ["Pump", "short"]]
        assert _tables(page(_table(rows, height=30, draw=_no_row_lines))) == [
            [["Name", "What"], ["Valve", "a long text that is longer than the cell"], ["Pump", "short"]]
        ]

    def test_a_row_with_an_empty_first_cell(self, page):
        rows = [["Name", "Score", "Note"], ["Ann", "5", ""], ["", "7", "late"], ["Cy", "", "none"]]
        assert _tables(page(_table(rows, draw=_no_row_lines))) == [
            [["Name", "Score", "Note"], ["Ann", "5"], ["", "7", "late"], ["Cy", "", "none"]]
        ]

    def test_the_bounds_lie_between_the_lines_of_text(self, page):
        rows = [*ROWS, ["East", "7", "12.00"]]
        (chunk,) = page(_table(rows, draw=_no_row_lines))
        bounds = chunk["row_bounds"]
        assert [pair[1] for pair in bounds] == [680, *(pair[0] for pair in bounds[:-1])]
        assert bounds[-1][0] == 620
        for n, (low, high) in enumerate(bounds, 1):
            assert low < 700 - 20 * n - 10 < high

    def test_a_tall_row_drawn_cell_by_cell_stays_one_row(self, page):
        # Both cells have two lines, but the file never goes back to the first.
        rows = [["Benefits", "Risks"], ["quiet\ncheap", "slow\nbig"], ["x", "y"]]
        assert _tables(page(_table(rows, height=40))) == [
            [["Benefits", "Risks"], ["quiet cheap", "slow big"], ["x", "y"]]
        ]

    def test_rows_that_cross_each_other_are_not_split(self, page):
        # Left, right, left again: but the second visit lies between the first.
        lines = _long_lines([50, 150, 250], [700, 680, 630])
        words = [_say(55, 686, "A"), _say(155, 686, "B")]
        words += [_say(55, 670, "one"), _say(155, 660, "two"), _say(55, 640, "three"), _say(155, 666, "zero")]
        (table,) = _tables(page("\n".join(lines + words)))
        assert table == [["A", "B"], ["one three", "zero two"]]


class TestRowsWithoutColumnLines:
    def test_a_heading_between_the_rows_is_a_row(self, page):
        rows = [*ROWS, ["Rest of the world and more of it", "", ""], ["East", "7", "12.00"]]
        assert _tables(page(_table(rows, draw=_shaded_header))) == [
            [*ROWS, ["Rest of the world and more of it"], ["East", "7", "12.00"]]
        ]

    def test_a_tall_row_with_one_filled_cell_between_the_rows(self, page):
        def draw(xs, ys):
            return _shaded_header(xs, [ys[0], ys[0] - 20, ys[0] - 80, ys[0] - 100])

        words = "\n".join(
            [*(_say(x, 640 + y, "word") for x, y in ((55, 26), (55, 12))), _say(55, 606, "East"), _say(155, 606, "7")]
        )
        head = _table([["Region", "Units"]], draw=lambda xs, ys: draw(xs, ys))
        assert _tables(page(head + "\n" + words)) == [[["Region", "Units"], ["word word"], ["East", "7"]]]

    def test_rows_above_the_header_too(self, page):
        def footer_shaded(xs, ys):
            areas = [_box(x0, ys[-1], x1, ys[-2], "f") for x0, x1 in zip(xs, xs[1:])]
            return [".8 g", *areas, "0 g"] + [_line(xs[0], y, xs[-1], y) for y in ys[:-1]]

        assert _tables(page(_table(ROWS, draw=footer_shaded))) == [ROWS]

    @pytest.mark.parametrize(
        "words",
        [
            [_say(55, 626, "Rest of the world and more of it", 9)],
            # One word that stands on a line between two columns.
            [_say(55, 626, "Internationalisation-and-more", 9), _say(255, 626, "7", 9)],
            # The line lies in the space between two words, 2.5 points wide.
            [_say(128.7, 626, "0000", 9), _say(151.2, 626, "0000", 9)],
        ],
    )
    def test_a_row_that_does_not_keep_to_the_columns_at_the_end(self, refused, words):
        rows = [*ROWS, ["", "", ""]]
        assert refused("\n".join([_table(rows, draw=_shaded_header), *words])) == {
            "a row next to it does not keep to its columns"
        }

    def test_a_short_line_of_text_at_the_end_is_no_row(self, page):
        chunks = page(_table([*ROWS, ["Source: us", "", ""]], draw=_shaded_header))
        assert _tables(chunks) == [ROWS]
        assert _texts(chunks) == ["Source: us"]

    def test_a_line_that_is_far_away_adds_no_row(self, page):
        note = _say(50, 610, "A note about the whole table that runs across its columns, with 1,234")
        chunks = page("\n".join([_table(ROWS, draw=_shaded_header), note, _line(50, 600, 350, 600)]))
        assert _tables(chunks) == [ROWS]

    def test_a_merged_row_in_a_grid_without_its_column_lines_is_split(self, page):
        def some(xs, ys):
            lines = [_line(xs[0], y, xs[-1], y) for y in ys]
            lines += [_line(x, ys[0], x, ys[-1]) for x in (xs[0], xs[-1])]
            return lines + [_line(x, ys[0], x, ys[2]) for x in xs[1:-1]] + [
                _line(x, ys[3], x, ys[4]) for x in xs[1:-1]
            ]

        rows = [*ROWS, ["East", "7", "12.00"]]
        assert _tables(page(_table(rows, draw=some))) == [rows]

    def test_a_table_of_the_same_width_below_stays_its_own(self, page):
        first = _table(ROWS)
        second = _table([["Year", "Event"], ["2021", "one"], ["2022", "two"]], top=610, width=150)
        between = "Another heading that runs across the columns of the first table"
        chunks = page("\n".join([first, _say(50, 621, between, 9), second]))
        assert [len(table) for table in _tables(chunks)] == [3, 3]
        assert _texts(chunks) == [between]
        assert [chunk.get("table_index") for chunk in chunks] == [None, 0, 1]


class TestTurned:
    @pytest.mark.parametrize("turn", [1, 2, 3])
    @pytest.mark.parametrize("draw", [_long_lines, _column_lines])
    def test_a_table_turned_on_its_page(self, page, turn, draw):
        a, b = {1: (0, 1), 2: (-1, 0), 3: (0, -1)}[turn]
        x, y = {1: (750, 100), 2: (500, 800), 3: (-100, 700)}[turn]
        (chunk,) = page(f"q {a} {b} {-b} {a} {x} {y} cm\n{_table(ROWS, draw=draw)}\nQ")
        assert _tables([chunk]) == [ROWS]
        assert chunk["rotation"] == 90 * turn
        # The corners (50, 640) and (350, 700) of the table, turned and moved.
        corners = [(a * u - b * v + x, b * u + a * v + y) for u, v in ((50, 640), (350, 700))]
        (x0, x1), (y0, y1) = (sorted(axis) for axis in zip(*corners))
        assert chunk["bbox"] == (x0, y0, x1, y1)
        rows, columns = chunk["row_bounds"], chunk["column_bounds"]
        along, down = ((x0, x1), (y0, y1)) if turn == 2 else ((y0, y1), (x0, x1))
        assert (min(map(min, columns)), max(map(max, columns))) == along
        assert all(low < high for low, high in rows + columns)
        assert min(map(min, rows)) >= down[0] and max(map(max, rows)) <= down[1]

    @pytest.mark.parametrize("rotate", [90, 180, 270])
    def test_a_turned_page(self, page, rotate):
        a, b = {90: (0, 1), 180: (-1, 0), 270: (0, -1)}[rotate]
        x, y = {90: (750, 100), 180: (500, 800), 270: (-100, 700)}[rotate]
        (chunk,) = page(f"q {a} {b} {-b} {a} {x} {y} cm\n{_table(ROWS)}\nQ", rotate=rotate)
        assert _tables([chunk]) == [ROWS]
        assert "rotation" not in chunk  # it is upright on the page as shown

    def test_turned_words_in_the_header_of_an_upright_table(self, page):
        lines = _long_lines([50, 150, 180, 210], [700, 600, 580])
        words = [
            _say(55, 605, "Name"),
            _say(170, 605, "Total weight in kg", turn=1),
            _say(200, 605, "Number of all parts", turn=1),
            _say(55, 586, "A"),
            _say(155, 586, "1"),
            _say(185, 586, "2"),
        ]
        (chunk,) = page("\n".join(lines + words))
        assert _tables([chunk]) == [
            [["Name", "Total weight in kg", "Number of all parts"], ["A", "1", "2"]]
        ]
        assert "rotation" not in chunk


class TestSeveralTables:
    def test_a_grid_around_another_table(self, page):
        """The names of the first table stand over a second one, which has a side of its own."""
        xs = [50, 150, 250, 350]
        outer = [_line(50, y, 350, y) for y in (700, 680, 660, 640, 420, 400)]
        outer += [_line(x, 700, x, 640) for x in xs] + [_line(x, 420, x, 400) for x in xs]
        outer.append(_line(50, 640, 50, 420))
        rows = [*ROWS, ["All", "215", "7.60"]]
        words = [
            _say(xs[c] + 5, y, cell, 9)
            for y, row in zip((686, 666, 646, 406), rows)
            for c, cell in enumerate(row)
        ]
        inner = _table([["East", "1", "2"], ["West", "3", "4"], ["Else", "5", "6"]], x=80, top=600, width=80)
        tables = _tables(page("\n".join([*outer, *words, inner])))
        assert tables == [rows, [["East", "1", "2"], ["West", "3", "4"], ["Else", "5", "6"]]]

    def test_they_follow_from_the_top_down_and_are_counted(self, page):
        low = _table([["C", "D"], ["3", "4"]], top=500)
        high = _table([["A", "B"], ["1", "2"]], top=700)
        chunks = page(low + "\n" + high, _table([["E", "F"], ["5", "6"]], top=400, width=80))
        assert [chunk["text"] for chunk in chunks] == ["A\tB\n1\t2", "C\tD\n3\t4", "E\tF\n5\t6"]
        assert [chunk["table_index"] for chunk in chunks] == [0, 1, 2]
        assert [chunk["page_number"] for chunk in chunks] == [0, 0, 1]

    def test_a_row_with_lines_of_its_own_is_no_other_table(self, page):
        """Every other row is shaded cell by cell, and no line joins these rows."""

        def striped(xs, ys):
            shown = zip(ys[::2], ys[1::2])
            return [".9 g", *(_box(a, y1, b, y0, "f") for y0, y1 in shown for a, b in zip(xs, xs[1:])), "0 g"]

        rows = [*ROWS, ["East", "7", "12.00"], ["West", "1,204", "0.99"]]
        assert _tables(page(_table(rows, draw=striped))) == [rows]

    def test_a_grid_that_goes_around_another_table(self, page):
        """The inner table stands in an open corner of the outer lines, and is read first."""
        xs = [50, 150, 250, 350]
        outer = [_line(50, y, 350, y) for y in (700, 680, 660, 640, 420, 400)]
        outer += [_line(x, 700, x, 640) for x in xs] + [_line(x, 420, x, 400) for x in xs]
        outer += [_line(x, 640, x, 420) for x in (50, 350)]
        outer += [_line(50, 620, 150, 620), _line(150, 640, 150, 620)]  # a cell in the corner
        rows = [*ROWS, ["More"], ["All", "215", "7.60"]]
        words = [
            _say(xs[c] + 5, y, cell, 9)
            for y, row in zip((686, 666, 646, 626, 406), rows)
            for c, cell in enumerate(row)
        ]
        inner = [["East", "1", "2"], ["West", "3", "4"]]
        stream = "\n".join([*outer, *words, _table(inner, x=80, top=600, width=80)])
        assert _tables(page(stream)) == [rows, inner]

    def test_side_by_side(self, page):
        right = _table([["C", "D"], ["3", "4"]], x=300)
        left = _table([["A", "B"], ["1", "2"]], x=50)
        assert [table[0] for table in _tables(page(right + "\n" + left))] == [["A", "B"], ["C", "D"]]


class TestOverPages:
    HEAD = "Region\tUnits\tPrice"
    MORE = [["East", "7", "12.00"], ["West", "1,204", "0.99"]]

    def _pages(self, page, first, second, **options):
        return page(first, second, **options)

    def test_the_header_and_the_numbers_go_on(self, page):
        one, two = page(_table(ROWS, top=100), _table(self.MORE), carried=[self.HEAD])
        assert two["text"] == self.HEAD + "\nEast\t7\t12.00\nWest\t1,204\t0.99"
        assert two["header"] == one["header"] == self.HEAD
        assert (one["row_start"], one["row_end"]) == (2, 3)
        assert (two["row_start"], two["row_end"]) == (4, 5)
        assert (one["table_index"], two["table_index"]) == (0, 0)
        assert (one["page_number"], two["page_number"]) == (0, 1)
        assert two["row_bounds"] == [[680, 700], [660, 680]]

    def test_over_three_pages_and_a_last_page_with_one_row(self, page):
        chunks = page(
            _table(ROWS, top=100),
            _table(self.MORE),
            _table([["Total", "", "20.59"]]),
            carried=[self.HEAD, self.HEAD],
        )
        assert [chunk["row_start"] for chunk in chunks] == [2, 4, 6]
        assert chunks[2]["text"] == self.HEAD + "\nTotal\t\t20.59"

    def test_a_next_page_with_few_words_goes_on(self, page):
        head = ["A", "B", "C", "D", "E"]
        first = _table([head, ["1", "2", "3", "4", "5"]], top=100)
        rows = [["", "9"], ["", "8", "", "1"], ["", "", "2"], ["East", "7"]]
        second = _table([row + [""] * (5 - len(row)) for row in rows])
        one, two = page(first, second, carried=["\t".join(head)])
        assert _tables([two]) == [[head, *rows]]
        assert two["row_start"] == 3

    def test_a_repeated_header_is_not_a_row(self, tmp_path):
        path = _pdf_file(tmp_path / "a.pdf", _table(ROWS, top=100), _table([ROWS[0], *self.MORE]))
        one, two = PDFReader(input_path=path, tables="lines").get_raw_chunks()
        assert two["text"] == self.HEAD + "\nEast\t7\t12.00\nWest\t1,204\t0.99"
        assert (two["row_start"], two["row_end"]) == (4, 5)
        assert two["row_bounds"] == [[660, 680], [640, 660]]

    def test_a_page_with_only_the_repeated_header_keeps_it_in_its_text(self, page, caplog):
        chunks = page(_table(ROWS, top=100), _table(ROWS[:1]), _table(self.MORE), carried=[self.HEAD])
        assert [chunk["section_type"] for chunk in chunks] == ["table", "text", "table"]
        assert chunks[1]["text"].split() == ROWS[0]
        assert (chunks[2]["header"], chunks[2]["row_start"]) == (self.HEAD, 4)
        assert "no table could be looked for" not in caplog.text

    def test_running_heads_and_page_numbers_stand_between(self, page):
        def furniture(number):
            return "\n".join([_say(50, 760, "Annual report"), _say(300, 30, f"Page {number}")])

        chunks = page(
            _table(ROWS, top=100) + "\n" + furniture(9),
            _table(self.MORE) + "\n" + furniture(10),
            carried=[self.HEAD],
        )
        tables = [chunk for chunk in chunks if chunk["section_type"] == "table"]
        assert [table["table_index"] for table in tables] == [0, 0]
        assert _texts(chunks) == ["Annual report\nPage 9", "Annual report\nPage 10"]

    def test_running_heads_of_left_and_right_pages(self, page):
        heads = ["Annual report", "Chapter one"]
        streams = [_say(50, 760, heads[n % 2]) for n in range(4)]
        streams[2] += "\n" + _table(ROWS, top=100)
        streams[3] += "\n" + _table(self.MORE)
        tables = _tables(page(*streams, carried=[self.HEAD]))
        assert tables[1][0] == ROWS[0]

    def test_the_same_small_table_on_each_page_stands_between(self, page):
        """The head of a form, with the number of the page, and a table at the foot."""

        def furniture(number):
            head = _table([["ACME", "Order"], ["Rev. 3", f"Page {number}"]], top=780, width=150)
            return head + "\n" + _table([["Made", "Seen"], ["Ann", "Bo"]], top=60, width=150)

        chunks = page(
            _table(ROWS, top=140) + "\n" + furniture(1),
            _table(self.MORE) + "\n" + furniture(2),
            carried=[self.HEAD],
        )
        assert [chunk["table_index"] for chunk in chunks] == [0, 1, 2, 3, 1, 4]
        assert _tables(chunks)[4][0] == ROWS[0]
        assert chunks[4]["row_start"] == 4

    def test_numbers_alone_are_no_running_head(self, page):
        """The rows of both pages are at the same place, and differ by their digits only."""
        first = [["1", "2.5", "30"], ["2", "3.5", "40"]]
        second = [["3", "4.5", "50"], ["4", "5.5", "60"]]
        one, two = page(_table(first), _table(second), carried=["1\t2.5\t30"])
        assert (one["table_index"], two["table_index"], two["row_start"]) == (0, 0, 3)

    def test_a_page_that_differs_in_a_word_goes_on(self, tmp_path):
        second = _table([ROWS[0], ROWS[1], ["East", *ROWS[2][1:]]])
        path = _pdf_file(tmp_path / "a.pdf", _table(ROWS), second)
        _, two = PDFReader(input_path=path, tables="lines").get_raw_chunks()
        assert (two["table_index"], two["row_start"]) == (0, 4)

    def test_a_page_that_was_not_read_parts_two_tables(self, tmp_path):
        path = _pdf_file(tmp_path / "a.pdf", _table(ROWS, top=100), "", _table(self.MORE))
        pages = _pdf._PdfminerPages(path, None, tables=True)
        found = []
        for number in (0, 2):
            pages.text(number)
            found += pages.tables
        assert [chunk["table_index"] for chunk in found] == [0, 1]

    def test_the_same_page_twice_has_two_tables(self, page):
        chunks = page(_table(ROWS), _table(ROWS))
        assert [(chunk["table_index"], chunk["row_start"]) for chunk in chunks] == [(0, 2), (1, 2)]

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            (_say(50, 20, "A note below it."), ""),
            # By the descent that F3 states, it would stand in the table.
            ("", _say(50, 705, "Another one:", font=3)),
            ("", _say(50, 740, "Table 2. Another one.")),
            # The same words at another height are no running head.
            (_say(50, 760, "Annual report"), _say(50, 730, "Annual report")),
        ],
    )
    def test_text_between_them_parts_two_tables(self, page, first, second):
        chunks = page(_table(ROWS, top=100) + "\n" + first, _table(self.MORE) + "\n" + second)
        tables = [chunk for chunk in chunks if chunk["section_type"] == "table"]
        assert [table["table_index"] for table in tables] == [0, 1]
        assert tables[1]["header"] == "East\t7\t12.00"

    @pytest.mark.parametrize("change", [{"x": 60}, {"width": 90}])
    def test_other_columns_are_another_table(self, page, change):
        chunks = page(_table(ROWS, top=100), _table(self.MORE, **change))
        assert [chunk["table_index"] for chunk in chunks] == [0, 1]

    def test_a_page_between_them_parts_two_tables(self, page):
        chunks = page(_table(ROWS, top=100), "", _table(self.MORE))
        assert [chunk["table_index"] for chunk in chunks] == [0, 1]

    def test_only_the_last_table_of_a_page_goes_on(self, page):
        first = _table(ROWS, top=700) + "\n" + _table([["A", "B"], ["1", "2"]], top=90)
        chunks = page(first, _table(self.MORE))
        assert [chunk["table_index"] for chunk in chunks] == [0, 1, 2]

    def test_a_cell_that_goes_on_alone(self, page):
        first = _table([["Topic", "What to do"], ["Fire", "Leave the house"]], top=100, width=150)
        second = _table([["", "and call for help."], ["", "Then wait."]], width=150)
        one, two = page(first, second, carried=["Topic\tWhat to do"])
        assert two["text"] == "Topic\tWhat to do\n\tand call for help.\n\tThen wait."
        assert (two["table_index"], two["row_start"], two["row_end"]) == (0, 3, 4)
        # The same rows after some text are no table: nothing stands beside them.
        chunks = page(first, _say(50, 740, "Something else.") + "\n" + second)
        assert [chunk["section_type"] for chunk in chunks] == ["table", "text"]
        assert "Then wait." in chunks[1]["text"]
        chunks = page(first, "\n".join([second, _table([["", "x"], ["", "y"]], top=400, width=150)]), carried=[one["header"]])
        assert [chunk["section_type"] for chunk in chunks] == ["table", "text", "table"]

    def test_one_row_after_text_is_no_table(self, page):
        second = _say(50, 740, "Something else.") + "\n" + _table([["Total", "", "20.59"]])
        chunks = page(_table(ROWS, top=100), second)
        assert len(_tables(chunks)) == 1
        assert "20.59" in _texts(chunks)[0]

    def test_a_column_without_a_name_keeps_its_place(self, page):
        rows = [["Region", "", "Price"], ["North", "", "3.50"]]
        chunks = page(
            _table(rows, top=100), _table([["East", "new", "1"], ["West", "", "2"]]), carried=["Region\t\tPrice"]
        )
        assert [chunk["text"] for chunk in chunks] == [
            "Region\tPrice\nNorth\t3.50",
            "Region\t\tPrice\nEast\tnew\t1\nWest\t\t2",
        ]


class TestNoTable:
    """What only looks like a table stays in the text of the page."""

    def test_a_chart_with_a_line_across_its_grid(self, refused):
        line = _line(60, 645, 340, 695)
        assert refused(_table(ROWS) + "\n" + line) == {"a drawing runs across its lines"}

    @pytest.mark.parametrize(("width", "times"), [(20, 1), (5, 1), (20, 2)])
    def test_a_chart_with_bars_across_its_grid(self, refused, width, times):
        bars = [_box(90, 641, 90 + width, 690, "f"), _box(180, 641, 180 + width, 670, "f")]
        bars = [".5 g", *bars * times, "0 g"]
        assert refused("\n".join([*bars, _table(ROWS)])) == {"a drawing runs across its lines"}

    def test_a_line_through_the_words(self, refused):
        words = [_say(55, 657, "North"), _say(155, 657, "120")]
        stream = "\n".join([*_long_lines([50, 150, 250], [700, 660, 620]), _say(55, 680, "A"), *words])
        assert refused(stream) == {"a line runs through text"}

    def test_a_word_beside_a_line_is_not_on_it(self, page):
        # The box of the letters goes a little below the line under them.
        rows = [["A", "B"], ["1", "2"]]
        assert _tables(page(_table(rows, height=15))) == [rows]

    @pytest.mark.parametrize(
        ("rows", "reason"),
        [
            ([["A", "B", "C"]], "it has text in one row only"),
            ([["A", "B"], ["", ""]], "it has text in one row only"),
            ([["A", ""], ["B", ""]], "no row of it has text in two columns"),
            ([["A", ""], ["", "B"]], "no row of it has text in two columns"),
        ],
    )
    def test_one_row_or_no_row_with_two_cells(self, refused, rows, reason):
        assert refused(_table(rows)) == {reason}

    def test_one_column_is_a_frame(self, refused):
        assert refused(_table([["A"], ["B"], ["C"]])) == set()

    def test_a_narrow_table_is_no_row_of_boxes(self, page):
        """The widest word of each column fills its cell, and that is half of the cells."""
        lines = _long_lines([50, 72, 88.7], [700, 690, 680])
        words = [_say(50, 692, "North", 9), _say(72, 692, "7", 9), _say(50, 682, "All", 9), _say(72, 682, "120", 10)]
        assert _tables(page("\n".join(lines + words))) == [[["North", "7"], ["All", "120"]]]

    def test_boxes_around_words(self, refused):
        """The words of a program, each on its own colour, touch each other."""
        words = [(50, 700, "read"), (68.9, 700, "file"), (50, 690, "read"), (68.9, 690, "text")]
        stream = [_say(x, y, word) for x, y, word in words]
        widths = [18.9, 13.34, 18.9, 15.55]
        boxes = [_box(x, y - 2, x + w, y + 8, "f") for (x, y, _), w in zip(words, widths)]
        assert refused("\n".join([".9 g", *boxes, "0 g", *stream])) == {"its lines are boxes around words"}

    def test_text_that_runs_on_over_the_line_between_two_columns(self, refused):
        # A white area behind a text can be drawn as two halves.
        halves = [_box(50, 600, 150, 700, "f"), _box(150, 600, 250, 700, "f"), _box(50, 580, 250, 600, "f")]
        text = "These words are the lines of a running text, and each one goes on over it."
        words = [_say(55, 690 - 12 * n, text[5 * n : 5 * n + 36].strip(), 9) for n in range(8)]
        reasons = {"text runs across the lines between its columns"}
        assert refused("\n".join(["1 g", *halves, "0 g", *words, _say(60, 586, "The end of it", 9)])) == reasons

    def test_a_word_that_is_too_long_for_its_cell(self, page):
        long = "=SUM(B4:B14)/COUNT(B4:B14)"
        stream = _table([["Name", "Formula", "Value"], ["Sum", long, ""], ["Mean", "", "4"]], width=80)
        assert _tables(page(stream)) == [[["Name", "Formula", "Value"], ["Sum", long], ["Mean", "", "4"]]]

    def test_more_merged_cells_than_others(self, refused):
        lines = [_line(50, y, 350, y) for y in (700, 680, 660, 640)]
        lines += [_line(x, 700, x, 640) for x in (50, 350)] + [_line(200, 700, 200, 680)]
        words = [_say(55, 686, "A"), _say(205, 686, "B")]
        words += [_say(150, 666, "one long line of text here"), _say(150, 646, "and one more line of text")]
        assert refused("\n".join(lines + words)) == {"most cells are merged"}

    def test_a_line_that_ends_in_a_cell_with_text(self, refused):
        lines = _long_lines([50, 150, 250, 350], [700, 680, 660])
        lines = lines[:-3] + [_line(150, 690, 150, 660), _line(250, 700, 250, 680), lines[-1]]
        lines += [_line(150, 690, 250, 690)]
        words = [_say(55, 684, "A"), _say(255, 684, "C"), _say(55, 666, "1"), _say(155, 666, "2"), _say(255, 666, "3")]
        assert "a line ends inside a cell with text" in refused("\n".join(lines + words))

    def test_a_row_above_the_lines_is_not_lost(self, refused):
        above = [_say(55 + 100 * n, 706, word, 9) for n, word in enumerate(("Region", "Units", "Price"))]
        assert refused("\n".join([_table(ROWS[1:]), *above])) == {"a row next to it has no lines"}

    def test_a_row_below_the_lines_is_not_lost(self, refused):
        below = [_say(55 + 100 * n, 626, word, 9) for n, word in enumerate(("East", "7", "12"))]
        assert refused("\n".join([_table(ROWS), *below])) == {"a row next to it has no lines"}

    def test_a_caption_and_a_note_are_no_rows(self, page):
        around = [_say(50, 706, "Table 1. Sales by region, all of them"), _say(50, 628, "Source: our own books")]
        chunks = page("\n".join([_table(ROWS), *around]))
        assert _tables(chunks) == [ROWS]
        assert _texts(chunks) == ["Table 1. Sales by region, all of them\nSource: our own books"]

    def test_names_beside_the_name_of_a_group(self, page):
        rows = [["Teramo", "", "", ""], *([["", name, "", str(n)] for n, name in enumerate(["Atri", "Pineto", "Tossicia"])])]
        rows = [*rows, ["", "Valle", "x", "7"], ["", "Nereto", "", "9"]]
        found = _tables(page(_table(rows)))
        assert found == [[[*"\t".join(row).rstrip("\t").split("\t")] for row in rows]]

    @pytest.mark.parametrize("more", [[], [(60, 310), (110, 310), (160, 310), (210, 310)]])
    def test_words_here_and_there_in_a_drawn_grid(self, refused, more):
        xs, ys = list(range(50, 451, 50)), list(range(700, 299, -50))
        words = [_say(255, 510, "P1"), _say(355, 410, "P2"), _say(405, 510, "P3")]
        words += [_say(x, y, "P") for x, y in more]
        assert refused("\n".join([*_long_lines(xs, ys), *words])) == {
            "none of its first rows and columns has labels"
        }

    def test_a_frame_around_text(self, page):
        chunks = page("\n".join([_box(50, 640, 350, 700), _say(60, 670, "A note in a frame.")]))
        assert [chunk["section_type"] for chunk in chunks] == ["text"]

    def test_a_page_of_columns_between_two_lines(self, refused):
        lines = [_line(50, y, 550, y) for y in (700, 500)] + [_line(300, 700, 300, 500)]
        words = [_say(x, 690 - 12 * n, "words of a column of text", 9) for x in (60, 310) for n in range(12)]
        assert refused("\n".join(lines + words)) == {"it has text in one row only"}

    def test_words_that_run_slanted_over_a_table_stay_outside(self, page):
        mark = "BT /F1 30 Tf .7 .7 -.7 .7 120 630 Tm (DRAFT) Tj ET"
        chunks = page(_table(ROWS) + "\n" + mark)
        assert _tables(chunks) == [ROWS]
        assert "".join(_texts(chunks)[0].split()) == "DRAFT"


class TestLimits:
    def test_too_many_lines(self, refused, monkeypatch):
        monkeypatch.setattr(_pdf_tables, "_MAX_LINES", 3)
        assert refused(_table(ROWS)) == {"the page has more than 3 lines"}

    def test_too_many_cells(self, refused, monkeypatch):
        monkeypatch.setattr(_pdf_tables, "_MAX_CELLS", 15)  # 4 lines x 4 lines
        assert refused(_table(ROWS)) == {"it has more than 15 cells"}

    def test_a_table_at_the_limits_is_read(self, page, monkeypatch):
        monkeypatch.setattr(_pdf_tables, "_MAX_LINES", 4)
        monkeypatch.setattr(_pdf_tables, "_MAX_CELLS", 16)
        assert _tables(page(_table(ROWS))) == [ROWS]

    @pytest.mark.parametrize(
        "drawing",
        [
            # Steps: each line that is dropped frees the next one.
            [
                part
                for n in range(180)
                for part in (
                    _line(5 + n * 3.3, 5 + n * 4, 8.3 + n * 3.3, 5 + n * 4),
                    _line(8.3 + n * 3.3, 5 + n * 4, 8.3 + n * 3.3, 9 + n * 4),
                )
            ],
            [_line(0, y * 3.1, 612, y * 3.1) for y in range(250)]
            + [_line(x * 3.2, 0, x * 3.2, 790) for x in range(190)],
            [_box(x * 4, y * 4, x * 4 + 0.5, y * 4 + 0.5, "f") for x in range(100) for y in range(100)],
        ],
        ids=["steps", "a fine net", "dots"],
    )
    def test_a_crafted_drawing_ends_soon(self, page, drawing):
        begin = time.perf_counter()
        page("\n".join([*drawing, _say(10, 10, "a", 4), _say(100, 120, "b", 4)]))
        assert time.perf_counter() - begin < 30


class TestOptions:
    @pytest.fixture
    def path(self, tmp_path):
        return _pdf_file(tmp_path / "a.pdf", _table(ROWS))

    @pytest.mark.parametrize("value", ["text", None, True, "Lines"])
    def test_an_unknown_value_is_refused(self, path, value):
        with pytest.raises(ValueError, match="tables must be one of"):
            PDFReader(input_path=path, tables=value)

    @pytest.mark.parametrize(
        "setting", [{"prefer_backend": "pypdf"}, {"pdfminer_ties": "pdfminer"}]
    )
    def test_settings_that_read_no_lines(self, path, setting):
        with pytest.raises(ValueError, match=f"{next(iter(setting))}=.*tables='auto'"):
            PDFReader(input_path=path, tables="lines", **setting)
        if "prefer_backend" in setting:
            pytest.importorskip("pypdf")
        chunks = list(PDFReader(input_path=path, tables="auto", **setting).get_raw_chunks())
        assert chunks == list(PDFReader(input_path=path, **setting).get_raw_chunks())
        assert [chunk["section_type"] for chunk in chunks] == ["text"]

    def test_auto_reads_tables_where_it_can(self, path):
        lines, auto = (
            list(PDFReader(input_path=path, tables=value).get_raw_chunks()) for value in ("lines", "auto")
        )
        assert auto == lines
        assert _tables(auto) == [ROWS]

    @pytest.mark.parametrize("backend", ["pdfminer"])
    def test_the_other_settings_work_with_it(self, path, backend):
        assert _tables(_read(path, prefer_backend=backend)) == [ROWS]
        assert _tables(_read(path, pdfminer_rotated="pdfminer")) == [ROWS]
        assert _tables(_read(path, pdfminer_kwargs={"laparams": {"boxes_flow": None}})) == [ROWS]


def _hide_pdfminer(monkeypatch):
    def missing(self, page_number):
        raise ImportError("pdfminer.six is required")

    monkeypatch.setattr(_pdf._PdfminerPages, "text", missing)


class TestWithoutPdfminer:
    @pytest.fixture
    def path(self, tmp_path):
        pytest.importorskip("pypdf")
        return _pdf_file(tmp_path / "a.pdf", _table(ROWS), _say(50, 700, "Second."))

    def test_lines_says_that_it_is_missing(self, path, monkeypatch):
        _hide_pdfminer(monkeypatch)
        with pytest.raises(ImportError, match=r"pdfminer\.six is required"):
            list(PDFReader(input_path=path, tables="lines").get_raw_chunks())

    def test_auto_reads_the_text(self, path, monkeypatch, caplog):
        _hide_pdfminer(monkeypatch)
        with caplog.at_level(logging.INFO, logger=_pdf.logger.name):
            chunks = list(PDFReader(input_path=path, tables="auto").get_raw_chunks())
        assert [chunk["section_type"] for chunk in chunks] == ["text", "text"]
        (record,) = (r for r in caplog.records if "no table could be looked for" in r.getMessage())
        assert record.levelno == logging.INFO
        assert "on 2 page(s) of a.pdf (pages 0-1)" in record.getMessage()

    @pytest.mark.parametrize(("value", "level"), [("lines", logging.WARNING), ("auto", logging.INFO)])
    def test_a_page_that_only_pypdf_reads_is_named(self, path, monkeypatch, caplog, value, level):
        text = _pdf._PdfminerPages.text

        def fails_on_the_first(self, page_number):
            found = text(self, page_number)
            if page_number == 0:
                self.tables = []
                return None
            return found

        monkeypatch.setattr(_pdf._PdfminerPages, "text", fails_on_the_first)
        with caplog.at_level(logging.INFO, logger=_pdf.logger.name):
            chunks = list(PDFReader(input_path=path, tables=value).get_raw_chunks())
        assert [chunk["section_type"] for chunk in chunks] == ["text", "text"]
        assert "120" in chunks[0]["text"]
        (record,) = (r for r in caplog.records if "no table could be looked for" in r.getMessage())
        assert (record.levelno, "on 1 page(s) of a.pdf (pages 0)" in record.getMessage()) == (level, True)

    def test_a_page_that_fails_does_not_repeat_the_table_before_it(self, path, monkeypatch):
        extract = _pdf._stable_extract_pages

        def breaks_at_the_second(*args, **options):
            for laid_out in extract(*args, **options):
                if laid_out.pageid == 2 or options["page_numbers"]:
                    raise RuntimeError("damaged")
                yield laid_out

        monkeypatch.setattr(_pdf, "_stable_extract_pages", breaks_at_the_second)
        chunks = list(PDFReader(input_path=path, tables="lines").get_raw_chunks())
        assert [(chunk["page_number"], chunk["section_type"]) for chunk in chunks] == [(0, "table"), (1, "text")]

    def test_nothing_is_said_when_pdfminer_read_every_page(self, path, caplog):
        with caplog.at_level(logging.INFO, logger=_pdf.logger.name):
            list(PDFReader(input_path=path, tables="lines").get_raw_chunks())
        assert "no table could be looked for" not in caplog.text
        assert "1 table chunk(s)" in caplog.text


class TestWithOcr:
    """A page read with OCR has its tables in the OCR text."""

    @pytest.fixture
    def seen(self, monkeypatch):
        """Record what the policy sees, and give every page the same OCR text."""
        layers = []

        def read(self, page_number):
            return "OCR text of the page", 0.9

        wants = _pdf._PageOcr.wants

        def record(self, page_number, text):
            layers.append(text)
            return wants(self, page_number, text)

        monkeypatch.setattr(_pdf._PageOcr, "read", read)
        monkeypatch.setattr(_pdf._PageOcr, "wants", record)
        return layers

    def test_a_page_that_is_only_a_table_is_no_scan(self, tmp_path, seen):
        path = _pdf_file(tmp_path / "a.pdf", _table(ROWS))
        chunks = list(PDFReader(input_path=path, tables="lines", ocr="auto").get_raw_chunks())
        assert _tables(chunks) == [ROWS]
        assert len(chunks) == 1
        assert seen == ["Region\tUnits\tPrice\nNorth\t120\t3.50\nSouth\t95\t4.10"]

    def test_the_ocr_text_replaces_the_tables_too(self, tmp_path, seen):
        path = _pdf_file(tmp_path / "a.pdf", _say(50, 730, "Before.") + "\n" + _table(ROWS))
        (chunk,) = PDFReader(input_path=path, tables="lines", ocr="always").get_raw_chunks()
        assert (chunk["text"], chunk["ocr_engine"]) == ("OCR text of the page", "tesseract")
        assert seen[0].startswith("Before.\nRegion\tUnits")


class TestReport:
    def test_a_page_that_is_only_a_table_counts_as_read(self, tmp_path):
        path = _pdf_file(tmp_path / "a.pdf", _table(ROWS), "")
        reader = PDFReader(input_path=path, tables="lines")
        list(reader.get_raw_chunks())
        assert (reader.coverage.read, reader.coverage.empty) == (1, 1)

    def test_the_text_limit_holds_for_tables(self, tmp_path):
        path = _pdf_file(tmp_path / "a.pdf", _table(ROWS))
        reader = PDFReader(input_path=path, tables="lines", max_text_chars=10)
        with pytest.raises(ValueError, match="max_text_chars"):
            list(reader.get_documents())


class TestGeometry:
    """The parts that many pages would be needed to show."""

    Line = _pdf_tables._Line

    def test_turning_back_and_forth(self):
        box = (1, 2, 30, 40)
        turned = [_pdf_tables._turned(box, turn) for turn in range(4)]
        assert turned == [(1, 2, 30, 40), (2, -30, 40, -1), (-30, -40, -1, -2), (-40, 1, -2, 30)]
        for turn, seen in enumerate(turned):
            assert _pdf_tables._turned(seen, (4 - turn) % 4) == box

    @pytest.mark.parametrize(
        ("other", "answer"),
        [((5, 8), True), ((8, 12), True), ((8.1, 12), False), ((20, 30), False), ((5, 5), True), ((11, 11), False)],
    )
    def test_half_of_the_shorter_span_is_shared(self, other, answer):
        assert _pdf_tables._share_half(0, 10, *other) is answer
        assert _pdf_tables._share_half(*other, 0, 10) is answer

    def test_the_dots_of_a_line_tell_its_place(self):
        """A line of dots at 50 crosses three others, whose dots stand at 48.5 and 51.5 too."""
        dots = [_pdf_tables._Line(50, y, y + 1) for y in range(0, 100, 2)]
        dots += [_pdf_tables._Line(x, y, y + 1.2) for x in (48.5, 51.5) for y in (0, 50, 98)]
        joined, loose = _pdf_tables._joined(dots)
        assert (joined, loose) == ([(50, 0, 99.2, True)], [])

    def test_a_letter_written_from_the_top_down_keeps_its_box(self):
        class Char:
            bbox, matrix, adv = (10, 20, 19, 29), (1, 0, 0, 1, 14.5, 29), -9

        assert _pdf_tables._box(Char, 0) == Char.bbox
        Char.adv = 9
        assert _pdf_tables._box(Char, None) == Char.bbox
        assert _pdf_tables._box(Char, 0) == pytest.approx((10, 27.2, 19, 36.2))
        Char.matrix = (-1, 0, 0, -1, 14.5, 29)
        assert _pdf_tables._box(Char, 2) == pytest.approx((10, 21.8, 19, 30.8))

    def test_lines_are_joined_within_the_tolerance(self):
        line = self.Line
        joined, loose = _pdf_tables._joined(
            [line(100, 0, 50), line(103, 53, 90), line(103.1, 0, 20), line(100, 94, 96), line(50, 7, 10)]
        )
        # The longest of a group gives the place; two that are 3.1 apart, or
        # have a gap of 4, stay two; what is 3 long or shorter is no line.
        assert joined == [line(100, 0, 90), line(103.1, 0, 20)]
        assert loose == []

    def test_a_side_of_an_area_counts_only_with_company(self):
        line = self.Line
        alone, beside = line(100, 0, 50, False), line(101, 50, 90, False)
        assert _pdf_tables._joined([alone]) == ([], [line(100, 0, 50)])
        assert _pdf_tables._joined([alone, beside]) == ([line(100, 0, 90)], [])
        assert _pdf_tables._joined([alone, line(102, 10, 20)]) == ([line(102, 0, 50)], [])

    @pytest.mark.parametrize(
        ("letters", "drawn", "text"),
        [("ab", [70, 10], "b a"), ("\u05d0\u05d1", [70, 10], "\u05d0 \u05d1"), ("\u05d0\u05d1", [10, 70], "\u05d0 \u05d1")],
    )
    def test_words_written_from_right_to_left_keep_their_order(self, letters, drawn, text):
        class Char:
            def __init__(self, letter):
                self.get_text = lambda: letter

        words = [_pdf_tables._Word([Char(c)], (x, 0, x + 9, 9), 0) for c, x in zip(letters, drawn)]
        assert _pdf_tables._text(words) == text

    def test_a_grid_drops_lines_that_are_no_side_of_a_cell(self):
        line = self.Line
        level = [line(0, 0, 100), line(20, 0, 100), line(10, 0, 30)]
        upright = [line(x, 0, 20) for x in (0, 50, 100)]
        grid = _pdf_tables._Grid(level, upright)
        assert (grid.rows, grid.columns) == ([20, 0], [0, 50, 100])
        assert grid.cells == [(0, 0, 0, 0), (0, 0, 1, 1)]

    def test_lines_that_close_nothing_are_no_grid(self):
        line = self.Line
        with pytest.raises(ValueError, match="close no cells"):
            _pdf_tables._Grid([line(0, 0, 10), line(20, 90, 100)], [line(50, 0, 20)])

    def test_a_slightly_slanted_line_is_level_and_a_curve_is_not(self):
        layout = pytest.importorskip("pdfminer.layout")
        curves = [
            layout.LTLine(1, (0, 0), (300, 5), True),
            layout.LTLine(1, (0, 0), (100, 30), True),
            layout.LTCurve(1, [(0, 0), (50, 0), (50, 40), (90, 80)], True),
        ]
        level, upright, strokes = _pdf_tables._drawn_lines(curves)
        assert [tuple(found[:3]) for found in level] == [(2.5, 0, 300), (0, 0, 50)]
        assert [tuple(found[:3]) for found in upright] == [(50, 0, 40)]
        assert strokes == [((0, 0), (100, 30)), ((50, 40), (90, 80))]

    @pytest.mark.parametrize(
        ("before", "after", "joint"),
        [("", "a", ""), ("a", "b", " "), ("single-", "thread", ""), ("1 -", "2", " "), ("7-", "a", " "),
         ("exam\u00ad", "ple", ""), ("a\u2010", "b", ""), ("\u6700", "\u5927", ""), ("\u6700", "a", " ")],
    )
    def test_what_stands_between_two_lines_of_a_cell(self, before, after, joint):
        assert _pdf_tables._joint(before, after) == joint
