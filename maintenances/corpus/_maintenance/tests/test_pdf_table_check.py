"""
Tests for maintenances/corpus/_maintenance/tools/pdf_table_check.py.

The reader is a function of the test and the width of a letter is a constant,
so these tests need no scikit-plots build and no pdfminer.six.
Run: ``python -B maintenances/corpus/_maintenance/tests/test_pdf_table_check.py``.
"""

from __future__ import annotations

import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
import zlib
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree

TOOL = Path(__file__).resolve().parents[1] / "tools" / "pdf_table_check.py"
SPEC = importlib.util.spec_from_file_location("pdf_table_check", TOOL)
assert SPEC is not None and SPEC.loader is not None
check = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = check
SPEC.loader.exec_module(check)


def _width(text: str, size: float) -> float:
    return len(text) * size / 2


def _page(seed: int, style=None):
    return check.random_page(seed, style, _width)


def _said(stream: str) -> str:
    """Return the letters of a content stream, without spaces."""
    texts = re.findall(r"Td \((.*)\) Tj", stream)
    joined = "".join(texts).replace("\\(", "(").replace("\\)", ")")
    return "".join(joined.split())


class RandomPage(unittest.TestCase):
    def test_a_seed_gives_the_same_page_each_time(self):
        self.assertEqual(_page(5), _page(5))
        self.assertNotEqual(_page(5), _page(6))

    def test_seeds_draw_every_style_and_a_style_can_be_named(self):
        drawn = {_page(seed).settings["style"] for seed in range(80) if _page(seed)}
        self.assertEqual(drawn, set(check.STYLES))
        for style in check.STYLES:
            page = next(filter(None, (_page(seed, style) for seed in range(9))))
            self.assertEqual(page.settings["style"], style)

    def test_the_rows_hold_what_the_page_says(self):
        for seed in range(60):
            page = _page(seed)
            if page is None:
                continue
            around = page.stream.count(f"({check._PARAGRAPH})")
            letters = "".join("".join(page.rows).split()) + "".join(check._PARAGRAPH.split()) * around
            self.assertEqual(sorted(_said(page.stream)), sorted(letters), seed)

    def test_there_are_two_rows_and_two_columns_with_text(self):
        for seed in range(60):
            page = _page(seed)
            if page is not None:
                self.assertGreater(len(page.rows), 1)
                self.assertTrue(any("\t" in row for row in page.rows))

    def test_rows_that_only_the_text_shows_begin_and_end_with_a_cell(self):
        for style in check._BY_TEXT:
            for seed in range(30):
                page = _page(seed, style)
                if page is None:
                    continue
                self.assertEqual(page.settings["merged"], 0)
                for row in page.rows:
                    cells = row.split("\t")
                    self.assertTrue(cells[0] and cells[-1])

    def test_wrapped_lines_have_room(self):
        lines = check._wrap("aa bb cc dddddddd e".split(), 25, 10, _width)
        self.assertEqual(lines, ["aa bb", "cc", "dddddddd", "e"])


class WritePdf(unittest.TestCase):
    def test_the_table_of_objects_points_at_them(self):
        with tempfile.TemporaryDirectory() as folder:
            data = check.write_pdf(Path(folder) / "a.pdf", _page(3)).read_bytes()
        self.assertTrue(data.startswith(b"%PDF-1.4"))
        start = int(data.split(b"startxref\n")[1].split(b"\n")[0])
        self.assertTrue(data[start:].startswith(b"xref\n0 6\n"))
        places = [int(line[:10]) for line in data[start:].split(b"\n")[3:8]]
        for number, place in enumerate(places, 1):
            self.assertTrue(data[place:].startswith(b"%d 0 obj" % number))
        stream = data.split(b"stream\n")[1].split(b"\nendstream")[0]
        self.assertEqual(zlib.decompress(stream).decode("latin-1"), _page(3).stream)
        self.assertIn(b"/Rotate %d " % _page(3).rotate, data)


def _part(text, header=""):
    """Return the chunk of a table, or of its part on one page."""
    return {"text": text, "section_type": "table", "table_index": 0, "header": header}


def _chunks(page, text="Around.", rows=None):
    return [{"text": text, "section_type": "text"}, _part("\n".join(page.rows if rows is None else rows))]


class Judge(unittest.TestCase):
    page = check.Page("", 0, ["A\tB", "1\t2"], {})
    plain = [{"text": "Around.\nA\nB\n1\n2", "section_type": "text"}]

    def test_each_answer(self):
        judge = check.judge
        self.assertEqual(judge(self.page, self.plain, _chunks(self.page)), "right")
        moved = _chunks(self.page, rows=["A\tB", "2\t1"])
        self.assertEqual(judge(self.page, self.plain, moved), "wrong")
        self.assertEqual(judge(self.page, self.plain, self.plain), "none")
        twice = [*self.plain, _chunks(self.page)[1]]
        self.assertEqual(judge(self.page, self.plain, twice), "characters")
        lost = _chunks(self.page, text="")
        self.assertEqual(judge(self.page, self.plain, lost), "characters")


class Run(unittest.TestCase):
    """Reads the pages with a stand-in that knows the answer, or changes it."""

    def _read(self, change=lambda rows: rows, seen=None):
        def read(path, tables):
            stream = zlib.decompress(path.read_bytes().split(b"stream\n")[1].split(b"\nendstream")[0])
            page = next(p for p in map(_page, range(40)) if p and p.stream == stream.decode("latin-1"))
            if seen is not None:
                seen.append(tables)
            rows = change(list(page.rows))
            if tables == "off":
                return [{"text": "\n".join(page.rows), "section_type": "text"}]
            return [_part("\n".join(rows))]

        return read

    def test_right_answers(self):
        seen = []
        result = check.run(0, 20, read=self._read(seen=seen), width=_width)
        self.assertEqual(result["right"] + result["no_table"], 20)
        self.assertEqual((result["wrong"], result["none"], result["characters"]), (0, 0, 0))
        self.assertEqual(result["examples"], [])
        self.assertEqual(sum(sum(v.values()) for v in result["by_style"].values()), result["right"])
        self.assertEqual(set(seen), {"off", "lines"})

    def test_wrong_answers_are_counted_and_shown(self):
        result = check.run(0, 40, show=2, read=self._read(lambda rows: rows[::-1]), width=_width)
        self.assertGreater(result["wrong"], 20)
        self.assertGreater(result["wrong_without_frame"], 0)
        self.assertEqual(result["right"], 0)
        self.assertEqual(len(result["examples"]), 2)
        self.assertEqual(set(result["examples"][0]) >= {"seed", "answer", "right", "found"}, True)

    def test_a_lost_row(self):
        result = check.run(0, 5, read=self._read(lambda rows: rows[:-1]), width=_width)
        self.assertEqual(result["characters"] + result["no_table"], 5)


class Characters(unittest.TestCase):
    def test_what_is_lost_or_doubled(self):
        plain = [{"text": "a b b", "section_type": "text"}]
        self.assertEqual(check.changed_characters(plain, [_part("b\tb\na")]), {})
        self.assertEqual(check.changed_characters(plain, [_part("b\ta")]), {"b": 1})
        self.assertEqual(check.changed_characters(plain, [_part("b\tb\na\ta")]), {"a": 1})

    def test_a_later_page_has_the_header_again(self):
        plain = [{"text": "H 1", "section_type": "text"}, {"text": "2", "section_type": "text"}]
        first, second = _part("H\n1", "H"), _part("H\n2", "H")
        self.assertEqual(check.changed_characters(plain, [first, second]), {})
        printed = [plain[0], {"text": "H 2", "section_type": "text"}]
        self.assertEqual(check.changed_characters(printed, [first, second]), {})
        other = {**second, "table_index": 1}  # a table of its own has no header from elsewhere
        self.assertEqual(check.changed_characters(plain, [first, other]), {"H": 1})


class Files(unittest.TestCase):
    """Files that somebody has: real ones are not here, so the reader is a function of the test."""

    def _folder(self, *names):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name in names:
            path = Path(folder.name) / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"")
        return Path(folder.name)

    def test_each_file_of_a_folder_once_and_in_order(self):
        folder = self._folder("b.pdf", "sub/a.PDF", "c.txt")
        files = [folder / "b.pdf", folder / "sub" / "a.PDF"]
        self.assertEqual(check.pdf_files([folder, folder / "b.pdf"]), files)
        self.assertEqual(check.pdf_files([Path("x.dat")]), [Path("x.dat")])

    def test_a_table_against_that_of_another_reader(self):
        part = {**_part("Long name\tB\n1\t\t2", "Long name\tB"), "bbox": (0, 0, 100, 50)}
        rows = [["Long\nname", None, "B"], ["1", None, "2"]]
        near, far = (2, 0, 100, 52), (0, 60, 100, 110)
        cases = [
            ([(near, rows)], False, "same"),
            ([(far, [["x"]]), (near, rows)], False, "same"),
            ([(near, [["Long name", "B"], ["2", "1"]])], False, "differs"),
            ([(far, rows)], False, "not there"),
            ([], False, "not there"),
            ([(near, rows[1:])], False, "differs"),
            ([(near, rows[1:])], True, "same"),  # its header is on an earlier page
            ([(near, rows)], True, "same"),
        ]
        for others, is_later, answer in cases:
            self.assertEqual(check.compare(part, is_later, others), answer, (others, is_later))

    def test_what_a_run_tells(self):
        text = [{"text": "A B 1 2", "section_type": "text", "page_number": 0}]
        table = [{**_part("A\tB\n1\t2"), "page_number": 0, "bbox": (0, 0, 9, 9)}]
        there = {
            "good": (text, table),
            "none": (text + [{**text[0], "page_number": 1}],) * 2,
            "lost": (text, [{**table[0], "text": "A\tB"}]),
            "broken": (OSError("cut off"), None),
            "worse": (text, ValueError("no")),
        }

        def read(path, tables):
            answer = there[path.name][tables == "lines"]
            if isinstance(answer, Exception):
                raise answer
            return answer

        asked = []

        def others(path, pages):
            asked.append((path.name, list(pages)))
            return {0: [((0, 0, 9, 9), [["A", "B"], ["1", "2"]])]}

        result = check.read_files(map(Path, there), others, read)
        self.assertEqual([result[k] for k in ("files", "pages", "tables")], [3, 4, 2])
        self.assertEqual(result["unreadable"], {"broken": "OSError: cut off"})
        self.assertEqual(result["errors"], {"worse": "ValueError: no"})
        self.assertEqual(result["characters"], {"lost": {"1": 1, "2": 1}})
        self.assertEqual(asked, [("good", [0]), ("lost", [0])])
        self.assertEqual([one["compared"] for one in result["found"]], ["same", "differs"])
        self.assertEqual(result["found"][0]["text"], "A\tB\n1\t2")
        self.assertNotIn("compared", check.read_files([Path("good")], None, read)["found"][0])

    def test_a_table_over_two_pages_is_one(self):
        chunks = [{**_part("H\n1", "H"), "page_number": 0}, {**_part("H\n2", "H"), "page_number": 1}]
        result = check.read_files([Path("a")], None, lambda *_: chunks)
        self.assertEqual((result["tables"], len(result["found"])), (1, 2))

    def test_the_place_of_a_table_of_pdfplumber(self):
        table = mock.Mock(bbox=(10, 20, 110, 70), extract=lambda: [["A"]])
        page = mock.Mock(height=800, find_tables=lambda: [table])
        opened = mock.MagicMock()
        opened.__enter__.return_value.pages = {3: page}
        with mock.patch.dict(sys.modules, pdfplumber=mock.Mock(open=lambda path: opened)):
            found = check.pdfplumber_tables(Path("a.pdf"), [3])
        self.assertEqual(found, {3: [((10, 730, 110, 780), [["A"]])]})


class SourcePages(unittest.TestCase):
    """The pages that programs turn into PDF files."""

    rows = [["A", "B & <C>", None], ["1", "", "3"]]

    def test_a_covered_place_widens_the_cell_before_it(self):
        self.assertEqual(check._cells(self.rows[0]), [("A", 1), ("B & <C>", 2)])
        self.assertEqual(check._cells(self.rows[1]), [("1", 1), ("", 1), ("3", 1)])

    def test_web_page(self):
        page = check.web_page(self.rows, check.CellStyle("padding:1pt", "color:red", "width:9px"))
        self.assertIn("<th colspan=1>A</th><th colspan=2>B &amp; &lt;C&gt;</th></tr>", page)
        self.assertIn("<tr><td colspan=1>1</td><td colspan=1></td><td colspan=1>3</td></tr>", page)
        self.assertIn("width:9px}td,th{padding:1pt}th{color:red}", page)

    def test_office_page_is_xml_with_the_cells_and_their_styles(self):
        style = check.CellStyle("border:1pt solid #000000;padding:4pt", "border:2pt solid #ff0000")
        root = ElementTree.fromstring(check.office_page(self.rows, style))
        name = "{urn:oasis:names:tc:opendocument:xmlns:%s:1.0}%s"
        cells = [
            (cell.get(name % ("table", "style-name")), cell.get(name % ("table", "number-columns-spanned")),
             "".join(cell.itertext()))
            for cell in root.iter(name % ("table", "table-cell"))
        ]
        self.assertEqual(
            cells, [("th", "1", "A"), ("th", "2", "B & <C>"), ("td", "1", "1"), ("td", "1", ""), ("td", "1", "3")]
        )
        self.assertEqual(len(list(root.iter(name % ("table", "covered-table-cell")))), 1)
        looks = {
            one.get(name % ("style", "name")): one[0].attrib for one in root.iter(name % ("style", "style"))
        }
        look = name % ("xsl-fo-compatible", "%s")
        self.assertEqual(looks["td"], {look % "border": "1pt solid #000000", look % "padding": "4pt"})
        self.assertEqual(looks["th"], {look % "border": "2pt solid #ff0000", look % "padding": "4pt"})

    def test_latex_page(self):
        rows = [["A", "B", None], ["1", "2", "3"], ["4", "5", "6"]]
        page = check.latex_page(rows, check.LatexStyle(("|", "|", "|"), (True, False)))
        self.assertIn(r"\begin{tabular}{|p{2cm}|p{2cm}|p{2cm}|}\hline", page)
        self.assertIn("A & \\multicolumn{2}{l|}{B} \\\\\\hline\n1 & 2 & 3 \\\\\n4 & 5 & 6 \\\\\\hline\n", page)
        page = check.latex_page(rows, check.LatexStyle(("", "", ""), (False, True)))
        self.assertIn(r"\begin{tabular}{p{2cm}p{2cm}p{2cm}}" + "\n", page)
        self.assertIn("{l}{B} \\\\\\hline\n1 & 2 & 3 \\\\\\hline\n4 & 5 & 6 \\\\\n", page)

    def test_every_style_uses_what_open_document_knows(self):
        for name, style in check.CELL_STYLES.items():
            for rule in filter(None, f"{style.cell};{style.header}".split(";")):
                self.assertRegex(rule, r"^(border(-top|-bottom)?|padding|background-color):[^:]+$", name)
        for style, table in check.KNOWN:
            self.assertIn(style, check.CELL_STYLES)
            self.assertIn(table, check.TABLES)


class Programs(unittest.TestCase):
    """The programs are functions of the test."""

    def _run(self, found, programs=("browser",)):
        """Give each page the raw chunks of ``found(rows)``, or no file for ``None``."""
        pages = []

        def make(program, path, text, folder):
            pages.append((program, path, text))
            rows = self.tables[(len(pages) - 1) % len(self.tables)]
            return None if found(rows) is None else rows

        def read(rows, tables):
            lines = ["\t".join(cell or "" for cell in row).rstrip("\t") for row in rows]
            kind = {"section_type": "text", "text": "\n".join(lines)}
            return [kind if tables == "off" else _part("\n".join(found(lines)))]

        result = check.run_programs({name: f"/bin/{name}" for name in programs}, make, read)
        return pages, result

    tables = list(check.TABLES.values())

    def test_each_program_gets_the_pages_in_its_form(self):
        pages, found = self._run(lambda rows: rows, ("browser", "LibreOffice", "LaTeX"))
        starts = {program: text[:9] for program, _, text in pages}
        self.assertEqual(
            starts, {"browser": "<!DOCTYPE", "LibreOffice": "<?xml ver", "LaTeX": "\\document"}
        )
        self.assertEqual({path for _, path, _ in pages}, {"/bin/browser", "/bin/LibreOffice", "/bin/LaTeX"})
        cells, latex = len(check.CELL_STYLES), len(check.LATEX_STYLES)
        self.assertEqual(len(found), len(self.tables) * (2 * cells + latex))

    def test_an_answer_is_held_against_that_of_the_style(self):
        _, found = self._run(lambda rows: rows)
        self.assertEqual({one["answer"] for one in found}, {"right"})
        for one in found:
            expected = check.KNOWN.get((one["style"], one["table"]), check.CELL_STYLES[one["style"]].answer)
            self.assertEqual(one["ok"], expected == "right", one)
        _, found = self._run(lambda rows: rows[::-1])
        self.assertEqual({one["answer"] for one in found}, {"wrong"})
        self.assertEqual(sum(one["ok"] for one in found), len(check.KNOWN))

    def test_a_program_that_makes_no_file_is_no_success(self):
        _, found = self._run(lambda rows: None)
        self.assertEqual({(one["answer"], one["ok"]) for one in found}, {("not made", False)})

    def test_convert_starts_the_program_and_returns_the_file(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for program, suffix in (("browser", "html"), ("LibreOffice", "fodt"), ("LaTeX", "tex")):
                (folder / "page.pdf").write_text("of the page before")
                seen = []

                def start(command, seen=seen, **options):
                    self.assertFalse((folder / "page.pdf").exists())
                    seen.append(command)
                    (folder / "page.pdf").write_text("new")

                with mock.patch.object(check.subprocess, "run", start):
                    out = check.convert(program, "/bin/it", "the page", folder)
                self.assertEqual(out.read_text(), "new")
                self.assertEqual(seen[0][0], "/bin/it")
                self.assertTrue(seen[0][-1].endswith(f"page.{suffix}"))
                self.assertEqual((folder / f"page.{suffix}").read_text(), "the page")

    def test_convert_without_a_file(self):
        late = mock.Mock(side_effect=check.subprocess.TimeoutExpired("it", 1))
        with tempfile.TemporaryDirectory() as folder:
            for run in (mock.Mock(), late):
                with mock.patch.object(check.subprocess, "run", run):
                    self.assertIsNone(check.convert("wkhtmltopdf", "/bin/it", "", Path(folder)))
                self.assertEqual(run.call_count, 1)

    def test_installed_takes_the_first_name_that_is_there(self):
        there = {"chromium": "/a/chromium", "chrome": "/a/chrome", "pdflatex": "/b/pdflatex"}
        with mock.patch.object(check.shutil, "which", there.get):
            self.assertEqual(check.installed(), {"browser": "/a/chromium", "LaTeX": "/b/pdflatex"})


class CommandLine(unittest.TestCase):
    def _main(self, *argv, **replace):
        kept = {name: getattr(check, name) for name in replace}
        out = io.StringIO()
        try:
            for name, value in replace.items():
                setattr(check, name, value)
            with redirect_stdout(out):
                code = check.main(list(argv))
        finally:
            for name, value in kept.items():
                setattr(check, name, value)
        return code, out.getvalue()

    def test_the_exit_code_says_whether_a_table_is_wrong(self):
        base = check.run(0, 0, width=_width)
        for name, code in (
            ("right", 0), ("wrong_without_frame", 0), ("no_table", 0), ("wrong", 1), ("none", 1), ("characters", 1),
        ):
            found = {**base, name: 1}
            self.assertEqual(self._main("run", run=lambda *a, found=found: found)[0], code, name)

    def test_the_options_reach_the_run(self):
        seen = []
        found = {**check.run(0, 0, width=_width), "by_style": {"thin": {"right": 2}}}
        found["examples"] = [{"seed": 1}]
        argv = ["run", "--first", "7", "--count", "3", "--style", "thin", "--show", "1"]
        _, out = self._main(*argv, run=lambda *args: seen.append(args) or found)
        self.assertEqual(seen, [(7, 3, "thin", 1)])
        self.assertIn("thin               right 2", out)
        self.assertIn('{"seed": 1}', out)

    def test_other_programs_keep_their_log(self):
        loggers = [check.logging.getLogger(name) for name in ("scikitplot", "pdfminer")]
        before = [logger.level for logger in loggers]
        seen = []

        def run(*_):
            seen.append([logger.level for logger in loggers])
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self._main("run", run=run)
        self.assertEqual(seen, [[check.logging.ERROR, check.logging.CRITICAL]])
        self.assertEqual([logger.level for logger in loggers], before)

    def test_json(self):
        empty = check.run(0, 0, width=_width)
        code, out = self._main("run", "--json", run=lambda *a: empty)
        self.assertEqual(json.loads(out), empty)

    def test_programs(self):
        one = {"program": "LaTeX", "style": "all lines", "table": "plain", "answer": "right", "ok": True}
        bad = {**one, "table": "wrapped", "answer": "none", "ok": False}
        there = {"LaTeX": "/bin/pdflatex"}
        for found, code in (([one], 0), ([one, bad], 1)):
            seen = []
            replace = {"installed": lambda: there, "run_programs": lambda p, f=found: seen.append(p) or f}
            got, out = self._main("programs", **replace)
            self.assertEqual((got, seen), (code, [there]))
            self.assertIn(f"LaTeX        1 of {len(found)} as expected", out)
            self.assertEqual("all lines / wrapped: none" in out, bool(code))
            got, out = self._main("programs", "--json", **replace)
            self.assertEqual((got, json.loads(out)), (code, found))
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self._main("programs", installed=dict), (2, ""))
        self.assertIn("none of these programs is installed: browser, LibreOffice", err.getvalue())

    def test_files(self):
        good = check.read_files([], None)
        table = {"file": "a.pdf", "page": 2, "text": "A\tB\n1\t2", "compared": "differs"}
        same = {**table, "page": 3, "compared": "same"}
        cases = [({}, 0), ({"unreadable": {"b.pdf": "cut"}}, 0), ({"errors": {"b.pdf": "cut"}}, 1)]
        cases += [({"characters": {"b.pdf": {"x": 1}}}, 1), ({"found": [table, same]}, 0)]
        for change, code in cases:
            found = {**good, **change}
            seen = []
            replace = {"read_files": lambda files, others, f=found: seen.append((files, others)) or f}
            got, out = self._main("files", "a.pdf", **replace)
            self.assertEqual((got, seen), (code, [([Path("a.pdf")], None)]), change)
            self.assertIn("0 files, 0 pages with text, 0 tables", out)
            for name in ("unreadable", "errors", "characters"):
                self.assertEqual(f"{name}: b.pdf: " in out, name in change)
            got, out = self._main("files", "a.pdf", "--json", **replace)
            self.assertEqual((got, json.loads(out)), (code, json.loads(json.dumps(found))))
        _, out = self._main("files", "a.pdf", **replace)
        self.assertIn("against pdfplumber: 1 differs, 1 same", out)
        self.assertIn("differs: a.pdf, page 2: 'A\\tB'", out)
        self.assertNotIn("page 3", out)

    def test_files_that_cannot_be_compared_or_are_not_there(self):
        empty = check.read_files([], None)
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self._main("files", folder), (2, ""))
            for there, code in ((None, 2), (True, 0)):
                seen = []
                with mock.patch.object(check.importlib.util, "find_spec", lambda name, t=there: t):
                    got, _ = self._main(
                        "files", "a.pdf", "--compare",
                        read_files=lambda *a: seen.append(a) or {**empty},
                    )
                self.assertEqual(got, code)
                self.assertEqual(seen, [([Path("a.pdf")], check.pdfplumber_tables)] if there else [])
        self.assertIn("there is no PDF file", err.getvalue())
        self.assertIn("needs pdfplumber", err.getvalue())

    def test_make_writes_the_page_of_a_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            path, page = Path(folder) / "one.pdf", _page(3)
            code, out = self._main("make", "3", "--out", str(path), random_page=lambda *_: page)
            self.assertEqual(code, 0)
            self.assertIn('"style"', out)
            self.assertTrue(path.read_bytes().startswith(b"%PDF"))
            code, out = self._main("make", "3", "--out", str(path), random_page=lambda *_: None)
            self.assertEqual((code, out), (1, "seed 3 gives no table\n"))


if __name__ == "__main__":
    unittest.main()
