"""
Tests for maintenances/corpus/_maintenance/tools/section_walk_benchmark.py.

The package is a stand-in, so these tests need no scikit-plots build.
Run: ``python -B maintenances/corpus/_maintenance/tests/test_section_walk_benchmark.py``.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

TOOL = Path(__file__).resolve().parents[1] / "tools" / "section_walk_benchmark.py"
SPEC = importlib.util.spec_from_file_location("section_walk_benchmark", TOOL)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bench
SPEC.loader.exec_module(bench)

GUIDE = {
    "tea/green.md": "# Green\n\nleaf\n\n## Mint\n\nfresh mint leaf\n",
    "pots/clay.rst": "# Clay\n\nleaf pot\n",
    "pots/empty.md": "\n",
    "pots/picture.txt": "# Not read\n",
}
QUESTIONS = [
    {"question": "mint", "file": "tea/green.md", "section": "Mint"},
    {"question": "leaf", "file": "pots/clay.rst", "section": "Clay"},
]


def _doc(file, text, *path):
    return SimpleNamespace(input_path=file, text=text, metadata={"heading_path": path})


class _Hits(list):
    """What a stand-in search returns: hits with ``doc``, best first."""


class StandIn:
    """The names of ``scikitplot.corpus`` that the tool uses, in a few lines."""

    markups: list = []

    @staticmethod
    def StructureChunkerConfig(markup):  # noqa: N802
        StandIn.markups.append(markup)
        return markup

    @staticmethod
    def StructureChunker(config):  # noqa: N802
        def chunk(text):
            parts, path = [], []
            for block in ("\n" + text).split("\n#")[1:]:
                head, _, body = ("#" + block).partition("\n")
                level = len(head) - len(head.lstrip("#"))
                path = [*path[: level - 1], head.lstrip("# ")]
                parts.append(
                    SimpleNamespace(text=body.strip(), metadata={"heading_path": tuple(path)})
                )
            return SimpleNamespace(chunks=parts)

        return SimpleNamespace(chunk=chunk)

    CorpusDocument = SimpleNamespace(
        create=lambda name, index, text, metadata: SimpleNamespace(
            input_path=name, text=text, metadata=metadata
        )
    )
    RetrievalConfig = staticmethod(lambda **options: options)

    class RetrievalIndex:
        def __init__(self, config):
            self.config = config

        def build(self, documents):
            self.documents = list(documents)

        def search(self, question):
            return _Hits(
                SimpleNamespace(doc=d) for d in self.documents if question in d.text.split()
            )

    class SectionRetriever:
        """Finds the same, the last one first, within ``max_chars``."""

        def __init__(self, index, max_chars, max_sections):
            self.index, self.max_chars = index, max_chars

        def retrieve(self, question, config=None):
            found = [hit.doc for hit in reversed(self.index.search(question))]
            if self.max_chars is not None:
                found = bench.cut(found, self.max_chars)
            return _Hits(SimpleNamespace(doc=d) for d in found)

    class LexicalRetriever:
        def __init__(self, index):
            self.index = index

        def retrieve(self, question, config):
            return self.index.search(question)

    @staticmethod
    def fuse_by_rank(results, top_k):
        seen = {id(hit.doc): hit for hits in results for hit in hits}
        return [(hit, 1.0, ()) for hit in seen.values()][:top_k]


class TestCounting(unittest.TestCase):
    def test_what_does_not_fit_is_left_out_and_the_next_is_tried(self):
        docs = [_doc("a", text) for text in ("x" * 5, "y" * 9, "z" * 3, "w")]
        self.assertEqual([d.text for d in bench.cut(docs, 8)], ["xxxxx", "zzz"])
        self.assertEqual([d.text for d in bench.cut(docs, 2)], ["w"])

    def test_only_the_innermost_title_of_the_right_file_counts(self):
        docs = [_doc("a.md", "", "Tea", "Mint"), SimpleNamespace(input_path="b.md", text="", metadata={})]
        self.assertTrue(bench.holds(docs, "a.md", "Mint"))
        self.assertFalse(bench.holds(docs, "a.md", "Tea"))
        self.assertFalse(bench.holds(docs, "b.md", "Mint"))
        self.assertFalse(bench.holds([], "a.md", "Mint"))

    def test_a_question_without_an_answer_is_named(self):
        docs = [_doc("a.md", "", "Mint")]
        questions = [
            {"question": "?", "file": "a.md", "section": "Mint"},
            {"question": "?", "file": "a.md", "section": "Gone"},
        ]
        self.assertEqual(bench.unknown_sections(docs, questions), ["a.md: Gone"])

    def test_each_question_is_asked_in_its_part_and_in_all(self):
        docs = [_doc("tea/a.md", "1234", "A"), _doc("pots/b.md", "12", "B")]
        questions = [
            {"question": "first", "file": "tea/a.md", "section": "A"},
            {"question": "last", "file": "pots/b.md", "section": "B"},
        ]
        asked = []

        def searches(documents):
            def first(question, limit):
                asked.append((question, len(documents), limit))
                return bench.cut(documents[:1], limit)

            return {"first": first}

        rows = bench.measure(docs, questions, searches, [3, 9])
        self.assertEqual(
            [(r["scope"], r["chars"], r["found"], r["mean_chars"]) for r in rows],
            [("own part", 3, 1, 1), ("own part", 9, 2, 3), ("whole guide", 3, 0, 0), ("whole guide", 9, 1, 4)],
        )
        self.assertEqual({r["questions"] for r in rows}, {2})
        self.assertEqual([n for _, n, _ in asked], [1, 1, 1, 1, 2, 2, 2, 2])


class TestCommandLine(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.guide = Path(folder.name, "guide")
        for name, text in GUIDE.items():
            path = self.guide / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        self.questions = Path(folder.name, "questions.json")
        self.questions.write_text(json.dumps(QUESTIONS), encoding="utf-8")
        StandIn.markups = []

    def run_tool(self, *options):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = bench.main(
                ["--guide", str(self.guide), "--questions", str(self.questions), *options],
                corpus=StandIn,
            )
        return code, out.getvalue(), err.getvalue()

    def test_the_rows_as_json(self):
        code, out, err = self.run_tool("--chars", "4", "99", "--json")
        rows = json.loads(out)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(sorted(StandIn.markups), ["markdown", "rst"])  # no .txt, no empty file
        found = {(r["scope"], r["chars"], r["search"]): r["found"] for r in rows}
        self.assertEqual(len(found), 2 * 2 * 3)
        self.assertEqual(found["own part", 99, "words"], 2)
        self.assertEqual(found["whole guide", 4, "words"], 0)  # "leaf" of the other part fits
        self.assertEqual({found["whole guide", 99, s] for s in ("words", "sections", "joined")}, {2})

    def test_the_rows_as_a_table(self):
        code, out, _ = self.run_tool("--chars", "99")
        self.assertEqual(code, 0)
        self.assertEqual(len(out.splitlines()), 1 + 2 * 3)
        self.assertRegex(out, r"own part +99 words +2 of 2 +\d+")

    def test_a_section_that_the_guide_does_not_have_stops_it(self):
        self.questions.write_text(
            json.dumps([{**QUESTIONS[0], "section": "Gone"}]), encoding="utf-8"
        )
        code, out, err = self.run_tool()
        self.assertEqual((code, out), (1, ""))
        self.assertIn("tea/green.md: Gone", err)

    def test_wrong_options_are_refused(self):
        for options in (["--chars", "0"], ["--guide", str(self.guide / "none")]):
            with self.subTest(options=options), self.assertRaises(SystemExit) as caught:
                self.run_tool(*options)
            self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
