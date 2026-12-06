# SPDX-License-Identifier: BSD-3-Clause
"""
Tests for tools/maint_tools/generate_usage_skills.py that need no built package.

The drift check against the installed package is
``scikitplot/tests/test_usage_skills.py``.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import shlex
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "generate_usage_skills.py"
SPEC = importlib.util.spec_from_file_location("generate_usage_skills", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
REPO = Path(__file__).resolve().parents[3]


class TextTests(unittest.TestCase):
    def test_a_rest_title_is_skipped(self):
        doc = "scikitplot.corpus\n=================\n\nIngest documents.\n\nMore."
        self.assertEqual(MODULE._first_paragraph(doc), "Ingest documents.")

    def test_roles_and_footnotes_become_plain(self):
        self.assertEqual(
            MODULE._plain("Like :class:`~numpy.random.Generator` [1]_ and :py:mod:`logging`."),
            "Like `Generator` and `logging`.",
        )
        self.assertEqual(MODULE._plain(":func:`the title <a.b>`"), "`the title`")

    def test_examples_are_taken_from_the_section(self):
        doc = "Summary.\n\nExamples\n--------\n>>> 1 + 1\n2\n\nNotes\n-----\nx"
        self.assertEqual(MODULE._examples(doc), ">>> 1 + 1\n2")
        self.assertEqual(MODULE._examples("Summary only."), "")

    def test_a_transcript_becomes_plain_python(self):
        """Prompts go, continuations keep their indentation, output becomes comments."""
        transcript = (
            ">>> import numpy as np\n>>> np.arange(4).reshape(2, 2)\narray([[0, 1],\n"
            "       [2, 3]])\n\n>>> with open(\"x\") as f:\n...     pass\n"
            ">>> print(\"a\\n\\nb\")\na\n<BLANKLINE>\nb\n>>> # a comment\n>>>"
        )
        self.assertEqual(
            MODULE._as_python(transcript),
            "import numpy as np\nnp.arange(4).reshape(2, 2)\n# array([[0, 1],\n"
            "#        [2, 3]])\n\nwith open(\"x\") as f:\n    pass\n"
            "print(\"a\\n\\nb\")\n# a\n#\n# b\n# a comment\n",
        )

    def test_a_continuation_prompt_follows_doctest(self):
        """``...`` continues code only right after code, as doctest reads it;
        after output it is output (an elided value)."""
        self.assertEqual(MODULE._as_python(">>> f(\n...     1)\n..."), "f(\n    1)\n")
        self.assertEqual(MODULE._as_python(">>> g()\nx\n..."), "g()\n# x\n# ...")

    def test_no_line_of_a_converted_example_reads_as_a_shell_redirect(self):
        """A ``>>>`` line is a redirect to a shell parser (``>> > name``)."""
        transcript = ">>> builder = make(\n...     build_index=True,\n... )\n>>> builder.size\n3"
        python = MODULE._as_python(transcript)
        compile(python, "<example>", "exec")
        self.assertFalse([l for l in python.splitlines() if l.lstrip().startswith(">")])

    def test_skipped_examples_and_prose_are_not_copied(self):
        """Only what a doctest run executes is shown (the corpus skill shipped
        skipped network calls and prose inside its ``pycon`` block)."""
        doc = (
            "Summary.\n\nExamples\n--------\nDirect use:\n\n>>> a = 1\n>>> a\n1\n\n"
            "Network:\n\n>>> fetch(\"https://example.invalid/\")  # doctest: +SKIP\n"
            ">>> with c:\n...     run(\"./data/\")  # doctest: +SKIP\n>>> a + 1\n2\n"
        )
        self.assertEqual(MODULE._examples(doc), ">>> a = 1\n>>> a\n1\n\n>>> a + 1\n2")

    def test_comments_stay_and_a_directive_goes(self):
        doc = (
            "Summary.\n\nExamples\n--------\n.. plot::\n   :include-source:\n\n"
            "   >>> # Load the data\n   >>>\n   >>> x = 1\n   >>> x\n   1\n"
        )
        self.assertEqual(MODULE._examples(doc), ">>> # Load the data\n>>>\n>>> x = 1\n>>> x\n1")

    def test_install_never_redirects_the_package_manager(self):
        """Only PyPI and pip are linked: no other index, git URL or unpublished name."""
        for module in ("scikitplot", "scikitplot.corpus", "scikitplot.api"):
            text = "\n".join(MODULE._install_lines(module))
            commands = [l for l in text.splitlines() if l.startswith("pip ")]
            self.assertEqual(commands, ["pip install scikit-plots"], module)
            links = re.findall(r"\]\((https?://[^)]+)\)", text)
            self.assertEqual(links, [MODULE.PYPI_HISTORY, MODULE.PIP_GUIDE], module)
            for redirect in (" -i ", "--index", "git+", "--find-links", "anaconda.org",
                             "scikit-plots-corpus", "scikit-plots-skinny", "scikit-plots.github.io"):
                self.assertNotIn(redirect, text, module)

    def test_the_package_root_is_never_said_to_be_missing(self):
        text = "\n".join(MODULE._install_lines("scikitplot"))
        self.assertNotIn("import scikitplot` fails", text)
        self.assertNotIn("can lack `scikitplot`", text)

    def test_a_section_of_skipped_examples_gives_nothing(self):
        doc = "Summary.\n\nExamples\n--------\n>>> f()  # doctest: +SKIP\n"
        self.assertEqual(MODULE._examples(doc), "")


class StableSignatureTests(unittest.TestCase):
    def test_a_set_default_is_sorted_and_an_address_dropped(self):
        def helper():
            return None

        def f(a=frozenset({"b", "a", "c"}), b=helper):
            return a, b

        text = MODULE._signature("f", f)
        self.assertIn("frozenset({'a', 'b', 'c'})", text)
        self.assertNotIn(" at 0x", text)

    def test_a_long_signature_is_shortened(self):
        def g(aaaaaaaaaaaaaaaaaaaa=1, bbbbbbbbbbbbbbbbbbbbbbb=2, ccccccccccccccccccccccc=3, ddddddddddddddddddddddddd=4, eeeeeee=5):
            return None

        self.assertLessEqual(len(MODULE._signature("g", g)), MODULE.SIGNATURE_MAX + 4)


class NamingTests(unittest.TestCase):
    def test_root_and_subpackages(self):
        derived = {"annoy": "annoy", "cexternals/_annoy": "cexternals-annoy"}
        self.assertEqual(MODULE.skill_name("scikitplot", derived), "scikitplot")
        self.assertEqual(MODULE.skill_name("scikitplot.annoy", derived), "scikitplot-annoy")
        self.assertEqual(
            MODULE.skill_name("scikitplot.cexternals._annoy", derived), "scikitplot-cexternals-annoy"
        )
        with self.assertRaises(MODULE.SkillError):
            MODULE.skill_name("scikitplot.nope", derived)


class PolicyTests(unittest.TestCase):
    def test_the_repository_policy_loads(self):
        policy = MODULE.load_policy(REPO)
        self.assertIn("scikitplot", policy["usage_modules"])
        self.assertIn("scikitplot.externals", policy["usage_excluded"])


class RendererSourceTests(unittest.TestCase):
    def test_the_renderer_is_this_checkouts_file_not_an_installed_package(self):
        """No install needed (golden tests on every Python), and never an older release's."""
        api = MODULE._api()
        self.assertEqual(Path(api.__file__).resolve(), MODULE.API_LISTING.resolve())
        self.assertEqual(api.__name__, "_scikitplot_api_listing_for_skills")
        self.assertIs(MODULE._api(), api)  # loaded once

    def test_a_missing_renderer_is_reported(self):
        saved_path, saved_module = MODULE.API_LISTING, sys.modules.pop(MODULE._API_LISTING_NAME, None)
        MODULE.API_LISTING = Path(__file__).with_name("no_such_renderer.py")
        try:
            with self.assertRaises(MODULE.SkillError) as caught:
                MODULE._api()
            self.assertIn("does not exist", str(caught.exception))
        finally:
            MODULE.API_LISTING = saved_path
            if saved_module is not None:
                sys.modules[MODULE._API_LISTING_NAME] = saved_module


class RenderTests(unittest.TestCase):
    def test_a_skill_holds_its_frontmatter_api_and_example(self):
        api = {
            "doc": "Does things.",
            "rows": [
                {"name": "f", "kind": "function", "signature": "`f(x)`", "summary": "Do f.", "doc": ""}
            ],
            "children": [],
            "example": ">>> f(1)",
            "example_source": "scikitplot.misc.f",
        }
        original = MODULE.distributions_for
        MODULE.distributions_for = lambda module: []
        original_trees = MODULE._dist_trees
        MODULE._dist_trees = lambda: []
        try:
            files = MODULE.render("scikitplot.misc", "scikitplot-misc", api, [])
        finally:
            MODULE.distributions_for = original
            MODULE._dist_trees = original_trees
        skill = files["SKILL.md"]
        self.assertTrue(skill.startswith("---\nname: scikitplot-misc\n"))
        self.assertIn('scikitplot-module: "scikitplot.misc"', skill)
        self.assertIn("| `f` | function | Do f. |", skill)
        self.assertIn("```python\nf(1)\n```", skill)
        self.assertNotIn(">>>", skill)
        # No frozen list ships: the full API is read from the installed version.
        self.assertEqual(list(files), ["SKILL.md"])
        self.assertNotIn("references/", skill)

    @staticmethod
    def _lookup_block(skill):
        section = skill.split("## Read the API of the installed version", 1)[1]
        return re.findall(r"```sh\n(.*?)```", section, re.S)[0].splitlines()

    def _render(self, api, module="scikitplot.misc"):
        original_trees = MODULE._dist_trees
        MODULE._dist_trees = lambda: []
        try:
            return MODULE.render(module, "scikitplot-misc", api, [])["SKILL.md"]
        finally:
            MODULE._dist_trees = original_trees

    def test_the_api_is_read_from_the_installed_version_two_ways(self):
        """The command for every name at once, and the standard library on any release."""
        fn = {"name": "f", "kind": "function", "signature": "`f(x)`", "summary": "Do f.", "doc": ""}
        api = {"doc": "", "rows": [fn], "children": [], "example": "", "example_source": ""}
        skill = self._render(api)
        self.assertEqual(
            self._lookup_block(skill),
            [
                'python -c "import scikitplot; print(scikitplot.__version__)"',
                "python -m scikitplot api scikitplot.misc",
                'python -c "import scikitplot.misc as m; print(m.__all__)"',
                'python -c "import scikitplot.misc as m; help(m.f)"',
                'python -c "import inspect, scikitplot.misc as m; print(inspect.signature(m.f))"',
            ],
        )
        self.assertIn("work on every release", skill)
        self.assertIn("`help()` and\n  `inspect.signature` are the source of truth", skill)
        self.assertIn(
            "All names with their signatures, from the installed version:"
            " `python -m scikitplot api scikitplot.misc`",
            skill,
        )

    def test_a_long_api_names_how_many_more_the_command_lists(self):
        rows = [
            {"name": f"f{i}", "kind": "function", "signature": f"`f{i}()`", "summary": "", "doc": ""}
            for i in range(MODULE.SHOWN_NAMES + 3)
        ]
        api = {"doc": "", "rows": rows, "children": [], "example": "", "example_source": ""}
        skill = self._render(api)
        self.assertIn(
            "3 more names, and all signatures, from the installed version:"
            " `python -m scikitplot api scikitplot.misc`",
            skill,
        )
        self.assertEqual(skill.count("| `f"), MODULE.SHOWN_NAMES)

    def test_the_example_is_the_first_name_with_a_call_signature(self):
        rows = [
            {"name": "CONSTANT", "kind": "str", "signature": "`CONSTANT`", "summary": "", "doc": ""},
            {"name": "Compiled", "kind": "class", "signature": "`Compiled(...)`", "summary": "", "doc": ""},
            {"name": "g", "kind": "function", "signature": "`g(a, b)`", "summary": "", "doc": ""},
        ]
        api = {"doc": "", "rows": rows, "children": [], "example": "", "example_source": ""}
        block = self._lookup_block(self._render(api))
        self.assertEqual(block[3], 'python -c "import scikitplot.misc as m; help(m.g)"')
        self.assertEqual(
            block[4], 'python -c "import inspect, scikitplot.misc as m; print(inspect.signature(m.g))"'
        )

    def test_without_a_call_signature_no_signature_line(self):
        rows = [
            {"name": "CONSTANT", "kind": "str", "signature": "`CONSTANT`", "summary": "", "doc": ""},
            {"name": "Compiled", "kind": "class", "signature": "`Compiled(...)`", "summary": "", "doc": ""},
        ]
        api = {"doc": "", "rows": rows, "children": [], "example": "", "example_source": ""}
        block = self._lookup_block(self._render(api))
        self.assertEqual(block[-1], 'python -c "import scikitplot.misc as m; help(m.CONSTANT)"')
        self.assertFalse(any("inspect.signature" in line for line in block))

    def test_without_names_no_signature_line(self):
        api = {"doc": "", "rows": [], "children": [], "example": "", "example_source": ""}
        block = self._lookup_block(self._render(api))
        self.assertEqual(block[-1], 'python -c "import scikitplot.misc as m; help(m)"')
        self.assertFalse(any("inspect.signature" in line for line in block))

    def test_shell_blocks_run_as_written(self):
        """No placeholder in a ``sh`` block: ``<`` and ``>`` would be read as redirects."""
        fn = {"name": "f", "kind": "function", "signature": "`f(x)`", "summary": "Do f.", "doc": ""}
        cases = {
            "rows": ({"doc": "", "rows": [fn], "children": [], "example": "", "example_source": ""},
                     'help(m.f)'),
            "none": ({"doc": "", "rows": [], "children": [], "example": "", "example_source": ""},
                     'help(m)'),
        }
        child = {"module": "scikitplot.misc._part", "summary": "Part.", "sphinx": False}
        cases["children"] = (
            {"doc": "", "rows": [], "children": [child], "example": "", "example_source": ""},
            None,
        )
        original_trees = MODULE._dist_trees
        MODULE._dist_trees = lambda: []
        try:
            for label, (api, call) in cases.items():
                skill = MODULE.render("scikitplot.misc", "scikitplot-misc", api, [])["SKILL.md"]
                blocks = re.findall(r"```sh\n(.*?)```", skill, re.S)
                self.assertTrue(blocks, label)
                for line in "".join(blocks).splitlines():
                    # No placeholder bracket anywhere, and no operator outside quotes.
                    self.assertNotRegex(line, r"[<>]", label)
                    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
                    operators = [tok for tok in lexer if tok and set(tok) <= set("();<>|&")]
                    self.assertEqual(operators, [], f"{label}: {line}")
                expected = (
                    'python -c "import scikitplot.misc._part as m; help(m)"' if call is None
                    else f'python -c "import scikitplot.misc as m; {call}"'
                )
                self.assertIn(expected, skill, label)
        finally:
            MODULE._dist_trees = original_trees



#: Every construct whose text CPython, ``typing`` or the platform formats
#: differently by version (Rule 168): enums (3.12), ``typing.`` prefixes and
#: ``ForwardRef`` (3.11 vs 3.12), unions (3.14), paths (POSIX vs Windows),
#: inherited built-in docstrings, positional- and keyword-only markers.
FIXTURE = """\"\"\"Fixture: every construct whose text differs between Pythons.\"\"\"
import dataclasses, enum, pathlib, typing
from typing import Annotated, Optional, Protocol, NamedTuple
__all__ = ["Color", "Flags", "Proto", "Rec", "NT", "Offset", "f", "g", "HOME", "Model"]
class Color(enum.Enum):
    \"\"\"A color.\"\"\"
    RED = "red"
class Flags(enum.IntFlag):
    \"\"\"Flags.\"\"\"
    A = 1
class Proto(Protocol):
    \"\"\"A protocol.\"\"\"
    def run(self) -> None: ...
@dataclasses.dataclass
class Rec:
    \"\"\"A record.\"\"\"
    n: Annotated[int, "ge1"]
    color: Color = Color.RED
    tags: frozenset = frozenset({"b", "a", "c"})
    where: pathlib.Path = pathlib.Path(".")
    items: list = dataclasses.field(default_factory=list)
class NT(NamedTuple):
    \"\"\"A named tuple with forward references.\"\"\"
    a: "str"
    b: "Optional[Color]" = None
class Offset(int):
    pass
def f(x: Annotated[int, "m"], /, y: "Color" = Color.RED, *, z: typing.Optional[typing.List[int]] = None, **kw) -> typing.Optional[int]:
    \"\"\"Do f.\"\"\"
def g(*args: int, key: str = "k") -> "NT":
    \"\"\"Do g.\"\"\"
HOME = pathlib.Path(".")
class Model:
    \"\"\"Pydantic-like: an explicit __signature__ with typing objects.\"\"\"
    import inspect as _i
    __signature__ = _i.Signature([_i.Parameter("n", _i.Parameter.KEYWORD_ONLY, annotation=Annotated[int, "Ge(ge=1)"]),
                                  _i.Parameter("c", _i.Parameter.KEYWORD_ONLY, annotation=typing.List[typing.ForwardRef("Rec")])])
T = typing.TypeVar("T")
def h(cb: typing.Callable[[int, str], None], lit: typing.Literal["a", "b"], u: typing.Union[int, str, None], nested: typing.Dict[str, typing.Optional[typing.Tuple[int, ...]]], t: T, any_: typing.Any) -> "list[T]":
    \"\"\"Do h.\"\"\"
__all__ += ["h"]
"""

#: The table rows FIXTURE renders to: the same bytes on every supported Python.
GOLDEN = r"""| `Color(value)` | enum | A color. |
| `Flags(value)` | enum | Flags. |
| `Proto` | protocol | A protocol. |
| `Rec(n: Annotated[int, 'ge1'], color: scikitplot._usage_skills_fixture.Color = Color.RED, tags: frozenset = fr ...)` | class | A record. |
| `NT(a: 'str', b: 'Optional[Color]' = None)` | class | A named tuple with forward references. |
| `Offset(...)` | class |  |
| `f(x: Annotated[int, 'm'], /, y: 'Color' = Color.RED, *, z: List[int] \| None = None, **kw) -> int \| None` | function | Do f. |
| `g(*args: int, key: str = 'k') -> 'NT'` | function | Do g. |
| `HOME` | Path |  |
| `Model(*, n: Annotated[int, 'Ge(ge=1)'], c: List['Rec'])` | class | Pydantic-like: an explicit __signature__ with typing objects. |
| `h(cb: Callable[[int, str], None], lit: Literal['a', 'b'], u: int \| str \| None, nested: Dict[str, Tuple[int, ...)` | function | Do h. |
"""


def _fixture_rows() -> str:
    import types

    name = "scikitplot._usage_skills_fixture"
    module = types.ModuleType(name)
    sys.modules[name] = module
    try:
        exec(compile(FIXTURE, name, "exec", dont_inherit=True), module.__dict__)  # noqa: S102 - fixed test text
        api = MODULE.module_api(name)
    finally:
        sys.modules.pop(name, None)
    return "".join(f"| {r['signature']} | {r['kind']} | {r['summary']} |\n" for r in api["rows"])


class CanonicalTextTests(unittest.TestCase):
    """The generated text depends on the source only, not on the interpreter (Rule 168)."""

    @unittest.skipIf(sys.version_info < (3, 9), "typing.Annotated is Python 3.9+")
    def test_the_fixture_renders_to_the_golden_rows_on_this_python(self):
        self.assertEqual(_fixture_rows(), GOLDEN)

    def test_an_enum_is_called_with_one_value(self):
        import enum

        class Color(enum.Enum):
            RED = "red"

        self.assertEqual(MODULE._signature("Color", Color), "`Color(value)`")
        self.assertEqual(MODULE._kind(Color), "enum")

    def test_unions_render_alike_whatever_typing_prints(self):
        import typing

        self.assertEqual(MODULE._annotation(typing.Optional[int]), "int | None")
        self.assertEqual(MODULE._annotation(typing.Union[None, int, str]), "int | str | None")
        if sys.version_info >= (3, 10):
            self.assertEqual(MODULE._annotation(eval("int | None")), "int | None")  # noqa: S307

    def test_a_path_default_names_no_platform_class(self):
        import pathlib

        self.assertEqual(MODULE._default(pathlib.PurePosixPath("a/b")), "Path('a/b')")
        self.assertEqual(MODULE._default(pathlib.PureWindowsPath("a\\b")), "Path('a/b')")
        self.assertEqual(MODULE._kind(pathlib.Path(".")), "Path")

    def test_a_set_default_is_sorted_and_an_address_dropped(self):
        self.assertEqual(MODULE._default(frozenset({"b", "a"})), "frozenset({'a', 'b'})")
        self.assertNotIn("0x", MODULE._default(object()))

    def test_a_builtin_docstring_is_not_inherited(self):
        offset = type("Offset", (int,), {"__module__": "scikitplot.x"})
        self.assertEqual(MODULE._summary(offset), "")

if __name__ == "__main__":
    unittest.main()


class SelectedModulesTests(unittest.TestCase):
    """``check`` / ``sync`` ``--module``: only the selected skills are evaluated and written."""

    MODULES = ["scikitplot", "scikitplot.alpha", "scikitplot.beta"]

    def setUp(self):
        import tempfile
        import types

        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name)
        self.base = "plugins/scikitplot/skills"
        records = types.SimpleNamespace(
            USAGE_SKILLS_DIR=self.base,
            derived_skill_names=lambda keys: {"": "", "alpha": "alpha", "beta": "beta"},
            mirror_keys=lambda repo: None,
            shared_skill_names=lambda repo: [],
        )
        policy = {"usage_modules": list(self.MODULES), "usage_excluded": {}}
        self.saved = {name: getattr(MODULE, name) for name in ("_records", "load_policy")}
        MODULE._records = lambda repo=None: records
        MODULE.load_policy = lambda repo: policy
        self.calls = []
        alpha = types.ModuleType("scikitplot.alpha")
        alpha.__doc__ = "Alpha tools.\n\nMore text."
        exec(  # noqa: S102 - fixed test text
            "def ping(x: int = 1) -> int:\n    'Return x.'\n    return x\n__all__ = ['ping']\n",
            alpha.__dict__,
        )
        # scikitplot.beta is not importable here: selecting alpha must not touch it.
        # A bare parent package: the real scikitplot is never imported here.
        parent = types.ModuleType("scikitplot")
        parent.__path__ = []
        dists = types.ModuleType("scikitplot._distributions")
        dists.DISTRIBUTIONS = []
        parent._distributions = dists
        self.saved_modules = {
            n: sys.modules.get(n)
            for n in ("scikitplot", "scikitplot._distributions", "scikitplot.alpha", "scikitplot.beta")
        }
        sys.modules["scikitplot"] = parent
        sys.modules["scikitplot._distributions"] = dists
        sys.modules["scikitplot.alpha"] = alpha
        sys.modules["scikitplot.beta"] = None
        real_api = MODULE.module_api
        self.saved["module_api"] = real_api

        def tracked(module):
            self.calls.append(module)
            return real_api(module)

        MODULE.module_api = tracked
        (self.repo / "pyproject.toml").write_text("", encoding="utf-8")
        beta = self.repo / self.base / "scikitplot-beta"
        beta.mkdir(parents=True)
        (beta / "SKILL.md").write_text("hand-written, not ours to touch\n", encoding="utf-8")

    def tearDown(self):
        for name, value in self.saved.items():
            setattr(MODULE, name, value)
        for name, value in self.saved_modules.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
        self._tmp.cleanup()

    def test_selectors_resolve_module_and_skill_names(self):
        names = {m: MODULE.skill_name(m, {"": "", "alpha": "alpha", "beta": "beta"}) for m in self.MODULES}
        self.assertEqual(MODULE.select_modules(["scikitplot-beta", "scikitplot.alpha", "scikitplot.alpha"], names),
                         ["scikitplot.alpha", "scikitplot.beta"])
        with self.assertRaises(MODULE.SkillError) as caught:
            MODULE.select_modules(["nope", "scikitplot.gamma"], names)
        self.assertIn("'nope', 'scikitplot.gamma'", str(caught.exception))

    def test_sync_writes_only_the_selected_skill_and_removes_its_orphans(self):
        alpha = self.repo / self.base / "scikitplot-alpha"
        alpha.mkdir(parents=True)
        (alpha / "old.md").write_text("orphan\n", encoding="utf-8")
        report = MODULE.sync(self.repo, only=["scikitplot.alpha"])
        self.assertTrue(report.ok, report.errors)
        self.assertEqual(self.calls, ["scikitplot.alpha"])  # beta was never imported
        self.assertTrue((alpha / "SKILL.md").is_file())
        self.assertFalse((alpha / "old.md").exists())
        (self.repo / "pyproject.toml").write_text("", encoding="utf-8")
        beta = self.repo / self.base / "scikitplot-beta" / "SKILL.md"
        self.assertEqual(beta.read_text(encoding="utf-8"), "hand-written, not ours to touch\n")
        self.assertFalse((self.repo / self.base / "scikitplot").exists())  # root not selected
        # Idempotent, and the scoped check passes while the full one cannot run here.
        self.assertEqual(MODULE.sync(self.repo, only=["scikitplot-alpha"]).stale, [])
        self.assertTrue(MODULE.check(self.repo, only=["scikitplot.alpha"]).ok)
        self.assertFalse(MODULE.check(self.repo).ok)

    def test_cli_module_option_and_unknown_name(self):
        import io

        out, err = io.StringIO(), io.StringIO()
        argv = ["--repo-root", str(self.repo), "sync", "--module", "scikitplot.alpha", "--dry-run", "--json"]
        self.assertEqual(MODULE.main(argv, stdout=out, stderr=err), 0, err.getvalue())
        import json

        planned = json.loads(out.getvalue())
        self.assertFalse(planned["applied"])
        self.assertEqual(planned["changed"], [f"{self.base}/scikitplot-alpha/SKILL.md"])
        self.assertFalse((self.repo / self.base / "scikitplot-alpha").exists())
        out, err = io.StringIO(), io.StringIO()
        status = MODULE.main(["--repo-root", str(self.repo), "check", "--module", "nope"], stdout=out, stderr=err)
        self.assertEqual(status, 1)
        self.assertIn("E-USAGE", err.getvalue())

    def test_missing_distributions_module_is_an_environment_error(self):
        # A stand-in without --with _distributions: a tagged E-ENV, not a traceback.
        sys.modules["scikitplot._distributions"] = None
        report = MODULE.check(self.repo, only=["scikitplot.alpha"])
        self.assertFalse(report.ok)
        self.assertTrue(any("[E-ENV]" in e and "--with _distributions" in e for e in report.errors), report.errors)
