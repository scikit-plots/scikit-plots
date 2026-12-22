# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tools/maint_tools/submodule_check.py (stand-in parent and mutation check)."""

from __future__ import annotations

import importlib.util
import io
import json
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "submodule_check.py"
SPEC = importlib.util.spec_from_file_location("submodule_check", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

HAS_PYTEST = importlib.util.find_spec("pytest") is not None
PY = sys.executable

CORE = "def double(x):\n    return 2 * x\n"
TEST = "from ..core import double\n\n\ndef test_double():\n    assert double(3) == 6\n"


def _checkout(root: Path) -> Path:
    """A fake checkout: scikitplot/fakepkg with one function and one test."""
    pkg = root / "scikitplot" / "fakepkg"
    (pkg / "tests").mkdir(parents=True)
    (root / "scikitplot" / "__init__.py").write_text("raise ImportError('full build')\n")
    (pkg / "__init__.py").write_text("")
    (pkg / "core.py").write_text(CORE)
    (pkg / "tests" / "__init__.py").write_text("")
    (pkg / "tests" / "test_core.py").write_text(TEST)
    (root / "scikitplot" / "helper").mkdir()
    (root / "scikitplot" / "helper" / "__init__.py").write_text("")
    (root / "scikitplot" / "_core.py").write_text("HINT = 'install the core'\n")
    return root


def _spec(tmp: Path, mutations, **extra) -> Path:
    path = tmp / "spec.json"
    path.write_text(json.dumps({"package": "fakepkg", "mutations": mutations, **extra}))
    return path


class BuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = _checkout(self.tmp / "repo")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_the_parent_is_empty_and_the_package_copied(self) -> None:
        dest = MODULE.build(self.tmp / "out", "fakepkg", root=self.root, extra=["helper"])
        self.assertEqual((dest / "scikitplot" / "__init__.py").read_text(), "")
        self.assertEqual((dest / "scikitplot" / "fakepkg" / "core.py").read_text(), CORE)
        self.assertTrue((dest / "scikitplot" / "helper" / "__init__.py").is_file())
        self.assertTrue((dest / MODULE.MARKER).is_file())

    def test_a_rebuild_is_idempotent_and_drops_stale_files(self) -> None:
        dest = MODULE.build(self.tmp / "out", "fakepkg", root=self.root)
        (dest / "scikitplot" / "fakepkg" / "stale.py").write_text("x = 1\n")
        MODULE.build(dest, "fakepkg", root=self.root)
        self.assertFalse((dest / "scikitplot" / "fakepkg" / "stale.py").exists())

    def test_a_foreign_directory_is_never_deleted(self) -> None:
        foreign = self.tmp / "mine"
        foreign.mkdir()
        (foreign / "keep.txt").write_text("precious")
        with self.assertRaises(ValueError):
            MODULE.build(foreign, "fakepkg", root=self.root)
        self.assertEqual((foreign / "keep.txt").read_text(), "precious")

    def test_a_single_module_can_accompany_the_package(self) -> None:
        dest = MODULE.build(self.tmp / "out", "fakepkg", root=self.root, extra=["_core"])
        self.assertEqual(
            (dest / "scikitplot" / "_core.py").read_text(), "HINT = 'install the core'\n"
        )
        # The package under test itself must be a package, not a module.
        with self.assertRaises(ValueError):
            MODULE.build(self.tmp / "bad", "_core", root=self.root)

    def test_warnings_as_errors_writes_a_pytest_ini(self) -> None:
        plain = MODULE.build(self.tmp / "plain", "fakepkg", root=self.root)
        self.assertFalse((plain / "pytest.ini").exists())
        strict = MODULE.build(
            self.tmp / "strict", "fakepkg", root=self.root, warnings_as_errors=True
        )
        self.assertEqual(
            (strict / "pytest.ini").read_text(encoding="utf-8"), MODULE.PYTEST_INI_ERRORS
        )

    def test_checkout_links_the_planes_and_a_rebuild_keeps_them(self) -> None:
        (self.root / "maintenances" / "area").mkdir(parents=True)
        (self.root / "maintenances" / "area" / "note.md").write_text("keep")
        (self.root / "docs").mkdir()
        (self.root / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
        dest = MODULE.build(self.tmp / "out", "fakepkg", root=self.root, checkout=True)
        self.assertTrue((dest / "maintenances").is_symlink())
        self.assertEqual((dest / "maintenances" / "area" / "note.md").read_text(), "keep")
        self.assertTrue((dest / "docs").is_symlink())
        # Absent planes are skipped; config files are never linked.
        self.assertFalse((dest / "plugins").exists())
        self.assertFalse((dest / "pyproject.toml").exists())
        # A rebuild (with or without the flag) unlinks, never deletes through.
        MODULE.build(dest, "fakepkg", root=self.root)
        self.assertFalse((dest / "maintenances").exists())
        self.assertEqual((self.root / "maintenances" / "area" / "note.md").read_text(), "keep")
        MODULE.build(dest, "fakepkg", root=self.root, checkout=True)
        self.assertEqual((self.root / "maintenances" / "area" / "note.md").read_text(), "keep")

    def test_link_checkout_refuses_a_directory_it_did_not_build(self) -> None:
        foreign = self.tmp / "mine"
        foreign.mkdir()
        with self.assertRaises(ValueError):
            MODULE.link_checkout(foreign, root=self.root)
        self.assertEqual(list(foreign.iterdir()), [])

    def test_names_are_checked(self) -> None:
        for name in ("../etc", "missing", "a b"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                MODULE.build(self.tmp / "out", name, root=self.root)


class ImportScanTests(unittest.TestCase):
    """What a package imports from the rest of scikitplot when imported."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = _checkout(Path(self._tmp.name) / "repo")
        self.pkg = self.root / "scikitplot" / "fakepkg"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, relative: str, text: str) -> None:
        path = self.pkg / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def test_only_imports_that_run_at_import_time_count(self) -> None:
        (self.root / "scikitplot" / "other").mkdir()
        (self.root / "scikitplot" / "other" / "__init__.py").write_text("")
        self._write(
            "uses.py",
            "from .._core import HINT\n"
            "try:\n    from ..helper import x\nexcept ImportError:\n    x = None\n"
            "class C:\n    from ..other import y\n"
            "def later():\n    from ..lazy import z\n"
            "f = lambda: __import__('x')\n"
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n    from ..typing_only import T\n"
            "import scikitplot.absolute_one\n"
            "from . import core\n",
        )
        found = MODULE.parent_imports(self.root, "fakepkg")
        self.assertEqual(found, {"_core", "helper", "other", "absolute_one"})

    def test_a_test_file_reaches_one_level_further(self) -> None:
        self._write("tests/test_more.py", "from ..._core import HINT\nfrom .. import core\n")
        self.assertEqual(MODULE.parent_imports(self.root, "fakepkg"), {"_core"})

    def test_needs_are_followed_transitively(self) -> None:
        self._write("uses.py", "from ..helper import x\n")
        (self.root / "scikitplot" / "helper" / "__init__.py").write_text(
            "from .._core import HINT\n"
        )
        self.assertEqual(MODULE.needed_with(self.root, "fakepkg"), ["_core", "helper"])
        self.assertEqual(MODULE.needed_with(self.root, "fakepkg", ["helper"]), ["_core"])

    def test_build_refuses_an_unmet_need_and_names_the_flag(self) -> None:
        self._write("uses.py", "from .._core import HINT\n")
        dest = Path(self._tmp.name) / "out"
        with self.assertRaises(ValueError) as raised:
            MODULE.build(dest, "fakepkg", root=self.root)
        self.assertIn("--with _core", str(raised.exception))
        MODULE.build(dest, "fakepkg", root=self.root, extra=["_core"])
        MODULE.build(dest, "fakepkg", root=self.root, auto_with=True)
        self.assertTrue((dest / "scikitplot" / "_core.py").is_file())

    def test_a_root_attribute_is_not_a_member(self) -> None:
        # from .. import __version__ names an attribute of scikitplot, not a
        # package; from .. import helper names the helper package.
        self._write("uses.py", "from .. import __version__, helper\n")
        self.assertEqual(MODULE.parent_imports(self.root, "fakepkg"), {"helper"})
        self.assertEqual(MODULE.root_attributes(self.root, "fakepkg"), {"__version__"})
        self.assertEqual(MODULE.needed_with(self.root, "fakepkg"), ["helper"])
        # The absolute form names the same things.
        self._write("uses.py", "from scikitplot import __version__, helper\n")
        self.assertEqual(MODULE.parent_imports(self.root, "fakepkg"), {"helper"})
        self.assertEqual(MODULE.root_attributes(self.root, "fakepkg"), {"__version__"})

    def test_the_stand_in_parent_defines_the_literal_root_attributes(self) -> None:
        (self.root / "scikitplot" / "__init__.py").write_text(
            "__version__ = '0.1.dev0'\n__version__ = '0.2.dev0'\n"
            "raise ImportError('full build')\n"
        )
        self._write("uses.py", "from .. import __version__\n")
        dest = MODULE.build(Path(self._tmp.name) / "out", "fakepkg", root=self.root)
        self.assertEqual(
            (dest / "scikitplot" / "__init__.py").read_text(), "__version__ = '0.2.dev0'\n"
        )

    def test_a_re_exported_root_attribute_brings_its_member(self) -> None:
        (self.root / "scikitplot" / "__init__.py").write_text(
            "try:\n    from .helper import maybe\nexcept ImportError:\n    pass\n"
            "from . import helper as alias\n"
            "raise ImportError('full build')\n"
        )
        self._write("uses.py", "from .. import alias\n")
        self.assertEqual(MODULE.needed_with(self.root, "fakepkg"), ["helper"])
        dest = MODULE.build(
            Path(self._tmp.name) / "out", "fakepkg", root=self.root, auto_with=True
        )
        self.assertEqual(
            (dest / "scikitplot" / "__init__.py").read_text(),
            "from . import helper as alias\n",
        )
        self.assertTrue((dest / "scikitplot" / "helper" / "__init__.py").is_file())

    def test_a_root_attribute_without_a_copyable_binding_is_refused(self) -> None:
        # A computed value, or a binding under try/if, cannot be copied.
        (self.root / "scikitplot" / "__init__.py").write_text(
            "VALUE = len('abc')\ntry:\n    from .helper import OTHER\nexcept ImportError:\n    pass\n"
        )
        for name in ("VALUE", "OTHER"):
            with self.subTest(name=name):
                self._write("uses.py", f"from .. import {name}\n")
                with self.assertRaises(ValueError) as raised:
                    MODULE.build(Path(self._tmp.name) / "out", "fakepkg", root=self.root)
                self.assertIn(f"scikitplot.{name}", str(raised.exception))

    def test_the_real_preprocessing_stand_in_builds(self) -> None:
        # preprocessing reaches scikitplot._utils (misc.py: from .. import
        # __version__) and scikitplot.experimental (from ... import logger,
        # a re-export of scikitplot.logging): the parent binds both.
        repo = SCRIPT.parents[2]
        if not (repo / "scikitplot" / "preprocessing").is_dir():
            self.skipTest("no preprocessing in this checkout")
        self.assertNotIn("__version__", MODULE.needed_with(repo, "preprocessing"))
        dest = MODULE.build(
            Path(self._tmp.name) / "pre", "preprocessing", root=repo, auto_with=True
        )
        init = (dest / "scikitplot" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("__version__ = ", init)
        self.assertIn("from . import logging as logger\n", init)

    def test_a_need_that_does_not_exist_is_refused(self) -> None:
        self._write("uses.py", "from ..absent import x\n")
        with self.assertRaises(ValueError):
            MODULE.needed_with(self.root, "fakepkg")

    def test_the_real_cleanprompt_wrapper_covers_every_need(self) -> None:
        repo = SCRIPT.parents[2]
        if not (repo / "scikitplot" / "cleanprompt").is_dir():
            self.skipTest("no cleanprompt in this checkout")
        wrapper = repo / "maintenances/cleanprompt/_maintenance/tools/standin.py"
        names = runpy.run_path(str(wrapper))  # defines; main runs only as a script
        self.assertEqual(MODULE.needed_with(repo, names["PACKAGE"], names["WITH"]), [])


TOOL = "def double(x):\n    return 2 * x\n"
TOOL_TEST = (
    "import runpy\nfrom pathlib import Path\n\n"
    "tool = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'tools' / 't.py'))\n\n\n"
    "def test_double():\n    assert tool['double'](3) == 6\n"
)
TOOL_FILE = "maint/_maintenance/tools/t.py"
TOOL_TESTS = "maint/_maintenance/tests/test_t.py"
HAS_GIT = shutil.which("git") is not None


def _git_checkout(root: Path) -> Path:
    """A git checkout holding one maintenance tool, its test, and noise."""
    (root / "maint/_maintenance/tools").mkdir(parents=True)
    (root / "maint/_maintenance/tests").mkdir(parents=True)
    (root / TOOL_FILE).write_text(TOOL)
    (root / TOOL_TESTS).write_text(TOOL_TEST)
    # A root config that breaks any run that reads it.
    (root / "pytest.ini").write_text("[pytest]\naddopts = -p no_such_plugin_here\n")
    (root / ".gitignore").write_text("build/\n")
    (root / "build").mkdir()
    (root / "build/ignored.txt").write_text("ignored\n")
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "base"]):
        subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
                        *args], check=True, capture_output=True)
    (root / "untracked.txt").write_text("kept\n")
    return root


def _tool_spec(tmp: Path, mutations, **extra) -> Path:
    path = tmp / "tool-spec.json"
    path.write_text(json.dumps({"tests": [TOOL_TESTS], "mutations": mutations, **extra}))
    return path


class SpecTests(unittest.TestCase):
    def test_invalid_specs_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            good = {"label": "a", "file": "core.py", "old": "2", "new": "3"}
            for bad in (
                {"mutations": [good]},
                {"package": "fakepkg", "mutations": []},
                {"package": "fakepkg", "mutations": [{"label": "a"}]},
                {"package": "fakepkg", "mutations": [good, good]},
                {"package": "fakepkg", "mutations": [good], "memory_mib": 0},
                {"package": "fakepkg", "mutations": [good], "memory_mib": True},
                {"package": "fakepkg", "mutations": [good], "warnings_as_errors": 1},
                {"package": "fakepkg", "tests": ["t.py"], "mutations": [good]},
                {"package": 1, "mutations": [good]},
                {"tests": [], "mutations": [good]},
                {"tests": "t.py", "mutations": [good]},
                {"tests": ["/abs/t.py"], "mutations": [good]},
                {"tests": ["a/../t.py"], "mutations": [good]},
                {"tests": ["a//t.py"], "mutations": [good]},
                {"tests": ["t.py"], "mutations": [{**good, "file": "../x.py"}]},
                {"tests": ["t.py"], "mutations": [good], "with": ["helper"]},
                {"tests": ["t.py"], "mutations": [good], "test_paths": ["tests"]},
                {"package": "fakepkg", "mutations": [good], "test_paths": []},
                {"package": "fakepkg", "mutations": [good], "test_paths": "tests"},
                {"package": "fakepkg", "mutations": [good], "test_paths": ["../other/tests"]},
                {"package": "fakepkg", "mutations": [good], "test_paths": ["/abs/tests"]},
                {"package": "fakepkg", "mutations": [good], "test_paths": [1]},
                {"tests": ["t.py"], "mutations": [good], "warnings_as_errors": True},
            ):
                path = tmp / "spec.json"
                path.write_text(json.dumps(bad))
                with self.subTest(spec=bad), self.assertRaises(ValueError):
                    MODULE.load_spec(path)

    def test_the_committed_specs_are_valid(self) -> None:
        self.assertEqual(MODULE.stale_specs(SCRIPT.parents[2]), [])

    def test_a_stale_spec_is_named_with_its_reason(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "code.py").write_text("a = 1\nb = 1\nc = 1\nc = 1\n", encoding="utf-8")
            (root / "t.py").write_text("", encoding="utf-8")
            folder = root / "specs"
            folder.mkdir()

            def write(name: str, tests: list, *quotes: tuple) -> None:
                mutations = [{"label": old, "file": file, "old": old, "new": ""} for file, old in quotes]
                (folder / name).write_text(json.dumps({"tests": tests, "mutations": mutations}), encoding="utf-8")

            write("fits.json", ["t.py"], ("code.py", "a = 1"))
            self.assertEqual(MODULE.stale_specs(root, folder), [])
            write("old.json", ["gone.py"], ("code.py", "x = 1"), ("code.py", "c = 1"), ("no.py", "y"))
            (folder / "text.json").write_text("no JSON", encoding="utf-8")
            found = MODULE.stale_specs(root, folder)
            self.assertEqual(len(found), 5, found)
            for line, words in zip(found, ("no test gone.py", "0 times", "2 times", "no file no.py", "cannot read")):
                self.assertIn(words, line)
            self.assertFalse([line for line in found if "fits.json" in line])


@unittest.skipUnless(HAS_PYTEST, "the runs need pytest")
class RunTests(unittest.TestCase):
    def setUp(self) -> None:
        if MODULE.editable_install(PY) is not None:
            # The refusal itself is tested in EditableInstallTests.
            self.skipTest("this interpreter has scikit-plots installed editable; "
                          "the stand-in runs refuse it")
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = _checkout(self.tmp / "repo")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_a_failing_run_keeps_the_error_output(self) -> None:
        (self.root / "scikitplot/fakepkg/tests/test_core.py").write_text(
            "from ..missing import nothing\n"
        )
        dest = MODULE.build(self.tmp / "out", "fakepkg", root=self.root)
        run = MODULE.run_tests(dest, "fakepkg", python=PY, args=["-q"])
        self.assertNotEqual(run["status"], 0)
        self.assertTrue(run["summary"])
        self.assertTrue(any("missing" in line for line in run["tail"]))

    def test_a_usage_error_on_stderr_is_reported(self) -> None:
        # pytest writes usage errors to stderr only; stdout stays empty.
        dest = MODULE.build(self.tmp / "out", "fakepkg", root=self.root)
        run = MODULE.run_tests(dest, "fakepkg", python=PY, args=["--no-such-option"])
        self.assertNotEqual(run["status"], 0)
        self.assertIn("no-such-option", run["summary"])
        self.assertTrue(any("no-such-option" in line for line in run["tail"]))

    def test_the_suite_runs_under_the_stand_in(self) -> None:
        dest = MODULE.build(self.tmp / "out", "fakepkg", root=self.root)
        run = MODULE.run_tests(dest, "fakepkg", python=PY, args=["-q"])
        self.assertEqual(run["status"], 0, run["summary"])
        self.assertIn("1 passed", run["summary"])

    def test_a_behaviour_change_is_killed_and_a_no_op_survives(self) -> None:
        spec = MODULE.load_spec(
            _spec(
                self.tmp,
                [
                    {"label": "triple", "file": "core.py", "old": "2 * x", "new": "3 * x"},
                    {"label": "commute", "file": "core.py", "old": "2 * x", "new": "x * 2"},
                ],
            )
        )
        report = MODULE.mutate(spec, root=self.root, python=PY, workdir=self.tmp / "w")
        killed = {r["label"]: r["killed"] for r in report["results"]}
        self.assertEqual(killed, {"triple": True, "commute": False})
        # The checkout itself is never edited.
        self.assertEqual((self.root / "scikitplot/fakepkg/core.py").read_text(), CORE)

    def test_a_warning_fails_the_suite_only_when_asked(self) -> None:
        warn = "import warnings\nwarnings.warn('legacy', DeprecationWarning)\n"
        test = self.root / "scikitplot/fakepkg/tests/test_core.py"
        test.write_text(warn + TEST)
        loose = MODULE.build(self.tmp / "loose", "fakepkg", root=self.root)
        strict = MODULE.build(
            self.tmp / "strict", "fakepkg", root=self.root, warnings_as_errors=True
        )
        self.assertEqual(MODULE.run_tests(loose, "fakepkg", python=PY)["status"], 0)
        self.assertNotEqual(MODULE.run_tests(strict, "fakepkg", python=PY)["status"], 0)

    def test_an_old_text_that_does_not_occur_once_is_an_error(self) -> None:
        spec = MODULE.load_spec(
            _spec(self.tmp, [{"label": "x", "file": "core.py", "old": "absent", "new": ""}])
        )
        with self.assertRaises(ValueError):
            MODULE.mutate(spec, root=self.root, python=PY, workdir=self.tmp / "w")

    def test_a_failing_baseline_concludes_nothing(self) -> None:
        (self.root / "scikitplot/fakepkg/core.py").write_text(CORE.replace("2 *", "5 *"))
        spec = MODULE.load_spec(
            _spec(self.tmp, [{"label": "x", "file": "core.py", "old": "5 * x", "new": "x"}])
        )
        with self.assertRaises(ValueError):
            MODULE.mutate(spec, root=self.root, python=PY, workdir=self.tmp / "w")

    def _deep_tests(self) -> None:
        """Move fakepkg's tests one level down, as ``_externals`` keeps them."""
        pkg = self.root / "scikitplot" / "fakepkg"
        (pkg / "sub").mkdir()
        (pkg / "sub" / "__init__.py").write_text("")
        (pkg / "tests").rename(pkg / "sub" / "tests")
        (pkg / "sub" / "tests" / "test_core.py").write_text(TEST.replace("..core", "...core"))

    def test_test_paths_default_to_tests_and_reach_deeper_folders(self) -> None:
        mutations = [{"label": "triple", "file": "core.py", "old": "2 * x", "new": "3 * x"}]
        self.assertEqual(MODULE.load_spec(_spec(self.tmp, mutations))["test_paths"], ["tests"])
        self._deep_tests()
        spec = MODULE.load_spec(_spec(self.tmp, mutations, test_paths=["sub/tests"]))
        report = MODULE.mutate(spec, root=self.root, python=PY, workdir=self.tmp / "w")
        self.assertIn("1 passed", report["baseline"]["summary"])
        self.assertEqual([r["killed"] for r in report["results"]], [True])

    def test_a_test_path_missing_from_the_stand_in_is_an_error(self) -> None:
        self._deep_tests()
        mutations = [{"label": "triple", "file": "core.py", "old": "2 * x", "new": "3 * x"}]
        for paths in (None, ["sub/tests", "sub/absent"]):
            extra = {} if paths is None else {"test_paths": paths}
            spec = MODULE.load_spec(_spec(self.tmp, mutations, **extra))
            with self.subTest(paths=paths), self.assertRaisesRegex(
                ValueError, "no such test path in the stand-in"
            ):
                MODULE.mutate(spec, root=self.root, python=PY, workdir=self.tmp / "w")

    def test_standin_run_takes_test_paths(self) -> None:
        self._deep_tests()
        original = MODULE.repo_root
        MODULE.repo_root = lambda start=None: self.root
        self.addCleanup(setattr, MODULE, "repo_root", original)
        out = io.StringIO()
        with redirect_stdout(out):
            status = MODULE.main(["standin", "fakepkg", str(self.tmp / "s"), "--run", PY,
                                  "--tests", "sub/tests", "--json"])
        # No trailing pytest arguments: Python 3.8's argparse rejects
        # "-- -q" here as unrecognized (seen in the 3.8 CI lane).
        self.assertEqual(status, 0)
        self.assertIn("1 passed", json.loads(out.getvalue())["run"]["summary"])
        with redirect_stderr(io.StringIO()):
            self.assertEqual(MODULE.main(["standin", "fakepkg", str(self.tmp / "s"),
                                          "--run", PY, "--tests", "../x"]), 2)

    def test_main_exit_status_and_json(self) -> None:
        spec = _spec(
            self.tmp, [{"label": "commute", "file": "core.py", "old": "2 * x", "new": "x * 2"}]
        )
        original = MODULE.repo_root
        MODULE.repo_root = lambda start=None: self.root
        try:
            out = io.StringIO()
            with redirect_stdout(out):
                status = MODULE.main(["mutate", str(spec), "--json"])
            self.assertEqual(status, 1)
            self.assertEqual(json.loads(out.getvalue())["survived"], ["commute"])
            for bad in (self.tmp / "missing.json", self.tmp / "broken.json"):
                if bad.name == "broken.json":
                    bad.write_text("{not json")
                with redirect_stderr(io.StringIO()):
                    self.assertEqual(MODULE.main(["mutate", str(bad)]), 2)
        finally:
            MODULE.repo_root = original


def _venv_with(tmp: Path, direct_url) -> str:
    """A bare venv whose site-packages holds a ``standin-dist`` record, or nothing."""
    env = tmp / "venv"
    try:
        subprocess.run([PY, "-m", "venv", "--without-pip", str(env)], check=True,
                       capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise unittest.SkipTest(f"cannot create a venv: {exc}") from None
    python = next(p for p in (env / "bin/python", env / "Scripts/python.exe") if p.exists())
    purelib = subprocess.run(
        [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if direct_url is not None:
        record = Path(purelib) / "standin_dist-1.0.dist-info"
        record.mkdir(parents=True)
        (record / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: standin-dist\nVersion: 1.0\n")
        (record / "direct_url.json").write_text(direct_url)
    return str(python)


class EditableInstallTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _ask(self, direct_url):
        return MODULE.editable_install(_venv_with(self.tmp, direct_url), "standin-dist")

    def test_an_editable_install_is_found_by_its_pep_610_record(self) -> None:
        url = json.dumps({"url": "file:///src/standin", "dir_info": {"editable": True}})
        self.assertEqual(self._ask(url), "file:///src/standin")

    def test_an_editable_record_without_url_still_counts(self) -> None:
        self.assertEqual(self._ask(json.dumps({"dir_info": {"editable": True}})), "")

    def test_a_regular_or_unreadable_record_or_none_is_not_editable(self) -> None:
        for record in (
            json.dumps({"url": "file:///w.whl", "archive_info": {}}),
            json.dumps({"url": "file:///src", "dir_info": {}}),
            json.dumps({"url": "file:///src", "dir_info": {"editable": "yes"}}),
            json.dumps(["not", "a", "mapping"]),
            "{not json",
            "",
            None,
        ):
            with self.subTest(record=record):
                shutil.rmtree(self.tmp / "venv", ignore_errors=True)
                self.assertIsNone(self._ask(record))

    def test_an_interpreter_that_cannot_answer_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot run"):
            MODULE.editable_install(str(self.tmp / "no-such-python"))
        original = MODULE.subprocess.run
        self.addCleanup(setattr, MODULE.subprocess, "run", original)
        for status, out, err in ((1, "", "Traceback\nboom"), (0, "42\n", ""), (0, "x", "")):
            MODULE.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(
                a, status, out, err)
            with self.subTest(out=out), self.assertRaisesRegex(ValueError, "cannot ask"):
                MODULE.editable_install("py")

    def _patched(self, answer):
        calls = []
        original = MODULE.editable_install

        def fake(python, distribution=MODULE.DISTRIBUTION):
            calls.append(python)
            return answer

        MODULE.editable_install = fake
        self.addCleanup(setattr, MODULE, "editable_install", original)
        return calls

    def test_only_runs_that_import_scikitplot_are_checked(self) -> None:
        calls = self._patched("file:///src")
        MODULE.refuse_editable("py", ["maint/_maintenance/tests/test_t.py"])
        self.assertEqual(calls, [])
        for targets in (["scikitplot/x/tests"], ["a/t.py", "scikitplot"]):
            with self.subTest(targets=targets), self.assertRaisesRegex(
                ValueError, r"editable mode \(file:///src\).*Pass --python"
            ):
                MODULE.refuse_editable("py", targets)

    def test_a_regular_install_or_none_runs(self) -> None:
        calls = self._patched(None)
        MODULE.refuse_editable("py", ["scikitplot/x/tests"])
        self.assertEqual(calls, ["py"])

    def test_mutate_and_standin_refuse_before_building_anything(self) -> None:
        self._patched("")
        root = _checkout(self.tmp / "repo")
        good = [{"label": "x", "file": "core.py", "old": "2 * x", "new": "x"}]
        spec = MODULE.load_spec(_spec(self.tmp, good))
        with self.assertRaisesRegex(ValueError, "no url.*Pass --python"):
            MODULE.mutate(spec, root=root, python="py", workdir=self.tmp / "w")
        tool = {"tests": ["scikitplot/fakepkg/tests/test_core.py"],
                "mutations": [{**good[0], "file": "scikitplot/fakepkg/core.py"}]}
        (self.tmp / "tool.json").write_text(json.dumps(tool))
        spec = MODULE.load_spec(self.tmp / "tool.json")
        with self.assertRaisesRegex(ValueError, "editable mode"):
            MODULE.mutate(spec, root=root, python="py", workdir=self.tmp / "w")
        self.assertFalse((self.tmp / "w").exists())
        original = MODULE.repo_root
        MODULE.repo_root = lambda start=None: root
        self.addCleanup(setattr, MODULE, "repo_root", original)
        err = io.StringIO()
        with redirect_stderr(err):
            status = MODULE.main(["standin", "fakepkg", str(self.tmp / "s"), "--run", "py"])
        self.assertEqual(status, 2)
        self.assertIn("Pass --run", err.getvalue())

    def test_a_lane_run_refuses_after_the_version_check(self) -> None:
        self._patched("file:///src")
        root = _checkout(self.tmp / "repo")
        lanes = {"lanes": {"3.10": {"numpy": "1.21.2"}},
                 "packages": {"fakepkg": {}}, "left_out": {}}

        def probe(python):
            return {"python": "3.10", "numpy": "1.21.2"}

        with self.assertRaisesRegex(ValueError, "Pass --run"):
            MODULE.run_lane(lanes, "3.10", root=root, python="py",
                            workdir=self.tmp / "w", probe=probe)
        self.assertFalse((self.tmp / "w").exists())


@unittest.skipUnless(HAS_PYTEST and HAS_GIT, "the runs need pytest and git")
class ToolMutationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = _git_checkout(self.tmp / "repo")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_copy_holds_the_working_files_only(self) -> None:
        (self.root / TOOL_FILE).write_text(TOOL + "# edited, not committed\n")
        dest = MODULE.copy_checkout(self.root, self.tmp / "copy")
        files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
        self.assertEqual(files, sorted([MODULE.MARKER, ".gitignore", "pytest.ini",
                                        TOOL_FILE, TOOL_TESTS, "untracked.txt"]))
        self.assertIn("# edited", (dest / TOOL_FILE).read_text())
        # Rebuilt in place on a second run; a foreign folder is refused.
        (dest / "stray.txt").write_text("x")
        MODULE.copy_checkout(self.root, dest)
        self.assertFalse((dest / "stray.txt").exists())
        foreign = self.tmp / "foreign"
        foreign.mkdir()
        (foreign / "keep.txt").write_text("mine")
        with self.assertRaises(ValueError):
            MODULE.copy_checkout(self.root, foreign)
        self.assertTrue((foreign / "keep.txt").exists())

    def test_a_behaviour_change_is_killed_and_a_no_op_survives(self) -> None:
        spec = MODULE.load_spec(_tool_spec(self.tmp, [
            {"label": "triple", "file": TOOL_FILE, "old": "2 * x", "new": "3 * x"},
            {"label": "commute", "file": TOOL_FILE, "old": "2 * x", "new": "x * 2"},
            {"label": "zero", "file": TOOL_FILE, "old": "2 * x", "new": "0"},
        ]))
        work = self.tmp / "w"
        report = MODULE.mutate(spec, root=self.root, python=PY, workdir=work)
        killed = {r["label"]: r["killed"] for r in report["results"]}
        # Each mutation starts from the original text, not the previous one.
        self.assertEqual(killed, {"triple": True, "commute": False, "zero": True})
        self.assertEqual((self.root / TOOL_FILE).read_text(), TOOL)
        self.assertEqual((work / "checkout" / TOOL_FILE).read_text(), TOOL)
        self.assertEqual(list((work / "checkout").rglob("__pycache__")), [])
        self.assertIn("1 passed", report["baseline"]["summary"])

    def test_unusable_specs_are_errors(self) -> None:
        cases = (
            [{"label": "x", "file": TOOL_FILE, "old": "absent", "new": ""}],
            [{"label": "x", "file": "maint/missing.py", "old": "a", "new": "b"}],
        )
        for mutations in cases:
            with self.subTest(mutations=mutations), self.assertRaises(ValueError):
                spec = MODULE.load_spec(_tool_spec(self.tmp, mutations))
                MODULE.mutate(spec, root=self.root, python=PY, workdir=self.tmp / "w")
        (self.root / TOOL_FILE).write_text(TOOL.replace("2 *", "5 *"))
        spec = MODULE.load_spec(_tool_spec(
            self.tmp, [{"label": "x", "file": TOOL_FILE, "old": "5 * x", "new": "x"}]))
        with self.assertRaisesRegex(ValueError, "unmutated suite does not pass"):
            MODULE.mutate(spec, root=self.root, python=PY, workdir=self.tmp / "w")

    def test_main_runs_a_tool_spec(self) -> None:
        spec = _tool_spec(
            self.tmp, [{"label": "commute", "file": TOOL_FILE, "old": "2 * x", "new": "x * 2"}]
        )
        original = MODULE.repo_root
        MODULE.repo_root = lambda start=None: self.root
        try:
            out = io.StringIO()
            with redirect_stdout(out):
                status = MODULE.main(["mutate", str(spec), "--json"])
        finally:
            MODULE.repo_root = original
        self.assertEqual(status, 1)
        self.assertEqual(json.loads(out.getvalue())["survived"], ["commute"])

    def test_without_git_a_tool_spec_is_refused(self) -> None:
        original = MODULE.shutil.which
        MODULE.shutil.which = lambda name: None
        try:
            with self.assertRaisesRegex(ValueError, "needs git"):
                MODULE.copy_checkout(self.root, self.tmp / "copy")
        finally:
            MODULE.shutil.which = original


LANE_FILE = SCRIPT.parent / "numpy_floor_lanes.json"
REPO = SCRIPT.parents[2]


def _lanes(**changes) -> dict:
    data = {
        "format": 1,
        "requires": ["pytest"],
        "lanes": {"3.10": {"numpy": "1.21.2"}, "3.9": {"numpy": "1.20.0", "requires": ["pillow!=10.4.0"], "runner": "ubuntu-24.04", "why": "w"}},
        "packages": {
            "fakepkg": {"deselect": {"3.10": ["scikitplot/fakepkg/tests/test_core.py::test_double"]}, "why": "w"},
            "helper": {"python": "3.10", "with": ["fakepkg"], "why": "w"},
        },
        "left_out": {"other": "a reason"},
    }
    data.update(changes)
    return data


class LaneFileTests(unittest.TestCase):
    """load_lanes refuses every malformed lane file with its reason."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "lanes.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def load(self, data):
        self.path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return MODULE.load_lanes(self.path)

    def refused(self, data, text: str) -> None:
        with self.assertRaises(ValueError) as caught:
            self.load(data)
        self.assertIn(text, str(caught.exception))

    def test_a_good_file_loads_with_defaults(self) -> None:
        data = _lanes()
        del data["left_out"]
        self.assertEqual(self.load(data)["left_out"], {})

    def test_each_mistake_is_named(self) -> None:
        lane = {"numpy": "1.21.2"}
        cases = [
            ("{", "cannot read"),
            ("[]", "JSON object"),
            (_lanes(extra=1), "unknown lane-file keys"),
            (_lanes(format=2), "'format' must be 1"),
            (_lanes(requires=["numpy>=1.20"]), "pinned by each lane"),
            (_lanes(requires=["NumPy"]), "pinned by each lane"),
            (_lanes(requires=[""]), "non-empty strings"),
            (_lanes(requires=["=bad"]), "not a requirement"),
            (_lanes(lanes={}), "'lanes' must be"),
            (_lanes(lanes={"3": lane}), "not a Python version"),
            (_lanes(lanes={"3.10": {"numpy": "1.21"}}), "release X.Y.Z"),
            (_lanes(lanes={"3.10": {**lane, "pins": []}}), "keys must be among"),
            (_lanes(lanes={"3.10": {**lane, "requires": ["x"]}}), "needs a 'why'"),
            (_lanes(lanes={"3.10": {**lane, "runner": "ubuntu-24.04"}}), "needs a 'why'"),
            (_lanes(lanes={"3.10": {**lane, "runner": "", "why": "w"}}), "'runner' must be"),
            (_lanes(lanes={"3.10": {**lane, "requires": ["numpy==2"], "why": "w"}}), "pinned by each lane"),
            (_lanes(packages={}), "'packages' must be"),
            (_lanes(packages={"a-b": {}}), "not an identifier"),
            (_lanes(packages={"a": {"skip": 1}}), "keys must be among"),
            (_lanes(packages={"a": {"python": "3", "why": "w"}}), "'python' must be X.Y"),
            (_lanes(packages={"a": {"with": "b"}}), "non-empty strings"),
            (_lanes(packages={"a": {"deselect": {"3.7": []}, "why": "w"}}), "unknown lane"),
            (_lanes(packages={"a": {"deselect": ["scikitplot/b/tests/t.py::x"], "why": "w"}}), "is not a test of"),
            (_lanes(packages={"a": {"deselect": ["scikitplot/a/tests/t.py"], "why": "w"}}), "is not a test of"),
            (_lanes(packages={"a": {"python": "3.10"}}), "needs a 'why'"),
            (_lanes(left_out={"a": ""}), "maps a package"),
            (_lanes(left_out={"fakepkg": "r"}), "both run and left out"),
        ]
        for data, text in cases:
            with self.subTest(text=text, data=data):
                self.refused(data, text)

    def test_the_committed_file_is_valid_and_complete(self) -> None:
        lanes = MODULE.load_lanes(LANE_FILE)
        self.assertEqual(MODULE.unaccounted(lanes, REPO), {"missing": [], "gone": []})
        for lane in lanes["lanes"]:
            for item in MODULE.lane_plan(lanes, lane):
                for node in item["deselect"]:
                    self.assertIsNone(MODULE._stale(REPO, node), node)


class LanePlanTests(unittest.TestCase):
    """What each lane installs and runs."""

    def test_matrix_requirements_and_plan(self) -> None:
        lanes = _lanes()
        self.assertEqual(
            MODULE.lane_matrix(lanes),
            {
                "include": [
                    {"python": "3.9", "numpy": "1.20.0", "runner": "ubuntu-24.04"},
                    {"python": "3.10", "numpy": "1.21.2", "runner": MODULE.DEFAULT_RUNNER},
                ]
            },
        )
        self.assertEqual(MODULE.lane_requirements(lanes, "3.9"), ["numpy==1.20.0", "pytest", "pillow!=10.4.0"])
        self.assertEqual(MODULE.lane_requirements(lanes, "3.10"), ["numpy==1.21.2", "pytest"])
        on_39 = {i["package"]: i for i in MODULE.lane_plan(lanes, "3.9")}
        on_310 = {i["package"]: i for i in MODULE.lane_plan(lanes, "3.10")}
        self.assertEqual([on_39["fakepkg"]["runs"], on_39["helper"]["runs"]], [True, False])
        self.assertEqual(on_39["fakepkg"]["deselect"], [])
        self.assertEqual(on_310["fakepkg"]["deselect"], ["scikitplot/fakepkg/tests/test_core.py::test_double"])
        self.assertEqual(on_310["helper"]["with"], ["fakepkg"])
        lanes["packages"]["fakepkg"]["deselect"] = ["scikitplot/fakepkg/tests/test_core.py::test_double"]
        self.assertEqual(MODULE.lane_plan(lanes, "3.9")[0]["deselect"], ["scikitplot/fakepkg/tests/test_core.py::test_double"])
        with self.assertRaises(ValueError):
            MODULE.lane_requirements(lanes, "3.7")

    def test_unaccounted_submodules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkout(Path(tmp) / "repo")
            (root / "scikitplot" / "newpkg" / "tests").mkdir(parents=True)
            gaps = MODULE.unaccounted(_lanes(), root)
        self.assertEqual(gaps, {"missing": ["newpkg"], "gone": ["helper", "other"]})


class LaneRunTests(unittest.TestCase):
    """run_lane checks the interpreter before it runs anything."""

    def setUp(self) -> None:
        if MODULE.editable_install(PY) is not None:
            # The refusal itself is tested in EditableInstallTests.
            self.skipTest("this interpreter has scikit-plots installed editable; "
                          "lane runs refuse it")
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = _checkout(self.tmp / "repo")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_lane(self, lanes, lane="3.10", found=("3.10", "1.21.2"), **kwargs):
        return MODULE.run_lane(
            lanes, lane, root=self.root, python=PY, workdir=self.tmp / "w",
            probe=lambda python: {"python": found[0], "numpy": found[1]}, **kwargs,
        )  # fmt: skip

    def test_refusals(self) -> None:
        cases = [
            ({"found": ("3.11", "1.21.2")}, "not the 3.10 lane"),
            ({"found": ("3.10", "2.0.0")}, "pins 1.21.2"),
            ({"found": ("3.10", None)}, "pins 1.21.2"),
            ({"only": ["nothing"]}, "not in the lane file"),
        ]
        for kwargs, text in cases:
            with self.subTest(text=text), self.assertRaises(ValueError) as caught:
                self.run_lane(_lanes(), **kwargs)
            self.assertIn(text, str(caught.exception))

    def test_a_stale_deselect_is_refused(self) -> None:
        for node, text in (
            ("scikitplot/fakepkg/tests/test_gone.py::test_double", "does not exist"),
            ("scikitplot/fakepkg/tests/test_core.py::test_triple", "has no test test_triple"),
        ):
            lanes = _lanes()
            lanes["packages"]["fakepkg"]["deselect"] = [node]
            with self.subTest(node=node), self.assertRaises(ValueError) as caught:
                self.run_lane(lanes)
            self.assertIn(text, str(caught.exception))

    @unittest.skipUnless(HAS_PYTEST, "the runs need pytest")
    def test_a_lane_runs_skips_and_deselects(self) -> None:
        lanes = _lanes(packages={"fakepkg": {}, "helper": {"python": "3.10", "why": "too new"}})
        report = self.run_lane(lanes, lane="3.9", found=("3.9", "1.20.0"), only=["fakepkg", "helper"])
        by_name = {r["package"]: r for r in report["results"]}
        self.assertEqual(by_name["fakepkg"]["status"], 0, by_name["fakepkg"]["summary"])
        self.assertIn("1 passed", by_name["fakepkg"]["summary"])
        self.assertEqual((by_name["helper"]["status"], by_name["helper"]["summary"]), (None, "skipped: too new"))
        self.assertEqual(report["failed"], [])
        deselected = self.run_lane(_lanes(), only=["fakepkg"])  # 3.10 deselects the only test
        self.assertEqual(deselected["failed"], ["fakepkg"])  # pytest: no tests ran (5)
        (self.root / "scikitplot/fakepkg/core.py").write_text("def double(x):\n    return 3 * x\n")
        broken = self.run_lane(lanes, lane="3.9", found=("3.9", "1.20.0"), only=["fakepkg"])
        self.assertEqual(broken["failed"], ["fakepkg"])
        self.assertTrue(broken["results"][0]["tail"])

    @unittest.skipUnless(HAS_PYTEST, "the runs need pytest")
    def test_with_copies_what_a_test_imports_late(self) -> None:
        # Imported inside the test, so --with-auto (import time) cannot see it.
        tests = self.root / "scikitplot" / "helper" / "tests"
        tests.mkdir()
        (tests / "__init__.py").write_text("")
        (tests / "test_late.py").write_text(
            "def test_late():\n    from scikitplot.fakepkg.core import double\n    assert double(2) == 4\n"
        )
        alone = _lanes(packages={"helper": {}})
        self.assertEqual(self.run_lane(alone, only=["helper"])["failed"], ["helper"])
        paired = _lanes(packages={"helper": {"with": ["fakepkg"]}})
        report = self.run_lane(paired, only=["helper"])
        self.assertEqual(report["failed"], [], report["results"][0]["summary"])

    def test_probe_reads_the_interpreter(self) -> None:
        found = MODULE.probe(PY)
        self.assertEqual(found["python"], "%d.%d" % sys.version_info[:2])
        with self.assertRaises(ValueError):
            MODULE.probe(str(self.tmp / "no-such-python"))


class LaneCommandLineTests(unittest.TestCase):
    def main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = MODULE.main(["lanes", str(LANE_FILE), *argv])
        return code, out.getvalue(), err.getvalue()

    def test_matrix_requirements_plan(self) -> None:
        code, out, _ = self.main("--matrix")
        self.assertEqual(code, 0)
        matrix = json.loads(out)
        self.assertEqual(matrix["include"][0], {"python": "3.8", "numpy": "1.20.0", "runner": "ubuntu-24.04"})
        self.assertEqual(matrix["include"][-1]["python"], "3.15")
        code, out, _ = self.main("--requirements", "--lane", "3.10")
        self.assertEqual((code, out.splitlines()[0]), (0, "numpy==1.21.2"))
        code, out, _ = self.main("--plan", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["missing"], [])

    def test_plan_fails_for_a_submodule_neither_run_nor_left_out(self) -> None:
        data = json.loads(LANE_FILE.read_text(encoding="utf-8"))
        del data["packages"]["rank_bm25"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lanes.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = MODULE.main(["lanes", str(path), "--plan"])
        self.assertEqual(code, 1)
        self.assertIn("scikitplot/rank_bm25 has tests but is neither run nor left out", err.getvalue())

    def test_usage_errors(self) -> None:
        self.assertEqual(self.main("--requirements")[0], 2)
        self.assertEqual(self.main("--run", PY)[0], 2)
        self.assertEqual(self.main("--requirements", "--lane", "2.7")[0], 2)
        with self.assertRaises(SystemExit):
            self.main("--matrix", "--plan")


if __name__ == "__main__":
    unittest.main()


class SkippedInTests(unittest.TestCase):
    """A survivor is only a weak test once the baseline skipped nothing."""

    def test_the_skipped_count_is_read_from_the_summary(self) -> None:
        for summary, expected in (
            ("40 passed, 3 skipped in 1.20s", 3),
            ("1 failed, 2538 passed, 15 skipped, 5 xfailed in 39s", 15),
            ("12 passed in 0.5s", 0),
            ("", 0),
            (None, 0),
            ("3 skippedx", 0),
        ):
            with self.subTest(summary=summary):
                self.assertEqual(MODULE.skipped_in(summary), expected)


class SkippedNoteTests(unittest.TestCase):
    """The text and JSON reports carry the baseline's skips."""

    def _main(self, results, summary, *argv):
        import contextlib
        import io
        from unittest import mock

        report = {"baseline": {"status": 0, "summary": summary, "tail": []}, "results": results}
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(MODULE, "load_spec", return_value={"memory_mib": None}), \
                mock.patch.object(MODULE, "mutate", return_value=report), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):  # fmt: skip
            status = MODULE.main(["mutate", "spec.json", *argv])
        return status, out.getvalue(), err.getvalue()

    def test_a_survivor_with_skips_in_the_baseline_says_so(self) -> None:
        status, out, err = self._main([{"label": "m", "killed": False, "summary": ""}], "9 passed, 2 skipped in 1s")
        self.assertEqual(status, 1)
        self.assertIn("1 survived", out)
        self.assertIn("skipped 2 test(s)", err)

    def test_no_note_without_a_survivor_or_without_skips(self) -> None:
        for results, summary in (
            ([{"label": "m", "killed": True, "summary": ""}], "9 passed, 2 skipped in 1s"),
            ([{"label": "m", "killed": False, "summary": ""}], "9 passed in 1s"),
        ):
            with self.subTest(summary=summary):
                _, _, err = self._main(results, summary)
                self.assertEqual(err, "")

    def test_json_reports_the_count(self) -> None:
        _, out, _ = self._main([{"label": "m", "killed": False, "summary": ""}], "9 passed, 4 skipped in 1s", "--json")
        self.assertEqual(json.loads(out)["baseline_skipped"], 4)


_FAKE_CORE = "def double(x):\n    return 2 * x\n"
#: The installed test reads the installed module next to it: under ``-I`` the
#: fake install is not on ``sys.path``, which is exactly what is under test.
_FAKE_TEST = (
    "from pathlib import Path\n"
    "ns = {}\n"
    "exec((Path(__file__).parent.parent / 'core.py').read_text(), ns)\n"
    "def test_double():\n"
    "    assert ns['double'](3) == 6\n"
)


class InstalledTests(unittest.TestCase):
    """``"against": "installed"``: mutate a build, never the checkout."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root, self.site = self.tmp / "checkout", self.tmp / "site"
        for base in (self.root, self.site):
            (base / "scikitplot" / "fake" / "tests").mkdir(parents=True)
            (base / "scikitplot" / "fake" / "core.py").write_text(_FAKE_CORE, encoding="utf-8")
            (base / "scikitplot" / "fake" / "tests" / "test_core.py").write_text(_FAKE_TEST, encoding="utf-8")
        self.spec = {
            "against": "installed",
            "tests": ["scikitplot/fake/tests/test_core.py"],
            "pytest_args": ["-q"],
            "mutations": [
                {"label": "doubles wrongly", "file": "scikitplot/fake/core.py",
                 "old": "2 * x", "new": "3 * x"},
                {"label": "same value", "file": "scikitplot/fake/core.py",
                 "old": "2 * x", "new": "x + x"},
            ],
        }  # fmt: skip

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, spec=None):
        return MODULE._mutate_installed(
            spec or self.spec, root=self.root, python=sys.executable,
            workdir=self.tmp / "work", site=self.site,
        )  # fmt: skip

    def test_mutations_edit_the_install_and_are_restored(self) -> None:
        report = self._run()
        self.assertEqual([r["killed"] for r in report["results"]], [True, False])
        self.assertEqual((self.site / "scikitplot/fake/core.py").read_text(encoding="utf-8"), _FAKE_CORE)
        self.assertEqual((self.root / "scikitplot/fake/core.py").read_text(encoding="utf-8"), _FAKE_CORE)
        self.assertEqual(list((self.site / "scikitplot/fake").rglob("*.pyc")), [])

    def test_a_stale_install_is_refused_before_anything_runs(self) -> None:
        (self.site / "scikitplot/fake/core.py").write_text(_FAKE_CORE + "# old build\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "rebuild and reinstall.*scikitplot/fake/core.py"):
            self._run()
        (self.site / "scikitplot/fake/tests/test_core.py").unlink()
        with self.assertRaisesRegex(ValueError, "not installed"):
            self._run()

    def test_an_anchor_must_occur_once_in_the_installed_file(self) -> None:
        spec = dict(self.spec, mutations=[{"label": "m", "file": "scikitplot/fake/core.py", "old": "nope", "new": "x"}])
        with self.assertRaisesRegex(ValueError, "occurs 0 times"):
            self._run(spec)

    def test_the_lookup_refuses_a_missing_install(self) -> None:
        with self.assertRaisesRegex(ValueError, "no regular install"):
            MODULE.installed_root(sys.executable, self.root, package="no_such_package_xyz_123")

    def test_the_spec_says_where_it_runs(self) -> None:
        def load(extra):
            path = self.tmp / "spec.json"
            path.write_text(json.dumps({**self.spec, **extra}), encoding="utf-8")
            return MODULE.load_spec(path)

        self.assertEqual(load({})["against"], "installed")
        self.assertEqual(load({"against": "checkout"})["against"], "checkout")
        bad = (
            ({"against": "wheel"}, "must be one of"),
            ({"tests": ["tools/maint_tools/tests/test_x.py"]}, "not under scikitplot/"),
        )
        for extra, message in bad:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                load(extra)
        package = self.tmp / "package.json"
        package.write_text(json.dumps({"package": "fakepkg", "against": "installed",
                                       "mutations": self.spec["mutations"]}), encoding="utf-8")  # fmt: skip
        with self.assertRaisesRegex(ValueError, "applies to a 'tests' spec only"):
            MODULE.load_spec(package)
