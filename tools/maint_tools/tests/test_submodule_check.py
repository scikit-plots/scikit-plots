# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tools/maint_tools/submodule_check.py (stand-in parent and mutation check)."""

from __future__ import annotations

import importlib.util
import io
import json
import runpy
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
            ):
                path = tmp / "spec.json"
                path.write_text(json.dumps(bad))
                with self.subTest(spec=bad), self.assertRaises(ValueError):
                    MODULE.load_spec(path)

    def test_the_committed_specs_are_valid(self) -> None:
        for path in sorted((SCRIPT.parent / "mutations").glob("*.json")):
            with self.subTest(spec=path.name):
                spec = MODULE.load_spec(path)
                package = SCRIPT.parents[2] / "scikitplot" / spec["package"]
                for item in spec["mutations"]:
                    text = (package / item["file"]).read_text(encoding="utf-8")
                    self.assertEqual(text.count(item["old"]), 1, item["label"])


@unittest.skipUnless(HAS_PYTEST, "the runs need pytest")
class RunTests(unittest.TestCase):
    def setUp(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
