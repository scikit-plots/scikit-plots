# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tools/maint_tools/sweep_static.py (risk patterns in first-party code)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import textwrap
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "sweep_static.py"
SPEC = importlib.util.spec_from_file_location("sweep_static", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

#: One file holding one example of (nearly) every category, line by line.
RISKY = textwrap.dedent(
    """
    import hashlib, os, pickle, re, subprocess, tempfile, yaml, requests
    import xml.etree.ElementTree as ET
    from lxml import etree
    from pathlib import Path
    from urllib.request import urlopen


    def everything(s, tar, u, x, a, b):
        open("f")
        open("f", "rb")
        open("f", encoding="utf-8")
        Path("x").read_text()
        pickle.load(s)  # noqa: S301
        yaml.load(s)
        eval("1")
        subprocess.run("ls", shell=True)
        os.system("ls")
        tempfile.mktemp()
        tar.extractall(u)
        requests.get(u)
        urlopen(u)
        hashlib.md5(b"")
        ET.fromstring(s)
        etree.fromstring(s)
        print("x")
        assert x
        s.removeprefix("a")
        zip(a, b, strict=True)
        isinstance(x, int | str)
        re.sub(r"<[^>]+>", "", s)
        re.compile(r"<[^<>]+>")
        re.match(r"<[^>]+>", s)
        re.compile(r"^<a[^>]*>$")
        re.compile(r"(?P<name>[^/]+)/")
        re.search(rb"<[^<>]+>", s)
        re.compile(TAG_OK)
        parser.add_argument("--p", help="e.g. 10 for 10%.")
        try:
            pass
        except Exception:
            pass
        try:
            pass
        except:
            x = 1


    TAG_OK = r"<[^<>]+>"


    def mutable(a=[]):
        return a


    def annotated(x: list[int]) -> int | None:
        return None
    """
)


class _Repo:
    def __init__(self, files: dict) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        for rel, text in files.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    def close(self) -> None:
        self._tmp.cleanup()


class SweepTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = _Repo(
            {
                "scikitplot/__init__.py": "",
                "scikitplot/alpha/mod.py": RISKY,
                "scikitplot/alpha/tests/test_x.py": "eval('1')\n",
                "scikitplot/alpha/tests/helpers.py": "eval('1')\n",
                "scikitplot/alpha/conftest.py": "eval('1')\n",
                "scikitplot/externals/vendored.py": "eval('1')\n",
                "scikitplot/_externals/_sphinx_ext/_myext/x.py": "def f():\n    print(1)\n",
                "scikitplot/top.py": "def f():\n    assert True\n",
            }
        )

    def tearDown(self) -> None:
        self.repo.close()

    def categories(self, **kwargs) -> dict:
        found = {}
        for f in MODULE.sweep(self.repo.root, **kwargs):
            found.setdefault(f["category"], []).append(f)
        return found

    def test_every_category_of_the_risky_file_is_found_once(self) -> None:
        found = self.categories()
        expected = {
            "open-without-encoding", "path-text-without-encoding", "pickle-load",
            "yaml-unsafe-load", "eval-exec", "subprocess-shell", "os-system",
            "tempfile-mktemp", "extractall-without-filter", "requests-without-timeout",
            "urlopen-without-timeout", "weak-hash", "stdlib-xml-parse",
            "print-in-library", "assert-in-library", "floor-str-removeprefix",
            "floor-zip-strict", "floor-isinstance-union", "silent-broad-except",
            "bare-except", "mutable-default", "floor-annotation",
            "regex-unbounded-scan", "argparse-help-percent",
        }
        self.assertEqual(set(found), expected)
        mod = [f for c in found.values() for f in c if f["file"] == "scikitplot/alpha/mod.py"]
        by_category = {}
        for f in mod:
            by_category.setdefault(f["category"], []).append(f)
        self.assertTrue(all(len(v) == 1 for v in by_category.values()), by_category)

    def test_a_module_returned_by_an_import_call_is_resolved(self) -> None:
        self.repo.close()
        self.repo = _Repo(
            {
                "scikitplot/__init__.py": "",
                "scikitplot/beta/mod.py": textwrap.dedent(
                    """
                    import importlib
                    def f(p, name):
                        safe_import("pickle").load(p)
                        importlib.import_module("joblib").load(p)
                        __import__("cloudpickle").loads(p)
                        safe_import(name).load(p)  # not a constant: unknown module
                        safe_import("json").load(p)
                    """
                ),
            }
        )
        found = self.categories()
        self.assertEqual([f["line"] for f in found["pickle-load"]], [4, 6])
        self.assertEqual([f["line"] for f in found["joblib-load"]], [5])

    def test_lxml_and_binary_or_encoded_opens_are_not_findings(self) -> None:
        found = self.categories()
        self.assertEqual([f["code"] for f in found["stdlib-xml-parse"]], ["ET.fromstring(s)"])
        self.assertEqual([f["code"] for f in found["open-without-encoding"]], ['open("f")'])

    def test_encoding_from_a_splat_position_or_path_mode(self) -> None:
        self.repo.close()
        self.repo = _Repo(
            {
                "scikitplot/__init__.py": "",
                "scikitplot/gamma/mod.py": textwrap.dedent(
                    """
                    from pathlib import Path
                    UTF8 = dict(encoding="utf-8")
                    def f(path, data, kw):
                        path.open("rb")
                        Path(path).open("rb")
                        path.open(mode="wb")
                        path.open("r", -1, "utf-8")
                        open("f", "r", -1, "utf-8")
                        open("f", **UTF8)
                        path.read_text(**UTF8)
                        path.read_text("utf-8")
                        path.write_text(data, **kw)
                        path.write_text(data, "utf-8")
                        path.open()
                        Path(path).open("w")
                        path.read_text()
                        path.write_text(data)
                    """
                ),
            }
        )
        found = self.categories()
        self.assertEqual([f["line"] for f in found["open-without-encoding"]], [15, 16])
        self.assertEqual([f["line"] for f in found["path-text-without-encoding"]], [17, 18])

    def test_named_and_bytes_patterns_are_checked(self) -> None:
        source = textwrap.dedent(
            """
            import re
            BAD = r"<[^>]+>"
            BAD_BYTES: bytes = rb"<meta[^>]+charset"
            FINE = r"<[^<>]+>"
            re.compile(BAD)
            re.search(BAD_BYTES, b"")
            re.compile(FINE)
            re.compile(undefined)
            """
        )
        root = self.repo.root
        (root / "scikitplot" / "alpha" / "named.py").write_text(source, encoding="utf-8")
        lines = sorted(
            f["line"]
            for f in MODULE.sweep(root)
            if f["category"] == "regex-unbounded-scan" and f["file"].endswith("named.py")
        )
        self.assertEqual(lines, [6, 7])

    def test_unbounded_regex_scans(self) -> None:
        unbounded = MODULE._unbounded_scan
        for pattern in (r"<[^>]+>", r"<[^>\n]*>", r"\{\\[^}]*\}", r"<object\b[^<>]*>(.*?)</object>", r"x<v\s+([^>]+)>"):
            self.assertTrue(unbounded(pattern), pattern)
        for pattern in (r"<[^<>]+>", r"\{[^{}]*\}", r"^<a[^>]*>$", r"\A<[^>]+>", r"(?P<pre>://[^/\s]+)", r"(?<=a)[^b]+", r"[^>]+"):
            self.assertFalse(unbounded(pattern), pattern)

    def test_tests_conftest_and_vendored_code_are_left_out(self) -> None:
        files = {f["file"] for f in MODULE.sweep(self.repo.root)}
        self.assertFalse(any("tests/" in f or "conftest" in f or "externals/vendored" in f for f in files))
        self.assertNotIn("scikitplot/alpha/tests/helpers.py", files)

    def test_areas(self) -> None:
        areas = {f["file"]: f["area"] for f in MODULE.sweep(self.repo.root)}
        self.assertEqual(areas["scikitplot/alpha/mod.py"], "alpha")
        self.assertEqual(areas["scikitplot/_externals/_sphinx_ext/_myext/x.py"], "_sphinx_ext/_myext")
        self.assertEqual(areas["scikitplot/top.py"], "(package)")

    def test_a_matching_noqa_acknowledges_a_finding(self) -> None:
        (pickled,) = self.categories()["pickle-load"]
        self.assertTrue(pickled["acknowledged"])
        self.assertTrue(MODULE._acknowledged("x  # noqa", "eval-exec"))
        self.assertFalse(MODULE._acknowledged("x  # noqa: E501", "eval-exec"))
        self.assertTrue(MODULE._acknowledged("x  # noqa: E501, S307", "eval-exec"))

    def test_the_floor_decides_which_constructs_are_findings(self) -> None:
        floor = "floor-isinstance-union floor-zip-strict floor-str-removeprefix floor-annotation".split()
        at_39 = self.categories(floor=(3, 9))
        self.assertNotIn("floor-str-removeprefix", at_39)
        self.assertIn("floor-isinstance-union", at_39)
        self.assertEqual(at_39["floor-annotation"][0]["detail"], "annotated")
        at_310 = self.categories(floor=(3, 10))
        self.assertFalse(set(floor) & set(at_310))

    def test_syntax_the_floor_cannot_parse(self) -> None:
        source = "def f(x):\n    match x:\n        case 1:\n            return 1\n"
        repo = _Repo({"scikitplot/__init__.py": "", "scikitplot/m.py": source})
        try:
            (finding,) = MODULE.sweep(repo.root)
            self.assertEqual(finding["category"], "floor-syntax")
            self.assertIn(finding["line"], (2, 3, 4))  # where the parser reports it varies
            if sys.version_info >= (3, 10):  # an older parser refuses it at any floor
                self.assertEqual(MODULE.sweep(repo.root, floor=(3, 10)), [])
        finally:
            repo.close()

    def test_a_tree_without_the_package_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            MODULE.sweep(self.repo.root / "scikitplot")

    def test_two_sweeps_are_identical_and_sorted(self) -> None:
        one, two = MODULE.sweep(self.repo.root), MODULE.sweep(self.repo.root)
        self.assertEqual(one, two)
        self.assertEqual(one, sorted(one, key=lambda f: (f["file"], f["line"], f["category"])))


NEW_NAMES = """\
from __future__ import annotations
import sys
import tomllib
from typing import Any, Self, TypeAlias
from typing import TYPE_CHECKING
from functools import cache
if TYPE_CHECKING:
    from typing import Never
try:
    from typing import override
except ImportError:
    override = None
if sys.version_info >= (3, 11):
    from enum import StrEnum
else:
    from itertools import pairwise
if sys.version_info < (3, 12):
    from math import lcm
else:
    from itertools import batched
class C:
    from typing import LiteralString
def later():
    from typing import ReadOnly
"""


class StdlibNameTests(unittest.TestCase):
    """floor-stdlib-name: newer standard-library names imported at import time."""

    def setUp(self) -> None:
        self.repo = _Repo({"scikitplot/__init__.py": "", "scikitplot/alpha/new.py": NEW_NAMES})

    def tearDown(self) -> None:
        self.repo.close()

    def details(self, **kwargs) -> list:
        return [
            (f["line"], f["detail"])
            for f in MODULE.sweep(self.repo.root, **kwargs)
            if f["category"] == "floor-stdlib-name"
        ]

    def test_shields_gates_and_functions(self) -> None:
        # TYPE_CHECKING, try/except ImportError and function bodies never
        # run at import; a version gate covers names up to its bound (the
        # else of `>= 3.11` runs on 3.10 and older, so pairwise is a finding
        # on 3.8; the body of `< 3.12` runs on 3.11 and older).
        self.assertEqual(
            self.details(floor=(3, 8)),
            [(3, "tomllib"), (4, "typing.Self"), (4, "typing.TypeAlias"),
             (6, "functools.cache"), (16, "itertools.pairwise"), (18, "math.lcm"),
             (22, "typing.LiteralString")],
        )

    def test_the_floor_decides(self) -> None:
        self.assertEqual(
            self.details(floor=(3, 10)),
            [(3, "tomllib"), (4, "typing.Self"), (22, "typing.LiteralString")],
        )
        self.assertEqual(self.details(floor=(3, 11)), [])

    def test_a_table_file_extends_and_overrides(self) -> None:
        table = self.repo.root / "since.json"
        table.write_text(json.dumps({"typing": {"Any": "3.14", "Self": "3.8"}, "sys": {"": "3.99"}}), encoding="utf-8")
        merged = MODULE.load_stdlib_since(table)
        self.assertEqual(MODULE.STDLIB_SINCE["typing"]["Self"], (3, 11))  # not changed
        found = self.details(floor=(3, 10), stdlib_since=merged)
        self.assertIn((2, "sys"), found)
        self.assertIn((4, "typing.Any"), found)
        self.assertNotIn((4, "typing.Self"), found)
        table.write_text("[1]", encoding="utf-8")
        with self.assertRaises(ValueError):
            MODULE.load_stdlib_since(table)


NUMPY_USES = """\
import numpy as np
import numpy
from numpy import trapezoid, linalg as la
from numpy.exceptions import AxisError, ComplexWarning
from packaging.version import parse as parse_version
np_version = parse_version(np.__version__)
a = np.isdtype
b = np.linalg.vector_norm
c = la.matrix_norm
d = numpy.float_
e = np.mean
try:
    f = np.unique_values
except AttributeError:
    f = np.unique
if hasattr(np, "astype"):
    g = np.astype
if np.lib.NumpyVersion(np.__version__) >= "2.0.0":
    h = np.concat
else:
    h = np.product
if np_version < parse_version("2.0"):
    i = np.NaN
if np_version >= (1, 25):
    from numpy.exceptions import DTypePromotionError
def later():
    return np.cumulative_sum
"""


class NumpyNameTests(unittest.TestCase):
    """numpy-floor-name and numpy-removed-name (Rule 174)."""

    def setUp(self) -> None:
        self.repo = _Repo({"scikitplot/__init__.py": "", "scikitplot/alpha/np_uses.py": NUMPY_USES})

    def tearDown(self) -> None:
        self.repo.close()

    def found(self, **kwargs) -> list:
        return [
            (f["category"], f["line"], f["detail"])
            for f in MODULE.sweep(self.repo.root, **kwargs)
            if f["category"].startswith("numpy-")
        ]

    def test_names_guards_and_gates(self) -> None:
        self.assertEqual(
            self.found(),
            [
                ("numpy-floor-name", 3, "numpy.trapezoid"),
                ("numpy-floor-name", 4, "numpy.exceptions"),
                ("numpy-floor-name", 7, "numpy.isdtype"),
                ("numpy-floor-name", 8, "numpy.linalg.vector_norm"),
                ("numpy-floor-name", 9, "numpy.linalg.matrix_norm"),
                ("numpy-removed-name", 10, "numpy.float_"),
                ("numpy-floor-name", 27, "numpy.cumulative_sum"),
            ],
        )

    def test_the_numpy_floor_decides(self) -> None:
        at_2_0 = self.found(numpy_floor=(2, 0))
        self.assertEqual(
            [(c, line) for c, line, _ in at_2_0],
            [("numpy-removed-name", 10), ("numpy-floor-name", 27)],
        )

    def test_a_table_file_extends_and_overrides(self) -> None:
        table = self.repo.root / "np.json"
        table.write_text(json.dumps({"since": {"mean": "2.9", "isdtype": "1.0"}, "removed": {"float_": "3.0"}}), encoding="utf-8")
        since, removed = MODULE.load_numpy_names(table)
        self.assertEqual(MODULE.NUMPY_SINCE["isdtype"], (2, 0))  # not changed
        found = self.found(numpy_names=(since, removed))
        self.assertIn(("numpy-floor-name", 11, "numpy.mean"), found)
        self.assertNotIn(("numpy-floor-name", 7, "numpy.isdtype"), found)
        self.assertIn(("numpy-removed-name", 10, "numpy.float_"), found)
        table.write_text("[1]", encoding="utf-8")
        with self.assertRaises(ValueError):
            MODULE.load_numpy_names(table)


class ArgparsePercentTests(unittest.TestCase):
    """argparse-help-percent: only %% and %(name)s are safe in help."""

    def found(self, source: str) -> list:
        repo = _Repo({"scikitplot/__init__.py": "", "scikitplot/alpha/cli.py": source})
        try:
            return [f["line"] for f in MODULE.sweep(repo.root) if f["category"] == "argparse-help-percent"]
        finally:
            repo.close()

    def test_safe_and_unsafe_forms(self) -> None:
        source = "\n".join([
            "import argparse",
            "p = argparse.ArgumentParser(usage='%(prog)s [opts]')",
            "p.add_argument('--a', help='10%% of rows; default %(default)s; %(default)5.2f')",
            "p.add_argument('--b', help='e.g. 10 for 10%.')",
            "p.add_argument('--c', help='rate in %')",
            "p.add_argument('--d', help='%s rows')",
            "p.add_argument('--e', help=f'{n} items, 5%')",
            "p.add_argument('--f', help=f'{n}%% items')",
            "sub = p.add_subparsers()",
            "sub.add_parser('x', help='50% faster')",
            "argparse.ArgumentParser(description='100% safe: description is not formatted')",
            "p.add_argument('--g', help=TEXT)",
        ])
        self.assertEqual(self.found(source), [4, 5, 6, 7, 10])

    def test_each_finding_breaks_or_garbles_help(self) -> None:
        import argparse  # noqa: PLC0415 - the behaviour the rule predicts

        def rendered(text):
            parser = argparse.ArgumentParser(prog="x")
            parser.add_argument("--a", help=text)
            return parser.format_help()

        for text in ("e.g. 10 for 10%.", "rate in %", "%s rows", "50% faster"):
            try:
                shown = rendered(text)
            except (ValueError, TypeError, KeyError):
                continue  # refused (3.14 at add_argument) or --help crashes
            # Rendered, but not as written ("%s" shows the action's dict).
            self.assertNotEqual(shown, rendered(text.replace("%", "%%")))
        for text in ("10%% of rows", "default %(default)s"):
            parser = argparse.ArgumentParser(prog="x")
            parser.add_argument("--a", help=text, default=1)
            parser.format_help()


class NumpyAnnotationTests(unittest.TestCase):
    """A NumPy name in an annotation counts only where it is evaluated."""

    def found(self, source: str) -> list:
        repo = _Repo({"scikitplot/__init__.py": "", "scikitplot/alpha/ann.py": source})
        try:
            return [f["line"] for f in MODULE.sweep(repo.root) if f["category"] == "numpy-floor-name"]
        finally:
            repo.close()

    BODY = [
        "import numpy as np",
        "import numpy.typing as npt",
        "from typing import Callable, List",
        "def f(x: npt.NDArray) -> npt.NDArray:",
        "    local: npt.NDArray = x",
        "    return local",
        "module_level: npt.NDArray = None",
        'Alias = Callable[[List[str]], "npt.NDArray[np.float32]"]',
        "Built = Callable[[List[str]], npt.NDArray[np.float32]]",
        "value: object = np.isdtype",
    ]

    def test_strings_under_the_future_import(self) -> None:
        source = "\n".join(["from __future__ import annotations", *self.BODY])
        self.assertEqual(self.found(source), [10, 11])  # the alias and a value run

    def test_type_checking_only_names_are_not_counted(self) -> None:
        source = "\n".join([
            "from typing import TYPE_CHECKING, Callable",
            "import numpy as np",
            "if TYPE_CHECKING:",
            "    import numpy.typing as npt",
            "    EmbedFn = Callable[[list[str]], npt.NDArray[np.float32]]",
        ])
        self.assertEqual(self.found(source), [])

    def test_evaluated_without_the_future_import(self) -> None:
        # Signature and module-level annotations run; a local one never does.
        self.assertEqual(self.found("\n".join(self.BODY)), [4, 4, 7, 9, 10])

    def test_the_floor_decides(self) -> None:
        repo = _Repo({"scikitplot/__init__.py": "", "scikitplot/alpha/ann.py": "\n".join(self.BODY)})
        try:
            at_1_21 = [f["detail"] for f in MODULE.sweep(repo.root, numpy_floor=(1, 21)) if f["category"] == "numpy-floor-name"]
        finally:
            repo.close()
        self.assertEqual(at_1_21, ["numpy.isdtype"])


DOCTEST_HIDDEN = '''\
"""Module.

>>> Hidden()
"""
from __future__ import annotations

import typing
from typing import TYPE_CHECKING

from .runtime import Shown

if TYPE_CHECKING:
    from .types import Hidden, Other, Shown, Third
    import collections as Coll

if typing.TYPE_CHECKING:
    from .more import Fourth


def uses_hidden():
    """Use it.

    >>> uses_hidden(Hidden(1),
    ...             Other())
    >>> Shown()
    """


def imports_first():
    """Import it.

    >>> from scikitplot.alpha.types import Hidden
    >>> Hidden()
    >>> Third = 3
    >>> Third + 1
    """


class Klass:
    """Text only.

    >>> print("Hidden and Other in a string")
    >>> Fourth()
    >>> Coll.deque()
    """
'''


class DoctestHiddenNameTests(unittest.TestCase):
    """doctest-type-checking-name: examples that need a TYPE_CHECKING-only name."""

    def found(self, source: str) -> list:
        repo = _Repo({"scikitplot/__init__.py": "", "scikitplot/alpha/mod.py": source})
        try:
            return [(f["line"], f["detail"]) for f in MODULE.sweep(repo.root) if f["category"] == "doctest-type-checking-name"]
        finally:
            repo.close()

    def test_examples_that_need_a_hidden_name(self) -> None:
        self.assertEqual(
            self.found(DOCTEST_HIDDEN),
            [(3, "Hidden"), (23, "Hidden"), (23, "Other"), (43, "Fourth"), (44, "Coll")],  # a `...` line counts at its example
        )

    def test_nothing_hidden_nothing_found(self) -> None:
        source = DOCTEST_HIDDEN.replace("if TYPE_CHECKING:", "if False:").replace("if typing.TYPE_CHECKING:", "if False:")
        self.assertEqual(self.found(source), [])

    def test_an_example_that_binds_the_name_itself(self) -> None:
        source = "\n".join([
            "from typing import TYPE_CHECKING",
            "if TYPE_CHECKING:",
            "    from .types import Result",
            "def f():",
            '    """F.',
            "",
            "    >>> class Mine:",
            "    ...     def run(self):",
            "    ...         from .types import Result",
            "    ...         return Result()",
            '    """',
        ])
        self.assertEqual(self.found(source), [])

    def test_a_runtime_import_in_else_shows_the_name(self) -> None:
        source = "\n".join([
            "from typing import TYPE_CHECKING",
            "if TYPE_CHECKING:",
            "    from .types import Hidden",
            "else:",
            "    Hidden = object",
            "def f():",
            '    """F.',
            "",
            "    >>> Hidden()",
            '    """',
        ])
        self.assertEqual(self.found(source), [])


class LazyPackageInitTests(unittest.TestCase):
    """lazy-package-init: a module __getattr__ in a package __init__ needs a policy entry (Rule 176)."""

    LAZY = "def __getattr__(name):\n    raise AttributeError(name)\n"
    SIMPLE = "from . import _a\nfrom ._a import *\n__all__ = []\n__all__ += _a.__all__\n"

    def found(self, files, policy=None, **kwargs):
        repo = _Repo({"scikitplot/__init__.py": "", **files})
        try:
            return [(f["file"], f["line"]) for f in MODULE.sweep(repo.root, lazy_inits=policy, **kwargs) if f["category"] == "lazy-package-init"]
        finally:
            repo.close()

    def entry(self, kind="import-cost"):
        return {"kind": kind, "why": "measured"}

    def test_lazy_needs_an_entry_simple_does_not(self):
        files = {"scikitplot/simple/__init__.py": self.SIMPLE, "scikitplot/lazy/__init__.py": self.LAZY,
                 "scikitplot/lazy/mod.py": self.LAZY}  # a module's __getattr__ is not a package init
        self.assertEqual(self.found(files, {}), [("scikitplot/lazy/__init__.py", 1)])
        self.assertEqual(self.found(files, {"scikitplot/lazy/__init__.py": self.entry()}), [])

    def test_a_stale_entry_is_reported(self):
        files = {"scikitplot/simple/__init__.py": self.SIMPLE}
        policy = {"scikitplot/simple/__init__.py": self.entry(), "scikitplot/gone/__init__.py": self.entry()}
        self.assertEqual(self.found(files, policy), [("scikitplot/gone/__init__.py", 0), ("scikitplot/simple/__init__.py", 0)])
        self.assertEqual(self.found(files, policy, exclude=["scikitplot/gone/**"]), [("scikitplot/simple/__init__.py", 0)])

    def test_the_checkout_policy_is_the_default(self):
        policy_file = {"format": 1, "packages": {"scikitplot/lazy/__init__.py": self.entry("guard")}}
        files = {"scikitplot/lazy/__init__.py": self.LAZY, MODULE.LAZY_INIT_POLICY: json.dumps(policy_file)}
        self.assertEqual(self.found(files), [])
        del files[MODULE.LAZY_INIT_POLICY]
        self.assertEqual(self.found(files), [("scikitplot/lazy/__init__.py", 1)])

    def test_the_policy_is_validated(self):
        good = {"kind": "memory", "why": "w"}
        cases = [
            ("{", "lazy-init policy"),
            (json.dumps([]), "expected"),
            (json.dumps({"format": 2, "packages": {}}), "expected"),
            (json.dumps({"format": 1, "extra": 1}), "expected"),
            (json.dumps({"format": 1, "packages": []}), "must be an object"),
            (json.dumps({"format": 1, "packages": {"scikitplot/x.py": good}}), "not a package __init__.py"),
            (json.dumps({"format": 1, "packages": {"other/x/__init__.py": good}}), "not a package __init__.py"),
            (json.dumps({"format": 1, "packages": {"scikitplot/x/__init__.py": {"kind": "memory"}}}), "exactly 'kind' and 'why'"),
            (json.dumps({"format": 1, "packages": {"scikitplot/x/__init__.py": {"kind": "speed", "why": "w"}}}), "kind must be one of"),
            (json.dumps({"format": 1, "packages": {"scikitplot/x/__init__.py": {"kind": "memory", "why": " "}}}), "must say why"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.json"
            for text, message in cases:
                with self.subTest(message=message):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError) as caught:
                        MODULE.load_lazy_inits(path)
                    self.assertIn(message, str(caught.exception))
            path.write_text(json.dumps({"format": 1, "packages": {"scikitplot/x/__init__.py": good}}), encoding="utf-8")
            self.assertEqual(MODULE.load_lazy_inits(path), {"scikitplot/x/__init__.py": good})

    def test_the_committed_policy_loads(self):
        policy = MODULE.load_lazy_inits(SCRIPT.parents[2] / MODULE.LAZY_INIT_POLICY)
        self.assertIn("scikitplot/mcp/__init__.py", policy)


class EncodingLookalikeTests(unittest.TestCase):
    """``encoding-lookalike``: a first or second line a loose PEP 263 match misreads."""

    def _found(self, files: dict) -> list:
        repo = _Repo(dict({"scikitplot/__init__.py": ""}, **files))
        self.addCleanup(repo.close)
        return [
            (f["file"], f["line"], f["detail"])
            for f in MODULE.sweep(repo.root)
            if f["category"] == "encoding-lookalike"
        ]

    def test_prose_naming_no_codec_is_reported(self) -> None:
        # The case the CodeQL extractor refused: its encoding became 'the'.
        found = self._found({
            "scikitplot/a.py": '"""\nCanonical encoding: the one rule.\n"""\n',
            "scikitplot/b.py": "# encoding=thing\nx = 1\n",
            "scikitplot/c.py": "x = 1\n# coding: nonsense-codec\n",
        })
        self.assertEqual(
            [(f, n) for f, n, _ in found],
            [("scikitplot/a.py", 2), ("scikitplot/b.py", 1), ("scikitplot/c.py", 2)],
        )
        self.assertIn("'the'", found[0][2])

    def test_real_codecs_and_later_lines_are_not_reported(self) -> None:
        found = self._found({
            "scikitplot/a.py": "# -*- coding: utf-8 -*-\nx = 1\n",
            "scikitplot/b.py": '"""Text encoding: utf-8 is assumed."""\n',
            "scikitplot/c.py": "#!/usr/bin/env python\n# vim: set fileencoding=latin-1 :\n",
            "scikitplot/d.py": '"""\nDoc.\n\nCanonical encoding: the rule.\n"""\n',
            "scikitplot/e.py": '"""\nCanonical encoding, the one rule.\n"""\n',
        })
        self.assertEqual(found, [])

    def test_the_repository_has_none(self) -> None:
        root = SCRIPT.resolve().parents[2]
        found = [f for f in MODULE.sweep(root) if f["category"] == "encoding-lookalike"]
        self.assertEqual(found, [])


class CommandLineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = _Repo({"scikitplot/__init__.py": "", "scikitplot/alpha/mod.py": RISKY})

    def tearDown(self) -> None:
        self.repo.close()

    def run_main(self, *args: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = MODULE.main(["--root", str(self.repo.root), *args])
        return code, out.getvalue(), err.getvalue()

    def test_summary_list_and_json(self) -> None:
        code, out, _ = self.run_main()
        self.assertEqual(code, 0)
        self.assertIn("pickle-load", out)
        self.assertRegex(out, r"pickle-load +new +0 +acknowledged +1")
        code, out, _ = self.run_main("--list", "eval-exec")
        self.assertEqual(out.strip(), 'scikitplot/alpha/mod.py:16: eval("1")')
        target = self.repo.root / "s.json"
        self.run_main("--json", str(target))
        data = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual((data["format"], data["floor"]), (1, "3.8"))
        self.assertTrue(data["findings"])

    def test_fail_on_counts_only_unacknowledged_findings(self) -> None:
        self.assertEqual(self.run_main("--fail-on", "pickle-load")[0], 0)
        code, _, err = self.run_main("--fail-on", "eval-exec")
        self.assertEqual(code, 1)
        self.assertIn("1 unacknowledged finding(s) in eval-exec", err)

    def test_categories_and_bad_floor(self) -> None:
        code, out, _ = self.run_main("--categories")
        self.assertEqual(code, 0)
        self.assertEqual(len(out.strip().splitlines()), len(MODULE.CATEGORIES))
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                MODULE.main(["--floor", "3"])



class ImportResolutionTests(unittest.TestCase):
    """import-*: relative imports inside the package, held by the import policy."""

    AREA = "scikitplot/area/"
    #: One example of each category, in a file that sits in a chain of packages.
    MOD = textwrap.dedent(
        """
        import importlib
        import importlib.util
        import sys
        import scikitplot.area.other
        from scikitplot.area import other
        try:
            from ._dep import x
        except Exception:
            from _dep import x
        sys.path.insert(0, "here")
        sys.path[:0] = ["here"]
        spec = importlib.util.spec_from_file_location("m", "m.py")
        mod = importlib.import_module("scikitplot.area.other")
        """
    )
    #: The forms the categories leave alone.
    CLEAN = textwrap.dedent(
        """
        import importlib
        import sys
        from . import other
        from .other import x
        if __package__:
            from ._dep import y
        else:
            from _dep import y
        mod = importlib.import_module(".other", package=__package__)
        found = "here" in sys.path
        """
    )

    def files(self, **extra):
        return {
            "scikitplot/__init__.py": "",
            "scikitplot/area/__init__.py": "",
            "scikitplot/area/other.py": "",
            "scikitplot/area/mod.py": self.MOD,
            "scikitplot/area/clean.py": self.CLEAN,
            "scikitplot/area/tests/__init__.py": "",
            "scikitplot/area/tests/test_mod.py": "import scikitplot.area.other\neval('1')\n",
            "scikitplot/area/scripts/run.py": "from scikitplot.area import other\nimport importlib\nimportlib.import_module('scikitplot.area')\n",
            "scikitplot/beta/__init__.py": "",
            "scikitplot/beta/mod.py": "import scikitplot.area.other\n",
            **extra,
        }

    def policy(self, sites=None, enforced=(AREA,)):
        return {"enforced": tuple(enforced), "sites": sites or {}}

    def found(self, files=None, policy=None, **kwargs):
        repo = _Repo(files if files is not None else self.files())
        try:
            return [
                (f["file"], f["line"], f["category"], f["acknowledged"], f["detail"])
                for f in MODULE.sweep(repo.root, import_policy=policy, **kwargs)
                if f["category"] in MODULE.IMPORT_CATEGORIES
            ]
        finally:
            repo.close()

    def by_file(self, rows):
        out = {}
        for file, _line, category, _ack, _detail in rows:
            out.setdefault(file, Counter())[category] += 1
        return out

    def test_each_category_in_an_enforced_area(self):
        got = self.by_file(self.found(policy=self.policy()))
        self.assertEqual(got["scikitplot/area/mod.py"], Counter({
            "import-absolute-self": 2, "import-fallback-by-exception": 1, "import-sys-path-edit": 2,
            "import-by-file-path": 1, "import-module-absolute-string": 1,
        }))
        self.assertNotIn("scikitplot/area/clean.py", got)  # the relative and __package__-decided forms
        self.assertNotIn("scikitplot/beta/mod.py", got)  # not enforced

    def test_test_files_get_the_import_categories_only(self):
        rows = self.found(policy=self.policy())
        test_rows = [r for r in rows if r[0] == "scikitplot/area/tests/test_mod.py"]
        self.assertEqual([r[2] for r in test_rows], ["import-absolute-self"])
        repo = _Repo(self.files())
        try:
            every = MODULE.sweep(repo.root, import_policy=self.policy())
        finally:
            repo.close()
        self.assertFalse([f for f in every if f["file"].endswith("test_mod.py") and f["category"] == "eval-exec"])

    def test_a_broken_package_chain_cannot_be_relative(self):
        got = self.by_file(self.found(policy=self.policy()))
        self.assertNotIn("scikitplot/area/scripts/run.py", got)  # scripts/ has no __init__.py

    def test_all_areas_is_a_report(self):
        rows = self.found(policy=self.policy(), import_areas="all")
        beta = [r for r in rows if r[0] == "scikitplot/beta/mod.py"]
        self.assertEqual([(r[2], r[3]) for r in beta], [("import-absolute-self", False)])
        self.assertEqual(self.found(policy=self.policy(enforced=())), [])
        with self.assertRaises(ValueError):
            self.found(policy=self.policy(), import_areas="some")

    def test_what_a_fallback_catches_is_named(self):
        for caught, name in (("Exception", "Exception"), ("(ImportError, ValueError)", "(ImportError, ValueError)"), ("", "everything")):
            with self.subTest(caught=caught):
                source = f"try:\n    from . import x\nexcept {caught}:\n    import x\n".replace("except :", "except:")
                rows = self.found(self.files(**{"scikitplot/area/mod.py": source}), self.policy())
                details = [r[4] for r in rows if r[0] == "scikitplot/area/mod.py"]
                self.assertEqual(len(details), 1)
                self.assertIn(f"when {name} is raised", details[0])

    def test_a_flat_import_retried_relative_is_a_fallback_too(self):
        cases = {
            "try:\n    import x\nexcept ImportError:\n    from . import x\n": 1,
            "try:\n    import x as y\nexcept ModuleNotFoundError:  # package\n    from .x import y\n": 1,
            "try:\n    from x import y\nexcept ImportError:\n    from ..x import y\n": 1,
            # a version shim between two absolute names is not a fallback
            "try:\n    import tomllib\nexcept ModuleNotFoundError:\n    import tomli as tomllib\n": 0,
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                rows = self.found(self.files(**{"scikitplot/area/mod.py": source}), self.policy())
                details = [r[4] for r in rows if r[0] == "scikitplot/area/mod.py"]
                self.assertEqual(len(details), expected)
                if expected:
                    self.assertIn("absolute import retried relative", details[0])

    def test_an_exact_count_acknowledges_and_noqa_does_not(self):
        entry = {"kind": "entry-point", "count": 2, "why": "run as a file"}
        rows = self.found(policy=self.policy({"scikitplot/area/mod.py": {"import-sys-path-edit": entry}}))
        sys_path = [r for r in rows if r[0] == "scikitplot/area/mod.py" and r[2] == "import-sys-path-edit"]
        self.assertEqual([r[3] for r in sys_path], [True, True])
        noqa = self.files(**{"scikitplot/area/mod.py": "import sys\nsys.path.append('x')  # noqa\n"})
        rows = [r for r in self.found(noqa, self.policy()) if r[0] == "scikitplot/area/mod.py"]
        self.assertEqual([(r[2], r[3]) for r in rows], [("import-sys-path-edit", False)])

    def test_a_count_that_differs_acknowledges_nothing(self):
        for count in (1, 3):
            with self.subTest(count=count):
                entry = {"kind": "ratchet", "count": count, "why": "w"}
                rows = self.found(policy=self.policy({"scikitplot/area/mod.py": {"import-sys-path-edit": entry}}))
                sys_path = [r for r in rows if r[0] == "scikitplot/area/mod.py" and r[2] == "import-sys-path-edit"]
                self.assertEqual([r[3] for r in sys_path], [False, False])
                self.assertTrue(all(f"lists {count} here, the code has 2" in r[4] for r in sys_path))

    def test_a_stale_entry_is_reported(self):
        entry = {"kind": "ratchet", "count": 1, "why": "w"}
        rows = self.found(policy=self.policy({"scikitplot/area/clean.py": {"import-by-file-path": entry}}))
        stale = [r for r in rows if r[0] == "scikitplot/area/clean.py"]
        self.assertEqual([(r[1], r[2], r[3]) for r in stale], [(0, "import-by-file-path", False)])
        self.assertIn("stale import-policy entry", stale[0][4])
        excluded = self.found(policy=self.policy({"scikitplot/area/clean.py": {"import-by-file-path": entry}}),
                              exclude=["scikitplot/area/clean.py"])
        self.assertFalse([r for r in excluded if r[0] == "scikitplot/area/clean.py"])

    def test_the_policy_is_validated(self):
        good = {"kind": "isolation", "count": 1, "why": "w"}
        def doc(sites=None, enforced=("scikitplot/x/",), **extra):
            return json.dumps({"format": 1, "enforced": list(enforced), "sites": sites or {}, **extra})
        cases = [
            ("{", "import policy"),
            (json.dumps({"format": 2}), "expected"),
            (doc(extra=1), "expected"),
            (doc(enforced=("scikitplot/x",)), "'enforced' must list"),
            (doc(enforced=("other/x/",)), "'enforced' must list"),
            (json.dumps({"format": 1, "enforced": [], "sites": []}), "must be an object"),
            (doc({"scikitplot/y/a.py": {"import-sys-path-edit": good}}), "inside an enforced area"),
            (doc({"scikitplot/x/a.txt": {"import-sys-path-edit": good}}), "inside an enforced area"),
            (doc({"scikitplot/x/a.py": {}}), "at least one category"),
            (doc({"scikitplot/x/a.py": {"eval-exec": good}}), "category must be one of"),
            (doc({"scikitplot/x/a.py": {"import-sys-path-edit": {"kind": "isolation", "why": "w"}}}), "exactly 'kind', 'count' and 'why'"),
            (doc({"scikitplot/x/a.py": {"import-sys-path-edit": {**good, "kind": "habit"}}}), "kind must be one of"),
            (doc({"scikitplot/x/a.py": {"import-sys-path-edit": {**good, "count": 0}}}), "positive integer"),
            (doc({"scikitplot/x/a.py": {"import-sys-path-edit": {**good, "count": True}}}), "positive integer"),
            (doc({"scikitplot/x/a.py": {"import-sys-path-edit": {**good, "why": " "}}}), "must say why"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.json"
            for text, message in cases:
                with self.subTest(message=message, text=text[:60]):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError) as caught:
                        MODULE.load_import_policy(path)
                    self.assertIn(message, str(caught.exception))
            path.write_text(doc({"scikitplot/x/a.py": {"import-sys-path-edit": good}}), encoding="utf-8")
            loaded = MODULE.load_import_policy(path)
            self.assertEqual(loaded["enforced"], ("scikitplot/x/",))

    def _write(self, files, sites, allow_new=False):
        files = dict(files)
        files[MODULE.IMPORT_POLICY] = json.dumps({"format": 1, "about": "a", "enforced": [self.AREA], "sites": sites})
        repo = _Repo(files)
        try:
            path = repo.root / MODULE.IMPORT_POLICY
            findings = MODULE.sweep(repo.root)
            before = path.read_bytes()
            data, grew = MODULE.write_import_policy(findings, path, allow_new=allow_new)
            return data, grew, before, path.read_bytes()
        finally:
            repo.close()

    def test_writing_the_policy_only_lowers_counts(self):
        kept = {"kind": "entry-point", "count": 5, "why": "run as a file"}
        data, grew, _, after = self._write(self.files(), {"scikitplot/area/mod.py": {"import-sys-path-edit": kept},
                                                        "scikitplot/area/clean.py": {"import-by-file-path": {"kind": "ratchet", "count": 1, "why": "w"}}},
                                           allow_new=True)
        mod = data["sites"]["scikitplot/area/mod.py"]
        self.assertEqual(mod["import-sys-path-edit"], {"kind": "entry-point", "count": 2, "why": "run as a file"})
        self.assertEqual(mod["import-by-file-path"]["why"], MODULE.IMPORT_RATCHET_WHY)
        self.assertNotIn("scikitplot/area/clean.py", data["sites"])  # its only entry went to zero
        self.assertEqual(data["about"], "a")
        self.assertIn("scikitplot/area/mod.py: import-by-file-path", grew)
        self.assertEqual(json.loads(after), data)

    def test_growth_is_refused_without_allow_new(self):
        data, grew, before, after = self._write(self.files(), {})
        self.assertTrue(grew)
        self.assertEqual(before, after)  # nothing written

    def test_writing_twice_changes_nothing(self):
        files = self.files()
        first, _, _, written = self._write(files, {}, allow_new=True)
        second, grew, before, after = self._write(files, first["sites"])
        self.assertEqual(grew, [])
        self.assertEqual(json.loads(after), first)
        self.assertEqual(after, written)

    def test_the_command_line(self):
        repo = _Repo({**self.files(), MODULE.IMPORT_POLICY: json.dumps({"format": 1, "enforced": [self.AREA], "sites": {}})})
        try:
            root = ["--root", str(repo.root)]
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(MODULE.main(root + ["--fail-on", "import-sys-path-edit"]), 1)
                self.assertEqual(MODULE.main(root + ["--write-import-policy"]), 1)
                self.assertIn("would grow", err.getvalue())
                self.assertEqual(MODULE.main(root + ["--write-import-policy", "--allow-new"]), 0)
                self.assertEqual(MODULE.main(root + ["--fail-on", "import-sys-path-edit"]), 0)
                for bad in (["--allow-new"], ["--write-import-policy", "--import-areas", "all"],
                            ["--write-import-policy", "--exclude", "x"]):
                    with self.subTest(bad=bad), self.assertRaises(SystemExit) as caught:
                        MODULE.main(root + bad)
                    self.assertEqual(caught.exception.code, 2)
        finally:
            repo.close()

    def test_the_committed_policy_loads_and_holds(self):
        root = SCRIPT.parents[2]
        policy = MODULE.load_import_policy(root / MODULE.IMPORT_POLICY)
        self.assertIn("scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/", policy["enforced"])
        failing = [f for f in MODULE.sweep(root, import_policy=policy)
                   if f["category"] in MODULE.IMPORT_CATEGORIES and not f["acknowledged"]]
        self.assertEqual(failing, [])


if __name__ == "__main__":
    unittest.main()
