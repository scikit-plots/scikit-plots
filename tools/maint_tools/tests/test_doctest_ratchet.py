# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tools/maint_tools/doctest_ratchet.py (docstring examples as a ratchet)."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "doctest_ratchet.py"
SPEC = importlib.util.spec_from_file_location("doctest_ratchet", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

PKG = "fakepkg_doctest_ratchet"

FILES = {
    "__init__.py": '"""\n>>> 1 + 1\n2\n"""\n',
    "good.py": 'def f():\n    """\n    >>> f()\n    3\n    """\n    return 3\n',
    "bad.py": 'def f():\n    """\n    >>> f()\n    4\n    >>> f() + 1\n    5\n    """\n    return 3\n',
    "net.py": (
        'def f():\n    """\n    >>> import socket\n'
        '    >>> socket.create_connection(("example.com", 80))  # doctest: +ELLIPSIS\n'
        "    <socket...>\n    \"\"\"\n"
    ),
    "files.py": (
        'def f():\n    """\n    >>> from pathlib import Path\n'
        '    >>> _ = Path("in.txt").write_text("hi", encoding="utf-8")\n'
        '    >>> Path("in.txt").read_text(encoding="utf-8")\n    \'hi\'\n    """\n'
    ),
    "sets/__init__.py": '"""\n>>> import os\n>>> os.environ["DOCTEST_RATCHET_SEEN"] = "1"\n"""\n',
    "reads/__init__.py": '"""\n>>> import os\n>>> "DOCTEST_RATCHET_SEEN" in os.environ\nFalse\n"""\n',
    "broken.py": 'raise ImportError("an optional dependency")\n',
    "plain.py": "X = 1\n",
    # Prints at import and at interpreter exit, even after the result is ready.
    "noisy.py": (
        'import atexit, sys\nprint("@@ noise {} [")\natexit.register(lambda: sys.stdout.write("} trailing ]"))\n'
        'def f():\n    """\n    >>> f()\n    1\n    """\n    return 1\n'
    ),
    "vend/__init__.py": '"""\n>>> 1\n2\n"""\n',
    "vend/vendor.lock.json": "{}\n",
    "upstream/__init__.py": '"""\n>>> 1\n2\n"""\n',
    "tests/__init__.py": '"""\n>>> 1\n2\n"""\n',
    "__main__.py": "import sys\nsys.exit(2)\n",
    "cli/__init__.py": '"""\n>>> 2 * 2\n4\n"""\n',
    "cli/__main__.py": '"""\n>>> 1\n1\n"""\nimport sys\nsys.exit(2)\n',
}


class _Tree(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        for rel, text in FILES.items():
            path = self.root / PKG / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def scan(self, **kw):
        kw.setdefault("baseline", {"exclude": [f"{PKG}.upstream"]})
        return MODULE.scan(sys.executable, root=self.root, package=PKG, cwd=self.root, **kw)


class ScanTests(_Tree):
    def test_each_module_gets_its_state(self):
        r = self.scan()
        self.assertEqual(r[f"{PKG}.good"]["state"], "ok")
        self.assertEqual((r[f"{PKG}.bad"]["state"], r[f"{PKG}.bad"]["failed"]), ("fail", 2))
        self.assertEqual(r[f"{PKG}.files"]["state"], "ok")  # wrote its input in a temporary folder
        self.assertFalse((self.root / "in.txt").exists())  # ...not in the folder the scan starts from
        self.assertEqual(r[PKG]["state"], "ok")  # the top package's own examples run too
        self.assertEqual(r[f"{PKG}.broken"]["state"], "import-error")
        self.assertIn("an optional dependency", r[f"{PKG}.broken"]["error"])
        self.assertNotIn(f"{PKG}.plain", r)  # no examples
        self.assertEqual(r[f"{PKG}.noisy"]["state"], "ok")  # output at import or exit is not the result

    def test_the_network_is_off_so_counts_do_not_depend_on_the_machine(self):
        r = self.scan()
        self.assertEqual(r[f"{PKG}.net"]["failed"], 1)
        self.assertIn("network access is disabled", r[f"{PKG}.net"]["report"])

    def test_vendored_tests_and_main_are_left_out(self):
        names = set(self.scan())
        for left_out in ("vend", "upstream", "tests", "__main__", "cli.__main__"):
            self.assertNotIn(f"{PKG}.{left_out}", names)
        self.assertIn(f"{PKG}.cli", names)
        self.assertEqual(MODULE.vendored(self.root, (f"{PKG}.upstream",), PKG), [f"{PKG}.upstream", f"{PKG}.vend"])

    def test_each_submodule_runs_in_its_own_interpreter(self):
        r = self.scan()
        self.assertEqual(r[f"{PKG}.sets"]["state"], "ok")
        self.assertEqual(r[f"{PKG}.reads"]["state"], "ok")  # did not see the other's change

    def test_only_scans_the_named_submodules_and_is_deterministic(self):
        one = self.scan(only=[f"{PKG}.bad", f"{PKG}.good"])
        self.assertEqual(sorted(one), [f"{PKG}.bad", f"{PKG}.good"])
        strip = lambda rs: {k: {x: y for x, y in v.items() if x != "report"} for k, v in rs.items()}
        self.assertEqual(strip(self.scan()), strip(self.scan()))


def _r(state, failed=0):
    return {"state": state, "failed": failed, "attempted": max(failed, 1)}


class BaselineTests(unittest.TestCase):
    RESULTS = {
        "p.new_fail": _r("fail", 1),
        "p.grew": _r("fail", 3),
        "p.same": _r("fail", 2),
        "p.fixed": _r("ok"),
        "p.lower": _r("fail", 1),
        "p.null_fail": _r("fail", 4),
        "p.null_ok": _r("ok"),
        "p.missing_dep": {"state": "import-error", "error": "no foo"},
        "p.ok": _r("ok"),
    }
    BASE = {
        "schema": 1,
        "exclude": [],
        "pending": {"p.grew": 2, "p.same": 2, "p.fixed": 1, "p.lower": 3, "p.null_fail": None,
                    "p.null_ok": None, "p.missing_dep": 5, "p.removed": 1},
    }

    def test_compare_sorts_every_case(self):
        out = MODULE.compare(self.RESULTS, self.BASE)
        self.assertEqual(out["worse"], [("p.grew", 3, 2), ("p.new_fail", 1, 0)])
        self.assertEqual(out["better"], [("p.fixed", 0, 1), ("p.lower", 1, 3)])
        self.assertEqual(out["unmeasured"], [("p.null_fail", 4), ("p.null_ok", 0)])
        self.assertEqual(out["unknown"], [("p.missing_dep", "no foo")])
        self.assertEqual(out["gone"], ["p.removed"])

    def test_gone_is_judged_only_inside_the_scope(self):
        self.assertEqual(MODULE.compare(self.RESULTS, self.BASE, only=["p.grew"])["gone"], [])

    def test_lowered_never_raises_and_measures_nulls(self):
        new = MODULE.lowered(self.RESULTS, self.BASE)["pending"]
        self.assertEqual(new, {"p.grew": 2, "p.lower": 1, "p.missing_dep": 5, "p.null_fail": 4, "p.same": 2})

    def test_initial_lists_failures_and_unimportable_modules(self):
        new = MODULE.initial(self.RESULTS, ["z", "a"])
        self.assertEqual(new["exclude"], ["a", "z"])
        self.assertEqual(new["pending"]["p.missing_dep"], None)
        self.assertEqual(new["pending"]["p.grew"], 3)
        self.assertNotIn("p.ok", new["pending"])

    def test_load_refuses_a_bad_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "b.json"
            for bad in ({"schema": 2}, {"schema": 1, "pending": {"m": 0}}, {"schema": 1, "pending": {"m": True}},
                        {"schema": 1, "pending": {"m": "1"}}, {"schema": 1, "exclude": "x"}):
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError, msg=bad):
                    MODULE.load_baseline(path)
            path.write_text(json.dumps({"schema": 1, "pending": {"m": None, "n": 2}}), encoding="utf-8")
            self.assertEqual(MODULE.load_baseline(path)["pending"], {"m": None, "n": 2})


class CommandTests(_Tree):
    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        old = (MODULE.ROOT, MODULE.PACKAGE)
        MODULE.ROOT, MODULE.PACKAGE = self.root / "repo", PKG
        try:
            with redirect_stdout(out), redirect_stderr(err):
                rc = MODULE.main(list(argv))
        finally:
            MODULE.ROOT, MODULE.PACKAGE = old
        return rc, out.getvalue(), err.getvalue()

    def setUp(self):
        super().setUp()
        # main() scans ROOT / PACKAGE from ROOT.parent: put the package there.
        (self.root / "repo").mkdir()
        (self.root / PKG).rename(self.root / "repo" / PKG)
        self.baseline = self.root / "baseline.json"

    def test_init_then_check_then_write(self):
        orig = MODULE.run_submodule
        MODULE.run_submodule = lambda py, sub, skip, cwd=None, walk=True: orig(py, sub, skip, self.root / "repo", walk)
        try:
            rc, out, _ = self.run_main("init", "--python", sys.executable, "--baseline", str(self.baseline),
                                       "--exclude", f"{PKG}.upstream")
            self.assertEqual(rc, 0, out)
            pending = json.loads(self.baseline.read_text(encoding="utf-8"))["pending"]
            self.assertEqual(pending[f"{PKG}.bad"], 2)
            self.assertIsNone(pending[f"{PKG}.broken"])
            rc, _, err = self.run_main("init", "--python", sys.executable, "--baseline", str(self.baseline))
            self.assertEqual(rc, 2)
            self.assertIn("first baseline only", err)
            self.assertEqual(self.run_main("check", "--baseline", str(self.baseline), "--python", sys.executable)[0], 0)
            # A regression: one more failing example than allowed.
            data = json.loads(self.baseline.read_text(encoding="utf-8"))
            data["pending"][f"{PKG}.bad"] = 1
            self.baseline.write_text(json.dumps(data), encoding="utf-8")
            rc, out, _ = self.run_main("check", "--baseline", str(self.baseline), "--python", sys.executable)
            self.assertEqual(rc, 1)
            self.assertIn(f"WORSE   {PKG}.bad: 2 failing example(s), 1 allowed", out)
            # An improvement: reported, fatal only with --strict; write lowers it.
            data["pending"][f"{PKG}.bad"] = 5
            self.baseline.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(self.run_main("check", "--baseline", str(self.baseline), "--python", sys.executable)[0], 0)
            self.assertEqual(
                self.run_main("check", "--strict", "--baseline", str(self.baseline), "--python", sys.executable)[0], 1
            )
            self.assertEqual(self.run_main("write", "--baseline", str(self.baseline), "--python", sys.executable)[0], 0)
            self.assertEqual(json.loads(self.baseline.read_text(encoding="utf-8"))["pending"][f"{PKG}.bad"], 2)
        finally:
            MODULE.run_submodule = orig


class SavedResultsTests(CommandTests):
    """A scan saved by one run (CI's artifact) drives init and write elsewhere."""

    def test_check_saves_results_and_a_lowered_baseline_that_init_and_write_read(self):
        orig = MODULE.run_submodule
        MODULE.run_submodule = lambda py, sub, skip, cwd=None, walk=True: orig(py, sub, skip, self.root / "repo", walk)
        try:
            self.baseline.write_text(json.dumps({"schema": 1, "exclude": [f"{PKG}.upstream"],
                                                 "pending": {f"{PKG}.bad": 5, f"{PKG}.good": 1, f"{PKG}.net": 1}}),
                                     encoding="utf-8")
            saved, lowered_out = self.root / "ci.json", self.root / "lowered.json"
            rc, _, _ = self.run_main("check", "--baseline", str(self.baseline), "--python", sys.executable,
                                     "--json", str(saved), "--baseline-out", str(lowered_out))
            self.assertEqual(rc, 0)  # better only: reported, not fatal
            self.assertEqual(json.loads(lowered_out.read_text(encoding="utf-8"))["pending"], {f"{PKG}.bad": 2, f"{PKG}.net": 1})
        finally:
            MODULE.run_submodule = orig
        # Elsewhere, without scanning: a fresh baseline from the saved results...
        MODULE.run_submodule = lambda *a, **k: self.fail("scanned although --results was given")
        try:
            fresh = self.root / "fresh.json"
            rc, out, _ = self.run_main("init", "--baseline", str(fresh), "--results", str(saved),
                                       "--exclude", f"{PKG}.upstream")
            self.assertEqual(rc, 0, out)
            self.assertEqual(json.loads(fresh.read_text(encoding="utf-8"))["pending"][f"{PKG}.bad"], 2)
            # ...and write lowers an existing one from them.
            rc, _, _ = self.run_main("write", "--baseline", str(self.baseline), "--results", str(saved))
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(self.baseline.read_text(encoding="utf-8"))["pending"], {f"{PKG}.bad": 2, f"{PKG}.net": 1})
            bad = self.root / "bad.json"
            bad.write_text('{"results": {"m": {}}}', encoding="utf-8")
            for cmd in (["init", "--baseline", str(self.root / "x.json")], ["write", "--baseline", str(self.baseline)]):
                rc, _, err = self.run_main(*cmd, "--results", str(bad))
                self.assertEqual(rc, 2, cmd)
                self.assertIn("not a results file", err)
        finally:
            MODULE.run_submodule = orig


class ChangedTests(unittest.TestCase):
    def test_changed_submodules_maps_files_to_top_level_submodules(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=root,
                                            check=True, capture_output=True)
            git("init", "-q")
            for rel in ("p/__init__.py", "p/a/__init__.py", "p/a/x.py", "p/b.py", "p/c/__init__.py", "docs/x.rst"):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text("", encoding="utf-8")
            git("add", "-A")
            git("commit", "-q", "-m", "base")
            git("tag", "base")
            for rel in ("p/a/x.py", "p/b.py", "docs/x.rst"):
                (root / rel).write_text("# changed\n", encoding="utf-8")
            git("commit", "-q", "-am", "change")
            self.assertEqual(MODULE.changed_submodules("base", root, "p"), ["p.a", "p.b"])
            # A change to the ratchet itself checks everything.
            (root / MODULE.SELF[1]).parent.mkdir(parents=True, exist_ok=True)
            (root / MODULE.SELF[1]).write_text("{}", encoding="utf-8")
            git("add", "-A")
            git("commit", "-q", "-m", "baseline")
            self.assertIsNone(MODULE.changed_submodules("base", root, "p"))


class StoredBaselineTests(unittest.TestCase):
    def test_the_stored_baseline_loads_and_names_existing_modules(self):
        data = MODULE.load_baseline(MODULE.BASELINE)
        root = MODULE.ROOT
        self.assertEqual(list(data["pending"]), sorted(data["pending"]))
        for name in data["pending"]:
            here = root.joinpath(*name.split("."))
            # A package; a module, or a compiled module's source (``annoylib.pyx.in``);
            # or a compiled module built by its package's meson.build (sources in src/).
            parent = here.parent
            found = (here / "__init__.py").is_file() or (
                parent.is_dir()
                and (
                    any(f.name.startswith(here.name + ".") for f in parent.iterdir())
                    or ((parent / "__init__.py").is_file() and (parent / "meson.build").is_file())
                )
            )
            self.assertTrue(found, name)


if __name__ == "__main__":
    unittest.main()
