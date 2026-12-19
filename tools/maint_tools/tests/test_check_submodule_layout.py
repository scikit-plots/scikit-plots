# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tools/maint_tools/check_submodule_layout.py (Rule 178's ratchet)."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_submodule_layout.py"
SPEC = importlib.util.spec_from_file_location("check_submodule_layout", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

POLICY = {
    "format": 1,
    "about": "test",
    "containers": ["_externals"],
    "readme_names": ["README.md", "README.rst"],
    "file_exempt": ["conftest.py"],
    "breaks": {},
}


def _touch(root: Path, *paths: str) -> None:
    for rel in paths:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")


class Tree(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "tools").mkdir()
        _touch(
            self.root,
            "scikitplot/__init__.py",
            "scikitplot/_globals.py",
            "scikitplot/tests/__init__.py",
            "scikitplot/tests/test___init__.py",
            "scikitplot/tests/test__globals.py",
            # A submodule that follows the rule.
            "scikitplot/good/__init__.py",
            "scikitplot/good/README.md",
            "scikitplot/good/_core.py",
            "scikitplot/good/conftest.py",
            "scikitplot/good/tests/__init__.py",
            "scikitplot/good/tests/test___init__.py",
            "scikitplot/good/tests/test__core.py",
            # A container, its own child, and a vendored child.
            "scikitplot/_externals/__init__.py",
            "scikitplot/_externals/_lib/__init__.py",
            "scikitplot/_externals/_lib/README.rst",
            "scikitplot/_externals/_lib/tests/__init__.py",
            "scikitplot/_externals/_lib/tests/test___init__.py",
            "scikitplot/_externals/_vend/__init__.py",
            "scikitplot/_externals/_vend/vendor.lock.json",
            "scikitplot/_externals/_vend/loose.py",
            # Not submodules: no __init__.py, or a tests/ or __pycache__ folder.
            "scikitplot/data/file.csv",
            "scikitplot/__pycache__/x.pyc",
        )
        self.policy = copy.deepcopy(POLICY)

    def found(self):
        return MODULE.current(self.root, self.policy)


class DiscoveryTests(Tree):
    def test_kinds(self):
        self.assertEqual(
            MODULE.submodules(self.root, self.policy["containers"]),
            [("", "own"), ("_externals", "container"), ("_externals/_lib", "own"),
             ("_externals/_vend", "vendored"), ("good", "own")],
        )  # fmt: skip

    def test_a_tree_that_follows_the_rule_has_no_breaks(self):
        self.assertEqual(self.found(), {})


class BreakTests(Tree):
    def test_each_break_is_named(self):
        _touch(self.root, "scikitplot/bad/__init__.py", "scikitplot/bad/a.py",
               "scikitplot/bad/tests/__init__.py")  # fmt: skip
        self.assertEqual(
            self.found(), {"scikitplot/bad": ["readme", "tests-file:a.py", "tests-init"]}
        )

    def test_without_tests_only_that_is_reported(self):
        _touch(self.root, "scikitplot/bare/__init__.py", "scikitplot/bare/README.md",
               "scikitplot/bare/a.py")  # fmt: skip
        self.assertEqual(self.found(), {"scikitplot/bare": ["tests"]})

    def test_root_package_needs_tests_for_its_modules_but_no_readme(self):
        _touch(self.root, "scikitplot/_new.py")
        self.assertEqual(self.found(), {"scikitplot": ["tests-file:_new.py"]})

    def test_readme_names_and_exemptions_come_from_the_policy(self):
        (self.root / "scikitplot/good/README.md").rename(self.root / "scikitplot/good/README.txt")
        self.assertEqual(self.found(), {"scikitplot/good": ["readme"]})
        self.policy["readme_names"].append("README.txt")
        self.assertEqual(self.found(), {})
        self.policy["file_exempt"] = []
        self.assertEqual(self.found(), {"scikitplot/good": ["tests-file:conftest.py"]})

    def test_a_vendored_tree_and_a_container_are_not_checked(self):
        self.assertNotIn("scikitplot/_externals/_vend", self.found())
        self.assertNotIn("scikitplot/_externals", self.found())
        self.policy["containers"] = []
        # Without the container entry, _externals is a submodule of its own.
        self.assertEqual(self.found(), {"scikitplot/_externals": ["readme", "tests"]})


class RatchetTests(Tree):
    def test_compare_names_new_and_stale(self):
        listed = {"scikitplot/x": ["readme"]}
        found = {"scikitplot/y": ["tests"]}
        self.assertEqual(
            MODULE.compare(listed, found),
            {"new": ["scikitplot/y: tests"], "stale": ["scikitplot/x: readme"]},
        )

    def test_write_only_shrinks_unless_allowed(self):
        path = self.root / "policy.json"
        self.policy["breaks"] = {"scikitplot/good": ["readme"]}
        _touch(self.root, "scikitplot/bad/__init__.py")
        found = self.found()
        self.assertEqual(MODULE.write(path, self.policy, found, allow_new=False),
                         ["scikitplot/bad: readme", "scikitplot/bad: tests"])  # fmt: skip
        self.assertFalse(path.exists())
        MODULE.write(path, self.policy, found, allow_new=True)
        written = MODULE.load_policy(path)
        self.assertEqual(written["breaks"], found)
        self.assertEqual(written["containers"], self.policy["containers"])
        # A fixed break goes without --allow-new.
        _touch(self.root, "scikitplot/bad/README.md")
        self.assertEqual(MODULE.write(path, written, self.found(), allow_new=False), [])
        self.assertEqual(MODULE.load_policy(path)["breaks"], {"scikitplot/bad": ["tests"]})


class PolicyTests(unittest.TestCase):
    def test_bad_policies_are_refused(self):
        bad = [
            {**POLICY, "extra": 1},
            {k: v for k, v in POLICY.items() if k != "breaks"},
            {**POLICY, "format": 2},
            {**POLICY, "containers": "x"},
            {**POLICY, "readme_names": []},
            {**POLICY, "file_exempt": ["a", "a"]},
            {**POLICY, "breaks": {"scikitplot/x": []}},
            {**POLICY, "breaks": {"scikitplot/x": "readme"}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.json"
            for value in bad:
                path.write_text(json.dumps(value), encoding="utf-8")
                with self.subTest(value=value), self.assertRaises(MODULE.LayoutError):
                    MODULE.load_policy(path)
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(MODULE.LayoutError):
                MODULE.load_policy(path)
            with self.assertRaises(MODULE.LayoutError):
                MODULE.load_policy(Path(tmp) / "missing.json")


class CliTests(Tree):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = MODULE.main(["--root", str(self.root), "--policy", str(self.path), *args])
        return code, out.getvalue(), err.getvalue()

    def setUp(self) -> None:
        super().setUp()
        self.path = self.root / "policy.json"
        self.path.write_text(json.dumps(self.policy), encoding="utf-8")

    def test_check_passes_fails_and_reports_json(self):
        self.assertEqual(self.run_cli("check")[0], 0)
        _touch(self.root, "scikitplot/good/_more.py")
        code, out, _ = self.run_cli("check")
        self.assertEqual(code, 1)
        self.assertIn("new    scikitplot/good: tests-file:_more.py", out)
        code, out, _ = self.run_cli("check", "--json")
        self.assertEqual(json.loads(out)["new"], ["scikitplot/good: tests-file:_more.py"])
        # write refuses to list it; with --allow-new it is listed and check passes.
        self.assertEqual(self.run_cli("write")[0], 1)
        self.assertEqual(self.run_cli("write", "--allow-new")[0], 0)
        self.assertEqual(self.run_cli("check")[0], 0)
        # Fixing it makes the entry stale until write.
        _touch(self.root, "scikitplot/good/tests/test__more.py")
        code, out, _ = self.run_cli("check")
        self.assertEqual(code, 1)
        self.assertIn("stale", out)
        self.assertEqual(self.run_cli("write")[0], 0)
        self.assertEqual(self.run_cli("check")[0], 0)

    def test_list_and_unusable_policy(self):
        _touch(self.root, "scikitplot/bad/__init__.py")
        code, out, _ = self.run_cli("list", "scikitplot/bad", "--json")
        self.assertEqual((code, json.loads(out)), (0, {"scikitplot/bad": ["readme", "tests"]}))
        self.path.write_text("{}", encoding="utf-8")
        self.assertEqual(self.run_cli("check")[0], 2)


class LiveTests(unittest.TestCase):
    def test_the_committed_policy_matches_this_checkout(self):
        root = MODULE.repo_root(SCRIPT.parent)
        policy = MODULE.load_policy(MODULE.POLICY)
        diff = MODULE.compare(policy["breaks"], MODULE.current(root, policy))
        self.assertEqual(diff, {"new": [], "stale": []})

    def test_every_pull_request_runs_the_check_and_these_tests(self):
        """A ratchet nobody runs does not hold: the PR workflow runs both."""
        root = MODULE.repo_root(SCRIPT.parent)
        workflow = root / ".github" / "workflows" / "pr_check_sweep_static.yml"
        text = workflow.read_text(encoding="utf-8")
        self.assertIn("\n  pull_request:\n", text)
        steps = [line.strip() for line in text.splitlines()]
        self.assertIn("run: python -B tools/maint_tools/check_submodule_layout.py check", steps)
        self.assertIn(
            "python -m unittest tools/maint_tools/tests/test_check_submodule_layout.py -v", steps
        )


if __name__ == "__main__":
    unittest.main()
