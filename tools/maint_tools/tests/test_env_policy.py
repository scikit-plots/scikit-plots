# SPDX-License-Identifier: BSD-3-Clause
"""
Tests for tools/maint_tools/env_policy.py.

The last class is the gate: the committed policy, both lock workflows and
the committed stores must agree, so a version added to one place only fails
on the pull request that adds it.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "env_policy.py"
SPEC = importlib.util.spec_from_file_location("env_policy", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

REPO = Path(__file__).resolve().parents[3]

POLICY = {
    "schema": 1,
    "default": "3.11",
    "all": ["3.9", "3.10", "3.11"],
    "main": ["3.10", "3.11"],
    "env_markers": {},
}
WORKFLOW = """on:
  workflow_dispatch:
    inputs:
      py_version:
        default: "all"
        type: choice
        options: {versions}
      root_py_version:
        default: "{default}"
        type: choice
        options: {roots}
jobs:
  setup:
    runs-on: ${{{{ matrix.runner }}}}
    steps:
      - run: python3 -B tools/maint_tools/env_policy.py matrix
      - run: flatten_reqs.py a b c d 3.11 --env-markers docker/environments.json
"""


def _tree(root: Path, policy: dict, versions=None, roots=None, default=None) -> None:
    (root / "docker").mkdir(parents=True)
    (root / "docker" / "environments.json").write_text(json.dumps(policy), encoding="utf-8")
    text = WORKFLOW.format(
        versions=json.dumps(versions or ["all", "full", *policy["all"]]),
        roots=json.dumps(roots or policy["main"]),
        default=default or policy["default"],
    )
    for workflow, (store, lock_files) in MODULE.WORKFLOWS.items():
        path = root / workflow
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        for version in policy["main"]:
            folder = root / store / MODULE.folder_name(version)
            folder.mkdir(parents=True, exist_ok=True)
            for name in lock_files:
                (folder / name).write_text("x", encoding="utf-8")


def _run(*argv: str):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = MODULE.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TestVersions(unittest.TestCase):
    def test_version_key_orders_numerically(self):
        self.assertLess(MODULE.version_key("3.9"), MODULE.version_key("3.10"))
        self.assertEqual(MODULE.folder_name("3.10"), "py310")

    def test_version_key_refuses_other_shapes(self):
        for bad in ("3", "3.x", "2.7", "3.10.1", 3.1, None):
            with self.subTest(bad=bad), self.assertRaises(MODULE.PolicyError):
                MODULE.version_key(bad)


class TestLoadPolicy(unittest.TestCase):
    def _load(self, **change):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docker").mkdir()
            (root / "docker" / "environments.json").write_text(
                json.dumps({**POLICY, **change}), encoding="utf-8"
            )
            return MODULE.load_policy(root)

    def test_valid(self):
        self.assertEqual(self._load()["main"], ["3.10", "3.11"])

    def test_refusals(self):
        cases = {
            "schema": {"schema": 2},
            "string order": {"all": ["3.10", "3.9", "3.11"]},
            "repeat": {"main": ["3.10", "3.10"]},
            "empty": {"main": []},
            "main not subset": {"main": ["3.10", "3.12"]},
            "default outside main": {"default": "3.9"},
            "markers not object": {"env_markers": []},
            "floors outside all": {"pipenv_uv_floors": {"versions": ["3.8"], "reason": "x"}},
            "floors without reason": {"pipenv_uv_floors": {"versions": ["3.9"]}},
            "runner override outside all": {
                "runners": {"default": "u", "overrides": {"3.8": "u"}, "reason": "x"}
            },
            "runner label with expression": {
                "runners": {"default": "${{ x }}", "overrides": {}, "reason": "x"}
            },
            "runners without reason": {"runners": {"default": "u", "overrides": {}}},
        }
        for label, change in cases.items():
            with self.subTest(label), self.assertRaises(MODULE.PolicyError):
                self._load(**change)

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(MODULE.PolicyError):
            MODULE.load_policy(Path(tmp))


class TestResolveMatrix(unittest.TestCase):
    def _versions(self, result):
        return [(e["py_version"], e["in_main"]) for e in result["include"]]

    def test_scopes(self):
        main = [("3.10", True), ("3.11", True)]
        for value in ("", None, "all"):
            with self.subTest(value=value):
                self.assertEqual(self._versions(MODULE.resolve_matrix(POLICY, value)), main)
        self.assertEqual(
            self._versions(MODULE.resolve_matrix(POLICY, "full")), [("3.9", False), *main]
        )
        self.assertEqual(self._versions(MODULE.resolve_matrix(POLICY, "3.9")), [("3.9", False)])

    def test_uv_floors_flag(self):
        policy = {**POLICY, "pipenv_uv_floors": {"versions": ["3.9"], "reason": "x"}}
        flags = {e["py_version"]: e["uv_floors"] for e in MODULE.resolve_matrix(policy, "full")["include"]}
        self.assertEqual(flags, {"3.9": True, "3.10": False, "3.11": False})
        self.assertFalse(MODULE.resolve_matrix(POLICY, "3.9")["include"][0]["uv_floors"])

    def test_runner_per_version(self):
        policy = {
            **POLICY,
            "runners": {"default": "ubuntu-latest", "overrides": {"3.9": "ubuntu-24.04"}, "reason": "x"},
        }
        runners = {e["py_version"]: e["runner"] for e in MODULE.resolve_matrix(policy, "full")["include"]}
        self.assertEqual(runners, {"3.9": "ubuntu-24.04", "3.10": "ubuntu-latest", "3.11": "ubuntu-latest"})
        self.assertEqual(MODULE.resolve_matrix(POLICY, "3.9")["include"][0]["runner"], "ubuntu-latest")

    def test_schedule_ignores_input(self):
        result = MODULE.resolve_matrix(POLICY, "3.9", event="schedule")
        self.assertEqual(self._versions(result), [("3.10", True), ("3.11", True)])

    def test_root_defaults_and_is_checked(self):
        self.assertEqual(MODULE.resolve_matrix(POLICY, "all")["root_py_version"], "3.11")
        self.assertEqual(MODULE.resolve_matrix(POLICY, "all", root="3.10")["root_py_version"], "3.10")
        with self.assertRaises(MODULE.PolicyError):
            MODULE.resolve_matrix(POLICY, "all", root="3.9")

    def test_unknown_input(self):
        for value in ("3.8", "every", "3.10; rm -rf /"):
            with self.subTest(value=value), self.assertRaises(MODULE.PolicyError):
                MODULE.resolve_matrix(POLICY, value)


class TestCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_consistent_tree_passes(self):
        _tree(self.tmp, POLICY)
        report = MODULE.check(self.tmp)
        self.assertEqual(report["errors"], [])
        self.assertTrue(report["ok"])

    def test_dropdown_and_default_drift(self):
        _tree(self.tmp, POLICY, versions=["all", "3.10", "3.11"], default="3.10")
        errors = MODULE.check(self.tmp)["errors"]
        self.assertEqual(sum("'py_version' options" in e for e in errors), 2)
        self.assertEqual(sum("default '3.10'" in e for e in errors), 2)

    def test_lock_committed_outside_main_fails_template_does_not(self):
        _tree(self.tmp, POLICY)
        folder = self.tmp / "docker" / "env_pipenv" / "py39"
        folder.mkdir()
        (folder / "Pipfile.template").write_text("x", encoding="utf-8")
        self.assertTrue(MODULE.check(self.tmp)["ok"])
        (folder / "Pipfile.lock").write_text("x", encoding="utf-8")
        errors = MODULE.check(self.tmp)["errors"]
        self.assertTrue(any("py39: Pipfile.lock committed" in e for e in errors), errors)

    def test_unknown_folder_fails_missing_main_folder_is_pending(self):
        _tree(self.tmp, POLICY)
        (self.tmp / "docker" / "env_uv" / "py37").mkdir()
        shutil.rmtree(self.tmp / "docker" / "env_uv" / "py310")
        report = MODULE.check(self.tmp)
        self.assertTrue(any("py37: not a version" in e for e in report["errors"]))
        self.assertTrue(any("env_uv/py310" in p for p in report["pending"]))

    def test_workflow_not_reading_policy(self):
        _tree(self.tmp, POLICY)
        path = self.tmp / ".github" / "workflows" / "ci_uv_artifact.yml"
        original = path.read_text(encoding="utf-8")
        for token in ("--env-markers", "matrix.runner"):
            with self.subTest(token=token):
                path.write_text(original.replace(token, ""), encoding="utf-8")
                errors = MODULE.check(self.tmp)["errors"]
                self.assertTrue(any("does not read the policy" in e for e in errors), errors)

    def test_cli(self):
        _tree(self.tmp, POLICY)
        code, out, _ = _run("--repo", str(self.tmp), "check", "--json")
        self.assertEqual((code, json.loads(out)["ok"]), (0, True))
        code, out, _ = _run("--repo", str(self.tmp), "versions", "--scope", "all", "--json")
        self.assertEqual((code, json.loads(out)), (0, ["3.9", "3.10", "3.11"]))
        code, out, _ = _run("--repo", str(self.tmp), "matrix", "--input", "full")
        lines = dict(line.split("=", 1) for line in out.splitlines())
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(lines["matrix"])["include"]), 3)
        self.assertEqual(lines["root_py_version"], "3.11")
        code, _, err = _run("--repo", str(self.tmp), "matrix", "--input", "3.7")
        self.assertEqual(code, 2)
        self.assertIn("unsupported py_version", err)


class TestRepository(unittest.TestCase):
    def test_committed_policy_workflows_and_stores_agree(self):
        report = MODULE.check(REPO)
        self.assertEqual(report["errors"], [])

    def test_every_policy_version_can_be_requested(self):
        policy = MODULE.load_policy(REPO)
        for version in policy["all"]:
            with self.subTest(version=version):
                result = MODULE.resolve_matrix(policy, version)
                self.assertEqual(result["include"][0]["in_main"], version in policy["main"])


if __name__ == "__main__":
    unittest.main()
