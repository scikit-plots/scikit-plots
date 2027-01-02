# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tools/maint_tools/area_evidence.py (refresh a maintenance area's records).

Each test builds a small checkout in a temporary folder: one runtime file and
an area whose ``check_trackers.py`` does what the real ones do (fingerprint
the runtime, compare TRACKER.json and EVIDENCE.json, check each gate's log
hash). No build and no ``scikitplot`` import is needed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "area_evidence.py"
SPEC = importlib.util.spec_from_file_location("area_evidence", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

AREA = "demo"
MAINT = f"maintenances/{AREA}/_maintenance"

#: A minimal checker with the real ones' contract: --update, --json, errors.
CHECKER = '''\
import argparse, hashlib, json, sys
from pathlib import Path
here = Path(__file__).resolve().parent
root = next(p for p in here.parents if (p / "tools").is_dir())  # nested areas too
ap = argparse.ArgumentParser(); ap.add_argument("--json", action="store_true")
ap.add_argument("--update", action="store_true"); a = ap.parse_args()
fp = hashlib.sha256((root / "runtime.txt").read_bytes()).hexdigest()
tracker_path = here / "TRACKER.json"
ev = json.loads((here / "EVIDENCE.json").read_text())
def hash_errors():
    return [n for n, g in ev["gates"].items() if g.get("log")
            and hashlib.sha256((root / g["log"]).read_bytes()).hexdigest() != g["sha256"]]
if a.update:
    # "refuse": like a checker that never blesses; "strict": like cython's,
    # which refuses while any log hash is stale.
    if (here / "refuse").exists() or ((here / "strict").exists() and hash_errors()):
        sys.stderr.write("refusing --update\\n")
        sys.exit(1)
    tracker_path.write_text(json.dumps({"runtime_fingerprint": fp}) + "\\n")
errors = []
if json.loads(tracker_path.read_text())["runtime_fingerprint"] != fp:
    errors.append("TRACKER.json runtime_fingerprint is stale")
if ev["runtime_fingerprint"] != fp:
    errors.append("EVIDENCE.json runtime_fingerprint is stale")
for name, gate in ev["gates"].items():
    if gate.get("log"):
        if hashlib.sha256((root / gate["log"]).read_bytes()).hexdigest() != gate["sha256"]:
            errors.append(f"evidence gate {name}: log hash mismatch")
status = "FAIL" if errors else "PASS"
report = {"runtime_fingerprint": fp, "maintenance_status": status,
          "release_status": "BLOCKED", "errors": {"evidence": errors, "other": []}}
print(json.dumps(report) if a.json else f"demo: maintenance={status}")
sys.exit(0 if status == "PASS" else 1)
'''

#: A maintenance test the log records; prints a fixed line.
CONTRACT = 'print("contract OK")\n'


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Checkout:
    """A temporary checkout holding one area with a stale record set."""

    def __init__(
        self,
        log_header: bool = True,
        key: str = "runtime_fingerprint",
        area: str = AREA,
        passing: str = "GREEN",
        indent: int = 2,
    ) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.name, self.indent = area, indent
        maint = f"maintenances/{area}/_maintenance"
        (self.root / "tools").mkdir()
        self.area = self.root / maint
        (self.area / "evidence").mkdir(parents=True)
        (self.area / "tests").mkdir()
        # The fake checker fingerprints under the layout's key, as the real
        # ones do (cexternals/_annoy reports input_digest).
        (self.area / "check_trackers.py").write_text(CHECKER.replace("runtime_fingerprint", key))
        (self.area / "tests" / "test_contract.py").write_text(CONTRACT)
        (self.root / "runtime.txt").write_text("version 1\n")
        log = self.area / "evidence" / "maintenance-tests.log"
        header = f"$ python -B {maint}/tests/test_contract.py\n" if log_header else ""
        log.write_text(header + "contract OK\n")
        (self.area / "evidence" / "other.log").write_text("old other\n")
        (self.area / "TRACKER.json").write_text(json.dumps({key: "old"}))
        self.evidence = {
            "schema_version": 2,
            key: "old",
            "recorded_on": "2026-01-01",
            "gates": {
                "maintenance_tests": {
                    "status": passing,
                    "log": f"{maint}/evidence/maintenance-tests.log",
                    "sha256": _sha(log),
                    "note": "contract tests pass",
                },
                "other": {
                    "status": passing,
                    "log": f"{maint}/evidence/other.log",
                    "sha256": _sha(self.area / "evidence" / "other.log"),
                },
                "module_tests": {"status": "UNAVAILABLE", "log": None, "sha256": None},
            },
        }
        self.write_evidence()

    def write_evidence(self) -> None:
        (self.area / "EVIDENCE.json").write_text(json.dumps(self.evidence, indent=self.indent) + "\n")

    def read_evidence(self) -> dict:
        return json.loads((self.area / "EVIDENCE.json").read_text())

    def close(self) -> None:
        self._tmp.cleanup()


class NormalizeLogTests(unittest.TestCase):
    """normalize_log leaves a log as the trailing-whitespace and end-of-file-fixer hooks would."""

    def check(self, before: bytes, after: bytes) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.log"
            path.write_bytes(before)
            self.assertEqual(MODULE.normalize_log(path), before != after)
            self.assertEqual(path.read_bytes(), after)
            self.assertFalse(MODULE.normalize_log(path))  # idempotent

    def test_each_hook_edit(self) -> None:
        cases = [
            (b"a  \nb\t\n", b"a\nb\n"),  # trailing-whitespace
            (b"a\nEXIT=0\n\n", b"a\nEXIT=0\n"),  # end-of-file-fixer: one final newline
            (b"a\n\n\n\n", b"a\n"),
            (b"a", b"a\n"),  # a missing final newline is added
            (b"a\n  \n\t\n", b"a\n"),  # blank-looking lines at the end go too
            (b"\n\n", b""),  # only blank lines: left empty
            (b"", b""),
            (b"a\n\nb\n", b"a\n\nb\n"),  # blank lines inside are kept
        ]
        for before, after in cases:
            with self.subTest(before=before):
                self.check(before, after)


class RefreshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.co = Checkout()
        self.addCleanup(self.co.close)
        (self.co.root / "runtime.txt").write_text("version 2\n")
        self.module_log = self.co.area / "evidence" / "module-tests.log"
        self.module_log.write_text("170 passed\n")

    def _refresh(self, **kwargs):
        return MODULE.refresh(AREA, self.co.root, date="2026-11-29", **kwargs)

    def test_stale_area_passes_after_refresh(self) -> None:
        gate = ("module_tests", "GREEN", f"{MAINT}/evidence/module-tests.log", "170 passed")
        report = self._refresh(gates=[gate])
        self.assertEqual(report["maintenance_status"], "PASS", report)
        ev = self.co.read_evidence()
        fp = hashlib.sha256(b"version 2\n").hexdigest()
        self.assertEqual(ev["runtime_fingerprint"], fp)
        self.assertEqual(ev["recorded_on"], "2026-11-29")
        self.assertEqual(ev["gates"]["module_tests"]["sha256"], _sha(self.module_log))
        self.assertEqual(ev["gates"]["module_tests"]["detail"], "170 passed")
        self.assertEqual(sorted(report["gates"]), ["maintenance_tests", "module_tests"])

    def test_named_log_is_hashed_after_trailing_space_is_stripped(self) -> None:
        self.module_log.write_text("170 passed   \nnext\t\n")
        gate = ("module_tests", "GREEN", f"{MAINT}/evidence/module-tests.log", "170 passed")
        self._refresh(gates=[gate])
        self.assertEqual(self.module_log.read_text(), "170 passed\nnext\n")
        ev = self.co.read_evidence()
        self.assertEqual(ev["gates"]["module_tests"]["sha256"], _sha(self.module_log))

    def test_logs_end_as_the_end_of_file_hook_leaves_them(self) -> None:
        # A log that ends in a blank line, hashed as written, no longer
        # matched once pre-commit's end-of-file-fixer trimmed it.
        self.module_log.write_text("170 passed\nEXIT=0\n\n")
        (self.co.area / "tests" / "test_contract.py").write_text('print("contract OK")\nprint()\nprint()\n')
        gate = ("module_tests", "GREEN", f"{MAINT}/evidence/module-tests.log", "170 passed")
        self._refresh(gates=[gate])
        self.assertEqual(self.module_log.read_text(), "170 passed\nEXIT=0\n")
        captured = self.co.area / "evidence" / "maintenance-tests.log"
        self.assertEqual(captured.read_text(), f"$ python -B {MAINT}/tests/test_contract.py\ncontract OK\n")
        ev = self.co.read_evidence()
        self.assertEqual(ev["gates"]["module_tests"]["sha256"], _sha(self.module_log))
        self.assertEqual(ev["gates"]["maintenance_tests"]["sha256"], _sha(captured))

    def test_maintenance_log_is_captured_from_a_consistent_state(self) -> None:
        self._refresh()
        log = (self.co.area / "evidence" / "maintenance-tests.log").read_text()
        self.assertEqual(log, f"$ python -B {MAINT}/tests/test_contract.py\ncontract OK\n")
        ev = self.co.read_evidence()
        self.assertEqual(ev["gates"]["maintenance_tests"]["note"], "contract tests pass")
        self.assertNotIn("detail", ev["gates"]["maintenance_tests"])
        self.assertEqual([], list(self.co.area.joinpath("evidence").glob(".capture-*")))

    def test_drifted_log_is_not_blessed(self) -> None:
        (self.co.area / "evidence" / "other.log").write_text("changed\n")
        report = self._refresh()
        self.assertEqual(report["maintenance_status"], "FAIL")
        self.assertEqual(report["errors"], {"evidence": ["evidence gate other: log hash mismatch"]})
        with redirect_stdout(StringIO()) as out:
            status = MODULE.main(["refresh", AREA, "--repo", str(self.co.root), "--date", "2026-11-29"])
        self.assertEqual(status, 1)
        self.assertIn("log hash mismatch", out.getvalue())

    def test_failing_maintenance_log_is_red(self) -> None:
        # The demo checker does not run the contract tests, as some real
        # checkers do not: only the tool can see that the log failed.
        contract = self.co.area / "tests" / "test_contract.py"
        contract.write_text('import sys\nprint("FAILED (failures=1)")\nsys.exit(1)\n')
        gate = ("maintenance_tests", "GREEN", f"{MAINT}/evidence/maintenance-tests.log", "claimed")
        report = self._refresh(gates=[gate])
        self.assertEqual(report["maintenance_status"], "FAIL")
        self.assertEqual(
            report["errors"]["maintenance-tests.log"],
            [f"exit 1: python -B {MAINT}/tests/test_contract.py"],
        )
        ev = self.co.read_evidence()
        self.assertEqual(ev["gates"]["maintenance_tests"]["status"], "RED")
        self.assertEqual(MODULE.check(self.co.area, self.co.root)["maintenance_status"], "PASS")
        with redirect_stdout(StringIO()):
            status = MODULE.main(["refresh", AREA, "--repo", str(self.co.root), "--date", "2026-11-29",
                                  "--gate", *gate])
        self.assertEqual(status, 1)

    def test_idempotent(self) -> None:
        self.assertTrue(self._refresh()["changed"])
        first = {p.name: p.read_bytes() for p in self.co.area.rglob("*") if p.is_file()}
        self.assertFalse(self._refresh()["changed"])
        second = {p.name: p.read_bytes() for p in self.co.area.rglob("*") if p.is_file()}
        self.assertEqual(first, second)

    def test_pytest_command_is_run(self) -> None:
        (self.co.area / "tests" / "test_demo.py").write_text("def test_ok():\n    assert True\n")
        cmd = f"python -B -m pytest -q -pno:cacheprovider -o=addopts= {MAINT}/tests/test_demo.py"
        report = self._refresh(commands=[cmd])
        self.assertEqual(report["maintenance_status"], "PASS", report)
        log = (self.co.area / "evidence" / "maintenance-tests.log").read_text()
        self.assertIn("1 passed", log)

    def test_command_option_when_log_records_none(self) -> None:
        co = Checkout(log_header=False)
        self.addCleanup(co.close)
        with self.assertRaisesRegex(MODULE.UsageError, "pass --command"):
            MODULE.refresh(AREA, co.root, date="2026-11-29")
        cmd = f"python -B {MAINT}/tests/test_contract.py"
        report = MODULE.refresh(AREA, co.root, commands=[cmd], date="2026-11-29")
        self.assertEqual(report["maintenance_status"], "PASS")
        self.assertEqual(MODULE.recorded_commands(co.area / "evidence" / "maintenance-tests.log"), [cmd])


class CheckerRefusalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.co = Checkout()
        self.addCleanup(self.co.close)
        (self.co.root / "runtime.txt").write_text("version 2\n")

    def test_strict_checker_sees_named_gates_first(self) -> None:
        # The stale log is named as a gate, so it is current before --update.
        (self.co.area / "evidence" / "other.log").write_text("rerun\n")
        (self.co.area / "strict").write_text("")
        gate = ("other", "GREEN", f"{MAINT}/evidence/other.log", "rerun")
        report = MODULE.refresh(AREA, self.co.root, gates=[gate], date="2026-11-29")
        self.assertEqual(report["maintenance_status"], "PASS", report)

    def test_refused_update_writes_nothing_and_exits_2(self) -> None:
        (self.co.area / "refuse").write_text("")
        before = (self.co.area / "EVIDENCE.json").read_bytes()
        gate = ("other", "GREEN", f"{MAINT}/evidence/other.log", "x")
        with redirect_stderr(StringIO()) as err:
            status = MODULE.main(["refresh", AREA, "--repo", str(self.co.root), "--gate", *gate])
        self.assertEqual(status, 2)
        self.assertIn("refused or failed", err.getvalue())
        self.assertEqual((self.co.area / "EVIDENCE.json").read_bytes(), before)


class InputDigestLayoutTests(unittest.TestCase):
    """The ``input_digest`` layout (cexternals/_annoy): PASS/FAIL, nested area, its indent."""

    def setUp(self) -> None:
        self.co = Checkout(key="input_digest", area="cexternals/_demo", passing="PASS", indent=1)
        self.addCleanup(self.co.close)
        self.maint = "maintenances/cexternals/_demo/_maintenance"

    def test_stale_area_passes_after_refresh(self) -> None:
        (self.co.area / "evidence" / "build.log").write_text("built\n")
        report = MODULE.refresh(
            "cexternals/_demo",
            self.co.root,
            gates=[("other", "PASS", f"{self.maint}/evidence/build.log", "built here")],
            date="2026-12-12",
        )
        self.assertEqual(report["maintenance_status"], "PASS", report)
        ev = self.co.read_evidence()
        fp = _sha(self.co.root / "runtime.txt")
        self.assertEqual(ev["input_digest"], fp)
        self.assertNotIn("runtime_fingerprint", ev)
        self.assertEqual(report["runtime_fingerprint"], fp)
        self.assertEqual(ev["gates"]["other"]["status"], "PASS")
        self.assertEqual(ev["gates"]["maintenance_tests"]["status"], "PASS")
        # Written with the indentation the area uses.
        text = (self.co.area / "EVIDENCE.json").read_text()
        self.assertTrue(text.startswith('{\n "schema_version"'), text[:40])
        # Idempotent: a second refresh with nothing named writes nothing.
        before = (self.co.area / "EVIDENCE.json").read_bytes()
        self.assertFalse(MODULE.refresh("cexternals/_demo", self.co.root)["changed"])
        self.assertEqual((self.co.area / "EVIDENCE.json").read_bytes(), before)

    def test_green_is_not_a_status_of_this_layout(self) -> None:
        with self.assertRaisesRegex(MODULE.UsageError, "PASS"):
            MODULE.refresh(
                "cexternals/_demo",
                self.co.root,
                gates=[("other", "GREEN", f"{self.maint}/evidence/other.log", "d")],
            )

    def test_failing_maintenance_log_is_fail(self) -> None:
        (self.co.area / "tests" / "test_contract.py").write_text("raise SystemExit(3)\n")
        report = MODULE.refresh("cexternals/_demo", self.co.root, date="2026-12-12", commands=[
            f"python -B {self.maint}/tests/test_contract.py"])
        self.assertEqual(report["maintenance_status"], "FAIL")
        self.assertEqual(self.co.read_evidence()["gates"]["maintenance_tests"]["status"], "FAIL")

    def test_unittest_discover_log_is_captured(self) -> None:
        (self.co.area / "tests" / "test_ok.py").write_text(
            "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self):\n        pass\n"
        )
        command = f"python -B -m unittest discover -s {self.maint}/tests -p test_ok.py -v"
        report = MODULE.refresh("cexternals/_demo", self.co.root, date="2026-12-12", commands=[command])
        self.assertEqual(report["maintenance_status"], "PASS", report)
        log = (self.co.area / "evidence" / "maintenance-tests.log").read_text()
        self.assertTrue(log.startswith(f"$ {command}\n"), log[:120])
        self.assertIn("OK", log)
        self.assertEqual(MODULE.recorded_commands(self.co.area / "evidence" / "maintenance-tests.log"), [command])

    def test_a_checker_reporting_the_other_key_is_refused(self) -> None:
        (self.co.area / "check_trackers.py").write_text(
            "import json\nprint(json.dumps({'runtime_fingerprint': 'x', 'maintenance_status': 'FAIL'}))\n"
        )
        before = (self.co.area / "EVIDENCE.json").read_bytes()
        with self.assertRaisesRegex(MODULE.CheckerError, "reports no input_digest"):
            MODULE.refresh("cexternals/_demo", self.co.root, commands=[
                f"python -B {self.maint}/tests/test_contract.py"])
        self.assertEqual((self.co.area / "EVIDENCE.json").read_bytes(), before)


#: A checker of an area with ``lanes``: its ``--update`` writes the fingerprint
#: itself, and refuses while anything else is wrong (``broken``, ``half``).
LANES_CHECKER = '''\
import hashlib, json, sys
from pathlib import Path
here = Path(__file__).resolve().parent
root = here.parents[2]
fp = hashlib.sha256((root / "runtime.txt").read_bytes()).hexdigest()
path = here / "EVIDENCE.json"
def errors():
    found = [] if json.loads(path.read_text())["runtime_tree_fingerprint"] == fp else ["fingerprint is stale"]
    return found + (["a guide is missing"] if (here / "broken").exists() or (here / "half").exists() else [])
if "--update" in sys.argv:
    if (here / "broken").exists():
        raise SystemExit("refusing --update: a guide is missing")
    record = json.loads(path.read_text()); record["runtime_tree_fingerprint"] = fp
    path.write_text(json.dumps(record, indent=2) + "\\n")
found = errors()
print(json.dumps({"runtime_tree_fingerprint": fp, "maintenance_status": "FAIL" if found else "PASS",
                  "release_status": "BLOCKED", "maintenance_errors": found, "runtime_findings": []}))
'''


class LanesTests(unittest.TestCase):
    """An area that keeps ``lanes`` records its fingerprint itself."""

    def setUp(self) -> None:
        self.co = Checkout()
        self.addCleanup(self.co.close)
        self.lanes = [{"id": "runtime", "status": "PASS", "result": "27 passed"}]
        self.co.evidence = {"updated_at": "2026-01-01", "lanes": self.lanes, "runtime_tree_fingerprint": "old"}
        self.co.write_evidence()
        (self.co.area / "check_trackers.py").write_text(LANES_CHECKER)

    def _files(self) -> dict:
        return {p: p.read_bytes() for p in self.co.root.rglob("*") if p.is_file()}

    def test_stale_area_passes_and_keeps_its_lanes(self) -> None:
        got = MODULE.refresh(AREA, self.co.root, date="2026-11-29")
        self.assertEqual((got["maintenance_status"], got["changed"], got["errors"]), ("PASS", True, {}))
        record = self.co.read_evidence()
        self.assertEqual(record["lanes"], self.lanes)
        self.assertEqual(record["updated_at"], "2026-11-29")
        self.assertEqual(record["runtime_tree_fingerprint"], _sha(self.co.root / "runtime.txt"))
        before = self._files()
        self.assertFalse(MODULE.refresh(AREA, self.co.root, date="2026-12-01")["changed"])
        self.assertEqual(self._files(), before)  # a second refresh writes nothing

    def test_refused_update_writes_nothing_and_says_why(self) -> None:
        (self.co.area / "broken").touch()
        before = self._files()
        with self.assertRaisesRegex(MODULE.CheckerError, "a guide is missing"):
            MODULE.refresh(AREA, self.co.root)
        self.assertEqual(self._files(), before)

    def test_update_that_is_not_enough_is_taken_back(self) -> None:
        (self.co.area / "half").touch()
        before = self._files()
        got = MODULE.refresh(AREA, self.co.root)
        self.assertEqual((got["maintenance_status"], got["changed"]), ("FAIL", False))
        self.assertEqual(got["errors"], {"maintenance_errors": ["fingerprint is stale", "a guide is missing"]})
        self.assertEqual(self._files(), before)

    def test_gate_and_command_are_refused(self) -> None:
        before = self._files()
        for asked in (
            {"gates": [("runtime", "PASS", f"{MAINT}/evidence/other.log", "x")]},
            {"commands": [f"python -B {MAINT}/tests/test_contract.py"]},
        ):
            with self.subTest(asked=asked), self.assertRaisesRegex(MODULE.UsageError, "keeps lanes"):
                MODULE.refresh(AREA, self.co.root, **asked)
        self.assertEqual(self._files(), before)


class RefusalTests(unittest.TestCase):
    """Every refusal happens before anything is written."""

    def setUp(self) -> None:
        self.co = Checkout()
        self.addCleanup(self.co.close)
        self.before = {p: p.read_bytes() for p in self.co.root.rglob("*") if p.is_file()}

    def tearDown(self) -> None:
        after = {p: p.read_bytes() for p in self.co.root.rglob("*") if p.is_file()}
        self.assertEqual(self.before, after)

    def _refused(self, pattern: str, **kwargs) -> None:
        with self.assertRaisesRegex(MODULE.UsageError, pattern):
            MODULE.refresh(kwargs.pop("area", AREA), self.co.root, date="2026-11-29", **kwargs)

    def test_bad_area_name(self) -> None:
        self._refused("folder path under maintenances", area="../x")
        self._refused("folder path under maintenances", area="a//b")
        self._refused("folder path under maintenances", area="")
        self._refused("no check_trackers.py", area="missing")

    def test_bad_status(self) -> None:
        self._refused("status must be", gates=[("g", "OK", f"{MAINT}/evidence/other.log", "d")])

    def test_log_outside_evidence(self) -> None:
        self._refused("not a file under", gates=[("g", "GREEN", "runtime.txt", "d")])

    def test_command_outside_area(self) -> None:
        (self.co.root / "evil.py").write_text("")
        self.before = {p: p.read_bytes() for p in self.co.root.rglob("*") if p.is_file()}
        self._refused("not a file in", commands=["python -B evil.py"])
        self._refused("not a python command", commands=["sh -c true"])
        self._refused("expected a script", commands=["python -c pass"])

    def test_pytest_paths_must_be_in_the_area(self) -> None:
        self._refused("pytest needs a path", commands=["python -B -m pytest -q"])
        self._refused("pytest path is not in", commands=["python -B -m pytest -q runtime.txt"])
        self._refused("pytest path is not in", commands=["python -B -m pytest -q --rootdir /etc"])

    def test_lanes_layout_refused(self) -> None:
        (self.co.area / "EVIDENCE.json").write_text(json.dumps({"lanes": []}))
        self.before = {p: p.read_bytes() for p in self.co.root.rglob("*") if p.is_file()}
        self._refused("layout is not handled")

    def test_both_fingerprint_keys_refused(self) -> None:
        evidence = dict(self.co.evidence, input_digest="old")
        (self.co.area / "EVIDENCE.json").write_text(json.dumps(evidence))
        self.before = {p: p.read_bytes() for p in self.co.root.rglob("*") if p.is_file()}
        self._refused("exactly one of")

    def test_unittest_discover_is_checked(self) -> None:
        start = f"{MAINT}/tests"
        self._refused("needs -s DIR", commands=["python -B -m unittest discover -v"])
        self._refused("not a directory in", commands=["python -B -m unittest discover -s tools"])
        self._refused("not a directory in", commands=[f"python -B -m unittest discover -s {start} -t /"])
        self._refused("file name pattern", commands=[f"python -B -m unittest discover -s {start} -p a/b.py"])
        self._refused("option not accepted", commands=[f"python -B -m unittest discover -s {start} --locals"])
        self._refused("option not accepted", commands=[f"python -B -m unittest discover -s {start} -p"])

    def test_cli_usage_error_exit_2(self) -> None:
        with redirect_stderr(StringIO()) as err:
            status = MODULE.main(["refresh", "../x", "--repo", str(self.co.root)])
        self.assertEqual(status, 2)
        self.assertIn("folder path under maintenances", err.getvalue())


class CheckAllTests(unittest.TestCase):
    """``check``: every live area's checker, by exit status."""

    def _area(self, root: Path, rel: str, code: str, where: str = "_maintenance") -> None:
        area = root / "maintenances" / rel
        (area / where).mkdir(parents=True, exist_ok=True)
        (area / "MAINTENANCE.json").write_text("{}\n")
        (area / where / "check_trackers.py").write_text(code)

    def _root(self, tmp: str) -> Path:
        root = Path(tmp)
        (root / "tools").mkdir()
        self._area(root, "ok", "print('maintenance=PASS release=BLOCKED')\n")
        self._area(root, "nested/deep", "print('ok')\n", where="_maintenance/tools")
        self._area(root, "bad", "print('inventory: stale'); raise SystemExit(1)\n")
        # Archived checkers no longer apply and are not run.
        self._area(root, "ok/_maintenance/history/old", "raise SystemExit(2)\n")
        return root

    def test_reports_each_area_by_exit_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            got = MODULE.check_all(root)
            self.assertEqual(
                [(r["area"], r["status"]) for r in got["areas"]],
                [("bad", "FAIL"), ("nested/deep", "PASS"), ("ok", "PASS")],
            )
            self.assertEqual(got["failed"], ["bad"])
            self.assertTrue(all(0 < r["seconds"] < 300 for r in got["areas"]), got["areas"])
            self.assertIn("inventory: stale", got["areas"][0]["tail"])
            self.assertEqual(list(root.rglob("__pycache__")), [])

    def test_missing_checker_and_timeout_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tools").mkdir()
            (root / "maintenances" / "empty").mkdir(parents=True)
            (root / "maintenances" / "empty" / "MAINTENANCE.json").write_text("{}\n")
            self._area(root, "slow", "import time; time.sleep(5)\n")
            got = MODULE.check_all(root, timeout=0.5)
            self.assertEqual({r["area"]: r["status"] for r in got["areas"]},
                             {"empty": "MISSING", "slow": "TIMEOUT"})

    def test_base_tells_inherited_from_new_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as tmp2:
            head = self._root(tmp)
            self._area(head, "broke", "raise SystemExit(1)\n")
            self._area(head, "added", "raise SystemExit(1)\n")
            base = Path(tmp2)
            (base / "tools").mkdir()
            self._area(base, "bad", "raise SystemExit(1)\n")  # failing there too
            self._area(base, "broke", "pass\n")  # passing there
            self._area(base, "ok", "raise SystemExit(1)\n")  # passes in head: not run
            got = MODULE.attribute(MODULE.check_all(head), base)
            origins = {r["area"]: r.get("origin") for r in got["areas"]}
            self.assertEqual(
                origins,
                {"added": "new", "bad": "base", "broke": "this change", "nested/deep": None, "ok": None},
            )
            self.assertEqual(got["failed"], ["added", "bad", "broke"])
            self.assertEqual(got["base"], str(base))

    def test_base_runs_nothing_when_all_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            head = Path(tmp)
            (head / "tools").mkdir()
            self._area(head, "ok", "pass\n")
            # The base is never run when everything passes: its checker
            # would leave a marker file.
            base = Path(tmp) / "base"
            (base / "tools").mkdir(parents=True)
            marker = Path(tmp) / "ran"
            self._area(base, "ok", f"open({str(marker)!r}, 'w').close()\n")
            got = MODULE.attribute(MODULE.check_all(head), base)
            self.assertEqual([r.get("origin") for r in got["areas"]], [None])
            self.assertFalse(marker.exists())

    def test_only_limits_the_areas_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            got = MODULE.check_all(root, only=["ok", "nope"])
            self.assertEqual([r["area"] for r in got["areas"]], ["ok"])

    def test_cli_base_keeps_the_exit_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as tmp2:
            head = self._root(tmp)
            base = self._root(tmp2)
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(MODULE.main(["check", "--repo", str(head), "--base", str(base)]), 1)
            self.assertIn("origin: base (fails on the base too", out.getvalue())
            (base / "maintenances" / "bad" / "_maintenance" / "check_trackers.py").write_text("pass\n")
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(MODULE.main(["check", "--repo", str(head), "--base", str(base)]), 1)
            self.assertIn("origin: this change", out.getvalue())
            self.assertIn("area_evidence.py refresh bad", out.getvalue())
            with redirect_stderr(StringIO()) as err:
                self.assertEqual(MODULE.main(["check", "--repo", str(head), "--base", str(head)]), 2)
            self.assertIn("checkout being checked", err.getvalue())
            with redirect_stderr(StringIO()):
                self.assertEqual(MODULE.main(["check", "--repo", str(head), "--base", "/nonexistent/x"]), 2)

    def test_cli_exit_status_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(MODULE.main(["check", "--repo", str(root), "--json"]), 1)
            self.assertEqual(json.loads(out.getvalue())["failed"], ["bad"])
            (root / "maintenances" / "bad" / "_maintenance" / "check_trackers.py").write_text("pass\n")
            with redirect_stdout(StringIO()):
                self.assertEqual(MODULE.main(["check", "--repo", str(root)]), 0)
            with redirect_stderr(StringIO()):
                self.assertEqual(MODULE.main(["check", "--repo", str(root), "--timeout", "0"]), 2)

    def test_areas_run_side_by_side_and_keep_their_order(self) -> None:
        # Each of the two waits for the mark of the other one: run one after
        # another, both would end with an error.
        meet = (
            "import sys, time\nfrom pathlib import Path\n"
            "here = Path({root!r}); (here / '{me}').touch()\n"
            "end = time.time() + 20\n"
            "while not (here / '{other}').exists():\n"
            "    time.sleep(0.01)\n"
            "    if time.time() > end: sys.exit(1)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tools").mkdir()
            self._area(root, "a", meet.format(root=tmp, me="a", other="b") + "time.sleep(0.3)\n")
            self._area(root, "b", meet.format(root=tmp, me="b", other="a"))
            got = MODULE.check_all(root, jobs=2)
            self.assertEqual([(r["area"], r["status"]) for r in got["areas"]], [("a", "PASS"), ("b", "PASS")])

    def test_cli_jobs_must_be_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            for jobs in ("0", "-1"):
                with self.subTest(jobs=jobs), redirect_stderr(StringIO()) as err:
                    self.assertEqual(MODULE.main(["check", "--repo", str(root), "--jobs", jobs]), 2)
                    self.assertIn("--jobs must be 1 or more", err.getvalue())


class RefreshStaleTests(unittest.TestCase):
    """``refresh --stale``: every area that does not pass, and only those."""

    def setUp(self) -> None:
        self.co = Checkout()
        self.addCleanup(self.co.close)
        (self.co.area.parent / "MAINTENANCE.json").write_text("{}\n")
        for name, mark in (("zbroken", "broken"), ("lanes", None)):
            area = self.co.root / "maintenances" / name / "_maintenance"
            area.mkdir(parents=True)
            (area.parent / "MAINTENANCE.json").write_text("{}\n")
            (area / "check_trackers.py").write_text(LANES_CHECKER + "raise SystemExit(1 if found else 0)\n")
            (area / "EVIDENCE.json").write_text('{"lanes": [], "runtime_tree_fingerprint": "old"}\n')
            if mark:
                (area / mark).touch()

    def _main(self, *args: str) -> tuple:
        out = StringIO()
        with redirect_stdout(out):
            status = MODULE.main(["refresh", "--stale", "--repo", str(self.co.root), *args])
        return status, out.getvalue()

    def test_a_refused_area_does_not_stop_the_others(self) -> None:
        status, out = self._main()
        self.assertEqual(status, 1)
        self.assertIn("demo: maintenance=PASS", out)
        self.assertIn("lanes: maintenance=PASS", out)
        self.assertIn("zbroken: refused:", out)
        self.assertEqual(MODULE.check_all(self.co.root)["failed"], ["zbroken"])
        status, out = self._main("--json")
        self.assertEqual((status, json.loads(out)["failed"]), (1, ["zbroken"]))
        self.assertEqual([row["area"] for row in json.loads(out)["areas"]], ["zbroken"])  # the others are untouched

    def test_nothing_stale(self) -> None:
        (self.co.root / "maintenances" / "zbroken" / "_maintenance" / "broken").unlink()
        self.assertEqual(self._main()[0], 0)
        self.assertEqual(self._main(), (0, "no area is stale\n"))

    def test_cli_needs_one_area_or_stale(self) -> None:
        gate = ["--gate", "x", "GREEN", "log", "text"]
        for args in ([], ["demo", "--stale"], ["--stale", *gate], ["--stale", "--command", "python x.py"]):
            with self.subTest(args=args), redirect_stderr(StringIO()) as err:
                self.assertEqual(MODULE.main(["refresh", *args, "--repo", str(self.co.root)]), 2)
                self.assertIn("one AREA, or --stale", err.getvalue())


if __name__ == "__main__":
    unittest.main()
