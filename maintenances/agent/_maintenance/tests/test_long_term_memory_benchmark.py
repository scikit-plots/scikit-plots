"""
Tests for maintenances/agent/_maintenance/tools/long_term_memory_benchmark.py.

They run it on a stand-in of ``scikitplot.agent``, so they need no build.
Run: ``python -B maintenances/agent/_maintenance/tests/test_long_term_memory_benchmark.py``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[4]
TOOL = ROOT / "maintenances/agent/_maintenance/tools/long_term_memory_benchmark.py"
STANDIN = ROOT / "tools/maint_tools/submodule_check.py"

#: Put before the tool: a memory that says "stored" and writes only the first time.
FORGETFUL = """
import scikitplot.agent as agent
write = agent.FileLongTermMemory._write
def once(self, temp, records):
    if not self.path.exists():
        write(self, temp, records)
agent.FileLongTermMemory._write = once
"""


class LongTermMemoryBenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.package = Path(cls.scratch.name, "package")
        subprocess.run(
            [sys.executable, "-B", str(STANDIN), "standin", "agent", str(cls.package)],
            check=True,
            capture_output=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def run_tool(self, *args, tool=TOOL):
        return subprocess.run(
            [sys.executable, "-B", str(tool), *args],
            env={**os.environ, "PYTHONPATH": str(self.package)},
            capture_output=True,
            text=True,
            check=False,
        )

    def test_time_measures_each_size(self):
        done = self.run_tool("time", "--records", "3", "20", "--repeat", "2", "--json")
        self.assertEqual(done.returncode, 0, done.stderr)
        rows = json.loads(done.stdout)
        self.assertEqual([row["records"] for row in rows], [3, 20])
        for row in rows:
            for name in ("first_read_ms", "recall_ms", "remember_ms"):
                self.assertGreater(row[name], 0)

    def test_a_short_time_is_not_rounded_to_nothing(self):
        spec = importlib.util.spec_from_file_location("benchmark", TOOL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # One call takes 0.02 milliseconds, as on a fast computer.
        with mock.patch.object(module.time, "perf_counter", side_effect=[1.0, 1.00002]):
            self.assertEqual(module._milliseconds(lambda: None, 1), 0.02)

    def test_kill_loses_no_confirmed_record(self):
        done = self.run_tool("kill", "--rounds", "2", "--json")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        (row,) = json.loads(done.stdout)
        self.assertEqual((row["writers_killed"], row["lost"]), (4, 0))
        self.assertGreaterEqual(row["confirmed"], 4)

    def test_kill_notices_a_memory_that_loses_records(self):
        broken = Path(self.scratch.name, "broken.py")
        broken.write_text(
            TOOL.read_text(encoding="utf-8").replace(
                "\nHAPPENED =", FORGETFUL + "\nHAPPENED =", 1
            ),
            encoding="utf-8",
        )
        done = self.run_tool("kill", "--rounds", "1", "--json", tool=broken)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertGreater(json.loads(done.stdout)[0]["lost"], 0)

    def test_wrong_numbers_are_refused(self):
        for args in ((), ("time", "--records", "0"), ("kill", "--rounds", "-1")):
            self.assertEqual(self.run_tool(*args).returncode, 2, args)


if __name__ == "__main__":
    unittest.main()
