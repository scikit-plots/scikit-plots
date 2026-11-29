"""Tests for tools/live_probe.py that need neither the MCP SDK nor a build.

The live exchange itself is the evidence (``evidence/stdio-live.log``,
``evidence/http-live.log``); these tests pin what decides PASS or FAIL and how
the command line refuses a run it cannot make.
"""

from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "live_probe.py"
SPEC = importlib.util.spec_from_file_location("live_probe", TOOL)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _call(count=1, passages=1, citations=1, is_error=False):
    content = {
        "count": count,
        "passages": [{}] * passages,
        "citations": [{"doc_id": f"d{i}"} for i in range(citations)],
    }
    return {"is_error": is_error, "content": content}


class CheckExchangeTests(unittest.TestCase):
    def test_a_good_exchange_passes(self):
        call = _call()
        self.assertEqual(MODULE.check_exchange(["search_docs"], call, dict(call), "text"), [])

    def test_each_failure_is_named(self):
        cases = {
            "does not list search_docs": (["other"], _call(), _call(), "t"),
            "returned an error": (["search_docs"], _call(is_error=True), _call(), "t"),
            "no passage": (["search_docs"], _call(0, 0, 0), _call(0, 0, 0), "t"),
            "does not match": (["search_docs"], _call(count=2), _call(count=2), "t"),
            "different results": (["search_docs"], _call(), {"is_error": False, "content": None}, "t"),
            "gave no text": (["search_docs"], _call(), _call(), None),
        }
        for needle, args in cases.items():
            with self.subTest(needle):
                failed = MODULE.check_exchange(*args)
                self.assertTrue(any(needle in line for line in failed), failed)

    def test_the_module_imports_neither_sdk_nor_runtime(self):
        self.assertNotIn("mcp", MODULE.__dict__)
        source = TOOL.read_text(encoding="utf-8")
        self.assertNotIn("import scikitplot", source)


class CommandLineTests(unittest.TestCase):
    def test_help_runs_isolated(self):
        r = subprocess.run([sys.executable, "-I", str(TOOL), "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("stdio", r.stdout)

    def test_non_positive_timeout_is_refused(self):
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(MODULE.main(["stdio", "--timeout", "0"]), 2)
        self.assertIn("--timeout must be positive", err.getvalue())

    def test_missing_sdk_is_unavailable_not_fail(self):
        original = MODULE._require_sdk

        def absent():
            raise MODULE.ProbeUnavailable("the official mcp SDK is not importable: test")

        MODULE._require_sdk = absent
        try:
            with redirect_stderr(io.StringIO()) as err:
                self.assertEqual(MODULE.main(["http"]), 2)
        finally:
            MODULE._require_sdk = original
        self.assertIn("UNAVAILABLE", err.getvalue())


if __name__ == "__main__":
    unittest.main()
