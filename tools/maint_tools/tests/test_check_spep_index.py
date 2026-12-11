# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for check_spep_index.py; standard library only, no build."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_spep_index.py"
SPEC = importlib.util.spec_from_file_location("check_spep_index", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def proposal(number: str, status: str = "Completed", title: str = "", label: str = "") -> str:
    label = label or f".. _spep_{number}:"
    title = title or f"SPEP{number}: Something"
    return f"{label}\n\n{'=' * len(title)}\n{title}\n{'=' * len(title)}\n\n:Status: {status}\n"


def index(*blocks) -> str:
    out = ["Index", "=====", ""]
    for caption, entries in blocks:
        out += [".. toctree::", "   :maxdepth: 1"]
        if caption:
            out.append(f"   :caption: {caption}")
        out.append("")
        out += [f"   {e}" for e in entries]
        out.append("")
    return "\n".join(out)


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, proposals, index_text):
        for number, text in proposals.items():
            folder = self.root / f"spep{number}"
            folder.mkdir()
            (folder / "proposal.rst").write_text(text, encoding="utf-8")
        (self.root / "index.rst").write_text(index_text, encoding="utf-8")
        return MODULE.check(self.root)["problems"]

    def test_agreeing_index_passes(self):
        problems = self.make(
            {"000": proposal("000", "Accepted"), "001": proposal("001"), "002": proposal("002", "Discussion")},
            index(("Template", ["template"]), ("Accepted", ["spep000/proposal"]),
                  ("Completed", ["spep001/proposal"]), ("Discussion", ["spep002/proposal"])),
        )
        self.assertEqual(problems, [])

    def test_one_proposal_under_four_statuses(self):
        # Issue #38: SPEP000 was listed under every caption.
        problems = self.make(
            {"000": proposal("000", "Accepted")},
            index(*[(c, ["spep000/proposal"]) for c in ("Accepted", "Under review", "Delayed review", "Rejected")]),
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("listed 4 times", problems[0])

    def test_wrong_caption_missing_entry_and_dangling_entry(self):
        problems = self.make(
            {"001": proposal("001", "Progress"), "002": proposal("002")},
            index(("Completed", ["spep001/proposal", "spep009/proposal"])),
        )
        joined = "\n".join(problems)
        self.assertIn("spep001 has status 'Progress' but is listed under caption 'Completed'", joined)
        self.assertIn("spep002 (status Completed) is not listed", joined)
        self.assertIn("lists spep009/proposal, which does not exist", joined)

    def test_status_title_and_label_must_be_right(self):
        problems = self.make(
            {
                "001": proposal("001", "Done"),
                "002": proposal("002", title="SPEP003: Wrong number"),
                "003": proposal("003", label=".. _spep_3:"),
                "004": "No status, title or label\n",
            },
            index(("Done", ["spep001/proposal"]), ("Completed", ["spep002/proposal", "spep003/proposal"]),
                  ("Completed", ["spep004/proposal"])),
        )
        joined = "\n".join(problems)
        self.assertIn("spep001: status 'Done' is not one of", joined)
        self.assertIn("spep002: the title must start with 'SPEP002:'", joined)
        self.assertIn("spep003: the reference label must be '.. _spep_003:'", joined)
        self.assertIn("spep004: no :Status: field", joined)

    def test_toctree_parsing(self):
        trees = MODULE.toctrees(index(("A", ["x", "spep001/proposal"]), (None, ["template"])) + "\nText after.\n")
        self.assertEqual(trees, [("A", ["x", "spep001/proposal"]), (None, ["template"])])

    def test_main_exit_statuses(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(MODULE.main(["--spep-dir", str(self.root / "none")]), 2)
            self.make({"001": proposal("001")}, index(("Completed", ["spep001/proposal"])))
            self.assertEqual(MODULE.main(["--spep-dir", str(self.root), "--json"]), 0)
        self.assertEqual(json.loads(out.getvalue())["proposals"], {"spep001": "Completed"})


class RepositoryGateTests(unittest.TestCase):
    """The real index must agree with the real proposals."""

    def test_repository_index(self):
        if not MODULE.DEFAULT_DIR.is_dir():
            self.skipTest("no SPEP folder in this checkout")
        report = MODULE.check(MODULE.DEFAULT_DIR)
        self.assertEqual(report["problems"], [])
        self.assertGreaterEqual(len(report["proposals"]), 13)


if __name__ == "__main__":
    unittest.main()
