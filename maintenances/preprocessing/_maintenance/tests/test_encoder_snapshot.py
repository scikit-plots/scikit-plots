# SPDX-License-Identifier: BSD-3-Clause
"""Tests for _maintenance/tools/encoder_snapshot.py (no build, no NumPy needed)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "encoder_snapshot.py"
SPEC = importlib.util.spec_from_file_location("encoder_snapshot", TOOL)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class FakeEncoder:
    """Categories are the sorted values; ``fail_on`` raises like an encoder."""

    def __init__(self, fail_on=None, order=None):
        self.fail_on, self.order = fail_on, order

    def fit(self, X):
        flat = [v for row in X for v in row]
        if self.fail_on in flat:
            raise ValueError(f"Found unknown categories {[self.fail_on]}")
        self.categories_ = {0: sorted(set(flat), key=str)}
        return self

    def transform(self, X):
        return [[int(v in row) for v in self.categories_[0]] for row in X]

    def get_feature_names_out(self):
        return [f"x0_{v}" for v in self.categories_[0]]

    def inverse_transform(self, T):
        return [tuple(v for v, bit in zip(self.categories_[0], row) if bit) for row in T]


def rows(values, dtype):
    return values


class RunTests(unittest.TestCase):
    def test_markers_become_none_and_nan(self) -> None:
        got = MODULE._unmark([["a", MODULE.NONE], [MODULE.NAN]])
        self.assertIsNone(got[0][1])
        self.assertNotEqual(got[1][0], got[1][0])

    def test_an_ok_case_records_outputs(self) -> None:
        record = MODULE.run_case({"name": "c", "X": [["b"], ["a"]], "X2": [["a"]]}, FakeEncoder, rows)
        self.assertEqual(record["outcome"]["result"], "ok")
        self.assertEqual(record["outcome"]["categories"], [["'a'", "'b'"]])
        self.assertEqual(record["outcome"]["T"], [["0", "1"], ["1", "0"]])
        self.assertEqual(record["outcome"]["T2"], [["1", "0"]])
        self.assertEqual(record["outcome"]["names"], ["x0_a", "x0_b"])

    def test_inverse_is_recorded_only_when_requested(self) -> None:
        plain = MODULE.run_case({"name": "p", "X": [["b"], ["a"]]}, FakeEncoder, rows)
        self.assertNotIn("inv", plain["outcome"])
        record = MODULE.run_case({"name": "i", "X": [["b"], ["a"]], "inverse": True}, FakeEncoder, rows)
        self.assertEqual(record["outcome"]["inv"], [["'b'"], ["'a'"]])

    def test_an_error_records_type_and_message(self) -> None:
        case = {"name": "e", "X": [["z"]], "kwargs": {"fail_on": "z"}}
        record = MODULE.run_case(case, FakeEncoder, rows)
        self.assertEqual(
            record["outcome"],
            {"result": "raise", "type": "ValueError", "message": "Found unknown categories ['z']"},
        )

    def test_every_committed_case_has_a_unique_name_and_rows(self) -> None:
        names = [c["name"] for c in MODULE.CASES]
        self.assertEqual(len(names), len(set(names)))
        for case in MODULE.CASES:
            self.assertIsInstance(case["X"], list)
            self.assertIn(case.get("dtype"), (None, "object", "float", "int"))


class CompareTests(unittest.TestCase):
    def test_seeds_that_disagree_make_a_case_unstable(self) -> None:
        a = {"x": {"outcome": 1, "warnings": []}, "y": {"outcome": 1, "warnings": []}}
        b = {"x": {"outcome": 2, "warnings": []}, "y": {"outcome": 1, "warnings": []}}
        merged = MODULE.merge_seeds({1: b, 0: a})
        self.assertEqual(merged["x"]["stable"], False)
        self.assertEqual(merged["x"]["outcome"], 1)  # the first seed's record
        self.assertEqual(merged["y"]["stable"], True)
        self.assertEqual(merged["y"]["seeds"], [0, 1])

    def test_compare_lists_each_kind_of_difference(self) -> None:
        before = {"same": {"outcome": 1, "warnings": []}, "chg": {"outcome": 1, "warnings": []},
                  "gone": {"outcome": 1, "warnings": []}, "wobbly": {"outcome": 1, "warnings": [],
                                                                     "stable": False}}
        after = {"same": {"outcome": 1, "warnings": []}, "chg": {"outcome": 2, "warnings": []},
                 "new": {"outcome": 1, "warnings": []}, "wobbly": {"outcome": 1, "warnings": []}}
        result = MODULE.compare(before, after)
        self.assertEqual(result["changed"], ["chg"])
        self.assertEqual(result["added"], ["new"])
        self.assertEqual(result["removed"], ["gone"])
        self.assertEqual(result["unstable"], ["wobbly"])

    def test_main_compare_exit_status_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            one, two = Path(tmp) / "a.json", Path(tmp) / "b.json"
            one.write_text(json.dumps({"c": {"outcome": 1, "warnings": []}}))
            two.write_text(json.dumps({"c": {"outcome": 1, "warnings": []}}))
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(MODULE.main(["compare", str(one), str(two)]), 0)
            self.assertIn("identical: 1 cases", out.getvalue())
            two.write_text(json.dumps({"c": {"outcome": 2, "warnings": []}}))
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(MODULE.main(["compare", str(one), str(two), "--json"]), 1)
            self.assertEqual(json.loads(out.getvalue())["changed"], ["c"])

    def test_the_tool_imports_nothing_from_scikitplot(self) -> None:
        self.assertNotIn("scikitplot", MODULE.__dict__)
        self.assertNotIn("numpy", MODULE.__dict__)


if __name__ == "__main__":
    unittest.main()
