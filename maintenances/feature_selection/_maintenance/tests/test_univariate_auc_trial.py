"""
Tests for maintenances/feature_selection/_maintenance/tools/univariate_auc_trial.py.

``univariate_auc`` is a stand-in, so these tests need no scikit-plots build. Run:
``python -B maintenances/feature_selection/_maintenance/tests/test_univariate_auc_trial.py``.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

TOOL = Path(__file__).resolve().parents[1] / "tools" / "univariate_auc_trial.py"
SPEC = importlib.util.spec_from_file_location("univariate_auc_trial", TOOL)
assert SPEC is not None and SPEC.loader is not None
tool = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = tool
SPEC.loader.exec_module(tool)


seen: list = []  # what the stand-in was given


def _measure(**words):
    """Return a stand-in that gives every column its right word, or one of ``words``."""

    def measure(X, y, **options):
        seen.append((len(X), options))
        right = tool.make_table(np.random.default_rng(0), 50, 0.2)[2]
        rows = [
            {
                "feature": name,
                "direction": words.get(name, right[name][0]),
                "missing_direction": "rises" if name == "empty_tells" else "not_shown",
            }
            for name in X
        ]
        return SimpleNamespace(table=pd.DataFrame(rows))

    return measure


class TrialTests(unittest.TestCase):
    def test_a_table_has_the_rates_that_it_says(self):
        rng = np.random.default_rng(0)
        X, y, right = tool.make_table(rng, 60_000, 0.2)
        self.assertEqual(list(X), list(right))
        self.assertAlmostEqual(y.mean(), 0.2, delta=0.01)
        rate = pd.Series(y).groupby(X["zero_then_flat"]).mean()
        self.assertEqual(rate[0], 0.0)
        self.assertLess(rate[1:].max() - rate[1:].min(), 0.05)
        place = np.log(X["rises"])
        self.assertAlmostEqual(y[place < 0.5].mean() / y[place > 0.5].mean(), 1 / 3, 1)
        empty = X["empty_tells"].isna()
        self.assertGreater(y[empty].mean(), 2 * y[~empty].mean())

    def test_the_same_seed_gives_the_same_table(self):
        one, other = (tool.make_table(np.random.default_rng(3), 300, 0.1) for _ in "ab")
        pd.testing.assert_frame_equal(one[0], other[0])

    def test_right_and_false_words_are_counted(self):
        options = {"tables": 4, "n": 60, "base": 0.2, "seed": 0}
        good = tool.trial(_measure(), **options)
        self.assertEqual(good["tables_with_a_false_word"], 0.0)
        self.assertEqual(good["empty_cells_found"], 1.0)
        self.assertEqual(set(good["right_word"].values()), {1.0})
        bad = tool.trial(_measure(normal="rises", rises="falls"), **options)
        self.assertEqual(bad["tables_with_a_false_word"], 1.0)
        self.assertEqual(bad["right_word"]["rises"], 0.0)
        # a wrong word on a column that tells something is no false alarm
        self.assertEqual(
            tool.trial(_measure(rises="falls"), **options)["tables_with_a_false_word"],
            0.0,
        )

    def test_copies_are_given_as_groups(self):
        seen.clear()
        tool.trial(_measure(), tables=1, n=40, base=0.2, seed=0, copies=3)
        ((rows, options),) = seen
        self.assertEqual(rows, 120)
        self.assertEqual(options["groups"].tolist()[:4], [0, 0, 0, 1])

    def test_more_than_five_percent_beyond_luck(self):
        def share(count):
            return {"tables_with_a_false_word": count / 200, "tables": 200}

        self.assertFalse(tool.too_many(share(10)))
        self.assertFalse(tool.too_many(share(17)))
        self.assertTrue(tool.too_many(share(19)))

    def _main(self, measure, *argv):
        package = ModuleType("scikitplot.feature_selection")
        package.univariate_auc = measure
        parent = ModuleType("scikitplot")
        parent.feature_selection = package
        names = {"scikitplot": parent, "scikitplot.feature_selection": package}
        out = io.StringIO()
        with mock.patch.dict(sys.modules, names), redirect_stdout(out):
            code = tool.main(["--rows", "60", "--base", "0.2", *argv])
        return code, out.getvalue()

    def test_the_command(self):
        code, text = self._main(_measure(), "--tables", "3", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(text)[0]["tables"], 3)
        code, text = self._main(_measure(flag="rises"), "--tables", "3")
        self.assertEqual(code, 1)
        self.assertIn("tables with a false word 100.0%", text)

    def test_rows_and_base_go_together(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            tool.main(["--rows", "60"])


if __name__ == "__main__":
    unittest.main()
