# scikitplot/seaborn/tests/test__decile.py

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Test suite for scikitplot.seaborn._decile (decileplot / _DecilePlotter).

Coverage
--------
- print_labels / get_feature_infos: structure, key presence, JSON output.
- _prepare_subset: all validation rules added by Bug #6 fix (binary, range,
  finite, weight guards).
- compute_decile_table: column completeness (rate_resp_pct Bug #9), monotonic
  cumulative columns, count identities, division-by-zero guards (Bug #7).
- decileplot: all kind values, returns correct type, early-exit, n_deciles param;
  asking for the table touches no figure.
- decileplot legend with hue: every group is named once, beside its own color and
  with its own score; each line of comparison is named once.
"""

from __future__ import annotations

import io
import json
import sys
import unittest
import warnings
from unittest import mock

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .._decile import (
    _assign_deciles,
    _DecilePlotter,
    decileplot,
    get_feature_infos,
    print_labels,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_data(n=200, seed=42, prevalence=0.3):
    rng = np.random.default_rng(seed)
    y_true = (rng.uniform(size=n) < prevalence).astype(int)
    y_score = np.clip(y_true * 0.5 + rng.uniform(0, 0.5, n), 0.0, 1.0)
    return y_true, y_score.astype(float)


def _make_df(n=200, seed=42, prevalence=0.3):
    y_true, y_score = _make_data(n, seed, prevalence)
    return pd.DataFrame({"x": y_true, "y": y_score})


class _Base(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def _p(self):
        return _DecilePlotter()

    def _sub(self, x, y, weights=None):
        d = {"x": x, "y": y}
        if weights is not None:
            d["weights"] = weights
        return pd.DataFrame(d)


# ===========================================================================
# 1. get_feature_infos / print_labels
# ===========================================================================

class TestGetFeatureInfos(_Base):

    EXPECTED_KEYS = [
        "decile", "prob_min", "prob_max", "prob_avg",
        "cnt_resp_true", "cnt_resp_false", "cnt_resp_total",
        "cnt_resp_rndm_true", "cnt_resp_wiz_true",
        "rate_resp", "overall_rate",
        "cum_resp_true", "cum_resp_true_pct",
        "cum_resp_false", "cum_resp_false_pct",
        "cum_resp_total", "cum_resp_total_pct",
        "cumulative_lift", "decile_wise_lift", "KS",
    ]

    def test_returns_dict(self):
        self.assertIsInstance(get_feature_infos(), dict)

    def test_expected_keys_present(self):
        info = get_feature_infos()
        for key in self.EXPECTED_KEYS:
            self.assertIn(key, info, f"Missing key: {key}")

    def test_all_values_non_empty_strings(self):
        for k, v in get_feature_infos().items():
            self.assertIsInstance(v, str)
            self.assertGreater(len(v), 0, f"Empty value for key: {k}")

    def test_print_labels_json_valid(self):
        buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = buf
        try:
            print_labels(as_json=True, indent=2)
        finally:
            sys.stdout = old_stdout
        parsed = json.loads(buf.getvalue())
        self.assertIsInstance(parsed, dict)

    def test_print_labels_pprint_nonempty(self):
        buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = buf
        try:
            print_labels(as_json=False)
        finally:
            sys.stdout = old_stdout
        self.assertGreater(len(buf.getvalue()), 0)


# ===========================================================================
# 2. _prepare_subset — Bug #6 validations
# ===========================================================================

class TestPrepareSubset(_Base):

    def test_correct_types(self):
        y_true, y_score, w = self._p()._prepare_subset(
            self._sub([0, 1, 0, 1], [0.1, 0.9, 0.3, 0.7])
        )
        self.assertIsInstance(y_true, np.ndarray)
        self.assertIsInstance(y_score, np.ndarray)
        self.assertIsNone(w)

    def test_y_true_dtype_int(self):
        y_true, _, _ = self._p()._prepare_subset(self._sub([0.0, 1.0], [0.2, 0.8]))
        self.assertTrue(np.issubdtype(y_true.dtype, np.integer))

    def test_empty_returns_none_triple(self):
        sub = pd.DataFrame({"x": [np.nan], "y": [np.nan]})
        self.assertEqual(self._p()._prepare_subset(sub), (None, None, None))

    def test_nan_rows_dropped(self):
        sub = self._sub([0, np.nan, 1], [0.1, 0.5, 0.9])
        y_true, y_score, _ = self._p()._prepare_subset(sub)
        self.assertEqual(len(y_true), 2)

    def test_weights_extracted(self):
        sub = self._sub([0, 1, 0], [0.1, 0.9, 0.2], [1.0, 2.0, 3.0])
        _, _, w = self._p()._prepare_subset(sub)
        self.assertIsNotNone(w)
        np.testing.assert_array_equal(w, [1.0, 2.0, 3.0])

    def test_negative_weight_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self._p()._prepare_subset(self._sub([0, 1], [0.2, 0.8], [-1.0, 1.0]))
        self.assertIn("non-negative", str(ctx.exception))

    def test_inf_weight_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self._p()._prepare_subset(self._sub([0, 1], [0.2, 0.8], [np.inf, 1.0]))
        self.assertIn("NaN or infinite", str(ctx.exception))

    def test_non_binary_y_true_raises(self):
        """Bug #6: multiclass labels must now raise ValueError."""
        with self.assertRaises(ValueError) as ctx:
            self._p()._prepare_subset(self._sub([0, 1, 2], [0.1, 0.5, 0.9]))
        self.assertIn("binary", str(ctx.exception).lower())

    def test_y_score_above_1_raises(self):
        """Bug #6: scores > 1 must raise."""
        with self.assertRaises(ValueError) as ctx:
            self._p()._prepare_subset(self._sub([0, 1], [0.5, 1.5]))
        self.assertIn("[0, 1]", str(ctx.exception))

    def test_y_score_below_0_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self._p()._prepare_subset(self._sub([0, 1], [-0.1, 0.8]))
        self.assertIn("[0, 1]", str(ctx.exception))

    def test_inf_in_y_true_raises(self):
        with self.assertRaises(ValueError):
            self._p()._prepare_subset(self._sub([0, np.inf], [0.2, 0.8]))

    def test_inf_in_y_score_raises(self):
        with self.assertRaises(ValueError):
            self._p()._prepare_subset(self._sub([0, 1], [0.2, np.inf]))


# ===========================================================================
# 3. compute_decile_table
# ===========================================================================

class TestComputeDecileTable(_Base):

    # All columns the table must contain (rate_resp_pct is Bug #9)
    REQUIRED_COLS = [
        "decile", "prob_min", "prob_max", "prob_avg",
        "cnt_resp_total", "cnt_resp_true", "cnt_resp_false",
        "cnt_resp_rndm_true", "cnt_resp_wiz_true",
        "rate_resp", "rate_resp_pct",
        "overall_rate",
        "cum_resp_total", "cum_resp_total_pct",
        "cum_resp_true", "cum_resp_true_pct",
        "cum_resp_false", "cum_resp_false_pct",
        "cumulative_lift", "decile_wise_lift", "KS",
    ]

    def _dt(self, n=200, seed=42, n_deciles=10, prevalence=0.3):
        y_true, y_score = _make_data(n, seed, prevalence)
        return self._p().compute_decile_table(y_true, y_score, n_deciles=n_deciles)

    def test_returns_dataframe(self):
        self.assertIsInstance(self._dt(), pd.DataFrame)

    def test_row_count_equals_n_deciles(self):
        self.assertEqual(len(self._dt(n_deciles=10)), 10)

    def test_all_required_columns_present(self):
        dt = self._dt()
        for col in self.REQUIRED_COLS:
            self.assertIn(col, dt.columns, f"Missing column: {col}")

    def test_rate_resp_pct_equals_rate_resp(self):
        """Bug #9: rate_resp_pct must equal rate_resp (alias)."""
        dt = self._dt()
        pd.testing.assert_series_equal(
            dt["rate_resp"], dt["rate_resp_pct"], check_names=False
        )

    def test_cumulative_true_monotonically_nondecreasing(self):
        dt = self._dt()
        diffs = np.diff(dt["cum_resp_true"].values)
        self.assertTrue((diffs >= 0).all(),
                        f"cum_resp_true is not monotone: {diffs}")

    def test_cum_resp_total_pct_final_value_100(self):
        dt = self._dt(n=500)
        self.assertAlmostEqual(float(dt["cum_resp_total_pct"].iloc[-1]), 100.0, places=5)

    def test_cnt_true_plus_false_equals_total(self):
        dt = self._dt()
        np.testing.assert_array_equal(
            dt["cnt_resp_true"] + dt["cnt_resp_false"],
            dt["cnt_resp_total"],
        )

    def test_total_true_sum_matches_input(self):
        y_true, y_score = _make_data()
        dt = self._p().compute_decile_table(y_true, y_score, n_deciles=10)
        self.assertEqual(dt["cnt_resp_true"].sum(), y_true.sum())

    def test_ks_bounded_0_to_100(self):
        dt = self._dt()
        self.assertTrue((dt["KS"].abs() <= 100.0 + 1e-9).all())

    def test_custom_n_deciles_5(self):
        self.assertEqual(len(self._dt(n=500, n_deciles=5)), 5)

    def test_all_positive_warns_not_raises(self):
        """Bug #7: all-positive dataset must warn, not ZeroDivisionError."""
        y_true = np.ones(100, dtype=int)
        y_score = np.linspace(0.1, 0.9, 100)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dt = self._p().compute_decile_table(y_true, y_score, n_deciles=10)
        self.assertIsInstance(dt, pd.DataFrame)
        messages = [str(w.message) for w in caught]
        self.assertTrue(
            any("negative" in m.lower() or "NaN" in m or "positive" in m.lower()
                for m in messages),
            f"Expected a warning for all-positive dataset; got: {messages}"
        )

    def test_all_negative_warns_not_raises(self):
        """Bug #7: all-negative dataset must warn, not ZeroDivisionError."""
        y_true = np.zeros(100, dtype=int)
        y_score = np.linspace(0.1, 0.9, 100)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dt = self._p().compute_decile_table(y_true, y_score, n_deciles=10)
        self.assertIsInstance(dt, pd.DataFrame)
        messages = [str(w.message) for w in caught]
        self.assertTrue(
            any("positive" in m.lower() or "NaN" in m for m in messages),
            f"Expected a warning for all-negative dataset; got: {messages}"
        )

    def test_prob_avg_within_0_1(self):
        dt = self._dt()
        self.assertTrue((dt["prob_avg"] >= 0.0).all())
        self.assertTrue((dt["prob_avg"] <= 1.0).all())

    def test_overall_rate_constant_across_rows(self):
        dt = self._dt()
        # overall_rate is a scalar broadcast; all values should be equal
        vals = dt["overall_rate"].values
        self.assertAlmostEqual(float(vals.max() - vals.min()), 0.0, places=10)


# ===========================================================================
# 4. decileplot public API
# ===========================================================================

class TestDecileplot(_Base):

    def test_kind_df_returns_dataframe(self):
        result = decileplot(_make_df(), x="x", y="y", kind="df")
        self.assertIsInstance(result, pd.DataFrame)

    def test_kind_df_has_decile_col(self):
        dt = decileplot(_make_df(), x="x", y="y", kind="df")
        self.assertIn("decile", dt.columns)

    def test_kind_df_has_cumulative_lift(self):
        dt = decileplot(_make_df(), x="x", y="y", kind="df")
        self.assertIn("cumulative_lift", dt.columns)

    def test_kind_df_touches_no_figure(self):
        mine, axes = plt.subplots(1, 2)
        axes[0].plot([1, 2])
        for ax in (None, axes[0]):
            with self.subTest(ax=ax):
                decileplot(_make_df(), x="x", y="y", kind="df", ax=ax)
                self.assertTrue(plt.fignum_exists(mine.number))
                self.assertEqual(mine.axes, list(axes))
                self.assertEqual(len(axes[0].lines), 1)

    def test_kind_df_leaves_no_figure_behind(self):
        decileplot(_make_df(), x="x", y="y", kind="df")
        self.assertEqual(plt.get_fignums(), [])

    def test_kind_report_returns_axes(self):
        ax = decileplot(_make_df(), x="x", y="y", kind="report")
        self.assertIsInstance(ax, plt.Axes)

    def test_kind_cumulative_lift_returns_axes(self):
        ax = decileplot(_make_df(), x="x", y="y", kind="cumulative_lift")
        self.assertIsInstance(ax, plt.Axes)

    def test_kind_decile_wise_lift_returns_axes(self):
        ax = decileplot(_make_df(), x="x", y="y", kind="decile_wise_lift")
        self.assertIsInstance(ax, plt.Axes)

    def test_kind_cumulative_gain_returns_axes(self):
        ax = decileplot(_make_df(), x="x", y="y", kind="cumulative_gain")
        self.assertIsInstance(ax, plt.Axes)

    def test_kind_decile_wise_gain_returns_axes(self):
        ax = decileplot(_make_df(), x="x", y="y", kind="decile_wise_gain")
        self.assertIsInstance(ax, plt.Axes)

    def test_kind_cumulative_response_returns_axes(self):
        ax = decileplot(_make_df(), x="x", y="y", kind="cumulative_response")
        self.assertIsInstance(ax, plt.Axes)

    def test_kind_ks_statistic_returns_axes(self):
        ax = decileplot(_make_df(), x="x", y="y", kind="ks_statistic")
        self.assertIsInstance(ax, plt.Axes)

    def test_invalid_kind_raises(self):
        with self.assertRaises(Exception):
            decileplot(_make_df(), x="x", y="y", kind="bad_kind")

    def test_no_xy_returns_ax_early(self):
        fig, ax = plt.subplots()
        result = decileplot(ax=ax)
        self.assertIs(result, ax)

    def test_ax_param_respected(self):
        fig, ax = plt.subplots()
        result = decileplot(_make_df(), x="x", y="y", kind="cumulative_lift", ax=ax)
        self.assertIs(result, ax)

    def test_accepts_numpy_arrays(self):
        y_true, y_score = _make_data()
        ax = decileplot(x=y_true, y=y_score, kind="cumulative_lift")
        self.assertIsInstance(ax, plt.Axes)

    def test_n_deciles_5(self):
        dt = decileplot(_make_df(500), x="x", y="y", kind="df", n_deciles=5)
        self.assertEqual(len(dt), 5)

    def test_kind_case_insensitive(self):
        ax = decileplot(_make_df(), x="x", y="y", kind="Cumulative_Lift")
        self.assertIsInstance(ax, plt.Axes)

    def test_kind_none_defaults_to_report(self):
        ax = decileplot(_make_df(), x="x", y="y")
        self.assertIsInstance(ax, plt.Axes)


# ===========================================================================
# Decile assignment, weights and hue options (SBN-DEC-001/002/003)
# ===========================================================================


class TestAssignDeciles(_Base):
    def test_exact_boundaries(self):
        # SBN-DEC-003: linspace truncated 6.999... at exact boundaries.
        for n_rows, n_deciles in ((154, 10), (94, 12), (245, 10), (1, 10), (7, 3)):
            with self.subTest(n_rows=n_rows, n_deciles=n_deciles):
                got = _assign_deciles(n_deciles, n_rows)
                expected = 1 + (n_deciles * np.arange(n_rows)) // n_rows
                np.testing.assert_array_equal(got, expected)

    def test_154_rows_give_equal_sizes(self):
        sizes = np.bincount(_assign_deciles(10, 154))[1:]
        self.assertEqual(sizes.tolist(), [16, 15, 16, 15, 15, 16, 15, 16, 15, 15])

    def test_unit_weights_equal_unweighted(self):
        for n_rows in (5, 154, 999):
            np.testing.assert_array_equal(
                _assign_deciles(10, n_rows, np.ones(n_rows)), _assign_deciles(10, n_rows)
            )

    def test_integer_weights_equal_repeated_rows_boundaries(self):
        # weight 2 on every row == each decile holds a tenth of the weight
        dec = _assign_deciles(5, 10, np.full(10, 2.0))
        np.testing.assert_array_equal(dec, _assign_deciles(5, 10))

    def test_fractional_weights(self):
        self.assertEqual(_assign_deciles(4, 5, [0.5, 0.5, 1.0, 1.0, 1.0]).tolist(), [1, 1, 2, 3, 4])

    def test_zero_total_raises(self):
        with self.assertRaisesRegex(ValueError, "sum to a positive"):
            _assign_deciles(10, 3, [0.0, 0.0, 0.0])

    def test_range_is_clipped(self):
        dec = _assign_deciles(3, 4, [1.0, 0.0, 0.0, 0.0])
        self.assertTrue(((dec >= 1) & (dec <= 3)).all())


class TestWeightedDecileTable(_Base):
    def _df(self):
        y_true, y_score = _make_data(n=154, seed=3)
        w = np.random.default_rng(3).integers(1, 5, y_true.size).astype(float)
        return pd.DataFrame({"x": y_true, "y": y_score, "w": w, "one": np.ones(y_true.size)})

    def test_unit_weights_match_unweighted(self):
        df = self._df()
        a = decileplot(df, x="x", y="y", kind="df")
        b = decileplot(df, x="x", y="y", weights="one", kind="df")
        num = a.select_dtypes("number").columns
        np.testing.assert_allclose(a[num].to_numpy(float), b[num].to_numpy(float), equal_nan=True)

    def test_weights_change_the_table(self):
        # SBN-DEC-001: weights used to be validated and then dropped.
        df = self._df()
        a = decileplot(df, x="x", y="y", kind="df")
        c = decileplot(df, x="x", y="y", weights="w", kind="df")
        self.assertFalse(np.allclose(a["cnt_resp_true"], c["cnt_resp_true"]))

    def test_weighted_totals(self):
        df = self._df()
        c = decileplot(df, x="x", y="y", weights="w", kind="df")
        self.assertAlmostEqual(c["cnt_resp_total"].sum(), df["w"].sum())
        self.assertAlmostEqual(c["cnt_resp_true"].sum(), (df["w"] * df["x"]).sum())
        self.assertAlmostEqual(c["cnt_resp_false"].sum(), (df["w"] * (1 - df["x"])).sum())
        self.assertAlmostEqual(c["cum_resp_true_pct"].iloc[-1], 100.0)

    def test_weighted_prob_avg(self):
        p = _DecilePlotter()
        y_true = np.array([1, 0, 1, 0])
        y_score = np.array([0.9, 0.8, 0.2, 0.1])
        agg = p.compute_decile_table(y_true, y_score, 1, sample_weight=np.array([3.0, 1.0, 0.0, 0.0]))
        self.assertAlmostEqual(agg["prob_avg"].iloc[0], (0.9 * 3 + 0.8) / 4)


class TestRandomColumnFollowsTheGroups(_Base):
    """``cnt_resp_rndm_true`` is what a random choice finds in a group of this size.

    It was the number of positives divided by ``n_deciles``: the same for each
    group, although the groups differ in rows or in weight.
    """

    @staticmethod
    def _table(rows, n_deciles=10, weights=None):
        df = pd.DataFrame({"x": np.arange(rows) % 2, "y": np.linspace(0.99, 0.01, rows)})
        if weights is not None:
            df["w"] = np.asarray(weights, dtype=float)
        return decileplot(
            df, x="x", y="y", kind="df", n_deciles=n_deciles,
            weights=None if weights is None else "w",
        )

    def _check(self, dt):
        total, true = dt["cnt_resp_total"], dt["cnt_resp_true"]
        np.testing.assert_allclose(dt["cnt_resp_rndm_true"], total * (true.sum() / total.sum()))
        self.assertAlmostEqual(dt["cnt_resp_rndm_true"].sum(), true.sum())
        np.testing.assert_allclose(dt["cum_resp_rndm_true_pct"], dt["cum_resp_total_pct"])
        np.testing.assert_allclose(dt["decile_wise_lift"], dt["rate_resp"] / dt["overall_rate"])

    def test_it_is_the_share_of_positives_times_the_rows_of_the_group(self):
        for rows in (5, 25, 100):
            for n_deciles in (3, 7, 10):
                with self.subTest(rows=rows, n_deciles=n_deciles):
                    self._check(self._table(rows, n_deciles))

    def test_groups_of_one_size_keep_their_exact_values(self):
        for rows, n_deciles in ((100, 10), (21, 7), (30, 3)):
            with self.subTest(rows=rows, n_deciles=n_deciles):
                dt = self._table(rows, n_deciles)
                self.assertEqual(set(dt["cnt_resp_rndm_true"]), {(rows // 2) / n_deciles})

    def test_with_weights_it_follows_the_weight_of_the_group(self):
        # one row holds most of the weight, and leaves some deciles without a row
        for name, weights in (
            ("whole", [1, 30] + [1] * 10),
            ("fractional", [0.5, 7.25, 0.1] * 4),
        ):
            with self.subTest(weights=name):
                dt = self._table(12, weights=weights)
                self.assertGreater(dt["cnt_resp_total"].nunique(), 1)
                self._check(dt)

    def test_a_group_without_weight_has_no_lift(self):
        # like its rate, which is 0 / 0 too; the other groups are not touched
        dt = self._table(4, weights=[1, 1, 1, 0])
        self.assertEqual(dt["cnt_resp_total"].tolist(), [1, 1, 1, 0])
        np.testing.assert_allclose(dt["cnt_resp_rndm_true"], [1 / 3, 1 / 3, 1 / 3, 0])
        self.assertEqual(dt["decile_wise_lift"].isna().tolist(), [False, False, False, True])
        self.assertEqual(dt["rate_resp"].isna().tolist(), [False, False, False, True])

    def test_no_line_is_above_the_best_possible_model(self):
        # The perfect model had its own groups, with other weights than those of
        # the model, and was divided by the weights of the model's groups.
        rng = np.random.default_rng(0)
        for case in range(60):
            n = int(rng.integers(8, 200))
            y = (rng.random(n) < 0.4).astype(int)
            y[:2] = 0, 1
            w = rng.lognormal(0, 1, n)
            if case % 2:  # one heavy row leaves some deciles without a row
                w[rng.integers(n)] = 5 * w.sum()
            df = pd.DataFrame({"x": y, "y": rng.random(n), "w": w})
            dt = decileplot(df, x="x", y="y", weights="w", kind="df")
            best = 100 / dt["overall_rate"] * (1 + 1e-9)
            with self.subTest(case=case):
                for lift in (
                    "decile_wise_lift", "decile_wise_lift_wiz",
                    "cumulative_lift", "cumulative_lift_wiz",
                ):
                    self.assertTrue((dt[lift] <= best).all(), lift)
                self.assertTrue((dt["rate_resp_wiz"] <= 100 * (1 + 1e-9)).all())
                self.assertAlmostEqual(dt["cum_resp_wiz_true_pct"].iloc[-1], 100)
                self.assertAlmostEqual(dt["cnt_resp_wiz_true"].sum(), (w * y).sum())
                slack = 1e-9 * w.sum()
                self.assertTrue((dt["cum_resp_true"] <= dt["cum_resp_wiz_true"] + slack).all())

    def test_the_perfect_model_fills_the_groups_from_the_top(self):
        dt = self._table(25)  # 12 positives, groups of 3 and 2 rows
        self.assertEqual(dt["cnt_resp_wiz_true"].tolist(), [3, 2, 3, 2, 2, 0, 0, 0, 0, 0])
        self.assertEqual(dt["cnt_resp_wiz_true"].dtype.kind, "i")
        # the heavy row is negative, so the perfect model leaves it for later
        dt = self._table(6, n_deciles=3, weights=[8, 1, 1, 1, 1, 1])
        self.assertEqual(dt["cnt_resp_total"].tolist(), [8, 1, 4])
        self.assertEqual(dt["cnt_resp_wiz_true"].tolist(), [3, 0, 0])

    def test_the_explanation_names_the_size_of_the_group(self):
        self.assertIn("cnt_resp_total", get_feature_infos()["cnt_resp_rndm_true"])


class TestHueOptionsForwarded(_Base):
    def _df(self):
        y_true, y_score = _make_data(n=200, seed=5)
        return pd.DataFrame({"x": y_true, "y": y_score, "g": np.where(np.arange(200) % 2, "a", "b")})

    def test_palette_dict_used(self):
        # SBN-DEC-002: palette/hue_order/hue_norm were not passed to map_hue.
        fig, ax = plt.subplots()
        decileplot(self._df(), x="x", y="y", hue="g", kind="cumulative_lift",
                   palette={"a": "red", "b": "blue"}, ax=ax)
        colors = {matplotlib.colors.to_hex(l.get_color()) for l in ax.lines}
        self.assertTrue({"#ff0000", "#0000ff"} <= colors, colors)

    def test_hue_order_used(self):
        df = self._df()  # first-seen order is ["b", "a"]
        default = decileplot(df, x="x", y="y", hue="g", kind="df")
        self.assertEqual(list(dict.fromkeys(default["hue"])), ["b", "a"])
        out = decileplot(df, x="x", y="y", hue="g", hue_order=["a", "b"], kind="df")
        self.assertEqual(list(dict.fromkeys(out["hue"])), ["a", "b"])


class TestGroupLegend(_Base):
    CITIES = ("Ankara", "Berlin", "Cairo")
    RANDOM = "Random Baseline (Lift=1)"
    DIAGONAL = "Random Baseline (Responders=diagonal)"
    PERFECT = "Wizard Baseline (perfect model)"
    # kind: (column with the score, text before the score, lines of comparison)
    KINDS = {
        "cumulative_lift": ("cumulative_lift", "lift @ k = 1", [RANDOM, PERFECT]),
        "decile_wise_lift": ("decile_wise_lift", "lift k-th = 1", [RANDOM, PERFECT]),
        "cumulative_gain": ("cum_resp_true_pct", "gain @ k = 1", [DIAGONAL, PERFECT]),
        "cumulative_response": (
            "cum_resp_true_pct",
            "responders @ k = 10.0",
            [DIAGONAL, "Wizard Baseline (Perfect Model)"],
        ),
    }

    def _df(self, groups=CITIES, n=200):
        rng = np.random.default_rng(1)
        score = rng.random(n * len(groups))
        return pd.DataFrame({
            "x": (rng.random(len(score)) < score).astype(int),
            "y": score,
            "g": np.repeat(np.asarray(groups), n),
        })

    def _draw(self, df, kind, **kwargs):
        _, ax = plt.subplots()
        kwargs.setdefault("fmt", ".4g")
        kwargs.setdefault("verbose", False)
        return decileplot(df, x="x", y="y", kind=kind, ax=ax, **kwargs)

    def _entries(self, ax):
        legend = ax.get_legend()
        handles = getattr(legend, "legend_handles", None) or legend.legendHandles
        return [
            (text.get_text(), matplotlib.colors.to_hex(handle.get_color()))
            for text, handle in zip(legend.get_texts(), handles)
        ]

    def _texts(self, ax):
        return [text for text, _ in self._entries(ax)]

    def test_every_group_is_named_beside_its_color(self):
        df = self._df()
        table = decileplot(df, x="x", y="y", hue="g", kind="df", verbose=False)
        first = table[table["decile"] == 1].set_index("hue")
        colors = ["#ff0000", "#008000", "#0000ff"]
        for kind, (column, score, lines) in self.KINDS.items():
            with self.subTest(kind=kind):
                ax = self._draw(
                    df, kind, hue="g", palette=dict(zip(self.CITIES, colors))
                )
                entries = self._entries(ax)
                self.assertEqual(
                    entries[:3],
                    [
                        (f"{city}, {score}, score = {first[column][city]:.4g}", color)
                        for city, color in zip(self.CITIES, colors)
                    ],
                )
                self.assertEqual([text for text, _ in entries[3:]], lines)
                self.assertEqual(ax.get_legend().get_title().get_text(), "g")

    def test_ks_names_the_groups_and_each_other_line_once(self):
        df = self._df()
        table = decileplot(df, x="x", y="y", hue="g", kind="df", verbose=False)
        expected = []
        for city in self.CITIES:
            sub = table[table["hue"] == city]
            best = sub.loc[sub["KS"].idxmax()]
            expected.append(
                f"{city}, KS k-th = {int(best['decile'])}, score = {best['KS']:.4g}"
            )
        ax = self._draw(df, "ks_statistic", hue="g")
        self.assertEqual(
            self._texts(ax),
            [*expected, "KS (Discriminative Power)", "Non-Responders"],
        )

    def test_a_line_that_differs_is_named_for_each_group(self):
        df = self._df()
        ax = self._draw(df, "decile_wise_gain", hue="g")
        rates = 100 * df.groupby("g")["x"].mean()
        self.assertEqual(rates.nunique(), 3)
        self.assertEqual(
            self._texts(ax)[3:],
            [
                *(
                    f"{city}, Random Baseline "
                    f"(Response={rates[city]:.4g}% (overall avg))"
                    for city in self.CITIES
                ),
                self.PERFECT,
            ],
        )

    def test_a_line_that_is_the_same_is_named_once(self):
        one = self._df(groups=("Ankara",))
        df = pd.concat([one, one.assign(g="Berlin")], ignore_index=True)
        ax = self._draw(df, "decile_wise_gain", hue="g")
        rate = 100 * one["x"].mean()
        self.assertEqual(
            self._texts(ax)[2:],
            [f"Random Baseline (Response={rate:.4g}% (overall avg))", self.PERFECT],
        )

    def _names(self, ax, n=3):
        return [text.split(",")[0] for text in self._texts(ax)[:n]]

    def test_groups_are_named_in_the_order_of_hue_order(self):
        order = ["Cairo", "Ankara", "Berlin"]
        ax = self._draw(self._df(), "cumulative_lift", hue="g", hue_order=order)
        self.assertEqual(self._names(ax), order)

    def test_numbers_as_groups(self):
        # seaborn sorts groups that are numbers.
        ax = self._draw(self._df(groups=(3, 1, 2)), "cumulative_lift", hue="g")
        self.assertEqual(self._names(ax), ["1", "2", "3"])

    def test_a_group_with_fewer_rows_than_deciles_is_named(self):
        small = pd.DataFrame({"x": [1, 0, 1], "y": [0.9, 0.5, 0.2], "g": "Berlin"})
        df = pd.concat([self._df(groups=("Ankara",)), small], ignore_index=True)
        texts = self._texts(self._draw(df, "cumulative_lift", hue="g"))
        self.assertEqual(texts[1], "Berlin, lift @ k = 1, score = 1.5")
        self.assertEqual(texts[2:], [self.RANDOM, self.PERFECT])

    def test_no_legend_when_it_is_not_wanted(self):
        for kind in (*self.KINDS, "decile_wise_gain", "ks_statistic"):
            with self.subTest(kind=kind):
                ax = self._draw(self._df(), kind, hue="g", legend=False)
                self.assertIsNone(ax.get_legend())

    def test_report_names_the_group_in_every_panel(self):
        figure, ax = plt.subplots()
        with mock.patch("sys.stdout", io.StringIO()):
            decileplot(
                self._df(), x="x", y="y", hue="g", kind="report", ax=ax, verbose=False
            )
        self.assertEqual(len(figure.axes), 4)
        for panel in figure.axes:
            with self.subTest(panel=panel.get_title()):
                # The panels hold only the last group: each group clears the figure.
                named = [t for t in self._texts(panel) if t.startswith(self.CITIES)]
                self.assertEqual([t.split(",")[0] for t in named], ["Cairo"])

    def test_report_has_its_legends_before_the_layout(self):
        seen = []

        def layout(figure):
            seen.append([panel.get_legend() is not None for panel in figure.axes])

        with mock.patch.object(
            matplotlib.figure.Figure, "tight_layout", layout
        ), mock.patch("sys.stdout", io.StringIO()):
            decileplot(self._df(), x="x", y="y", kind="report", verbose=False)
        self.assertEqual(seen, [[True] * 4])

    def test_without_groups_the_legend_stays_as_it_was(self):
        df = self._df()
        table = decileplot(df, x="x", y="y", kind="df", verbose=False)
        for kind, (column, score, lines) in self.KINDS.items():
            with self.subTest(kind=kind):
                model = (
                    "Model (Improvement Factor)"
                    if kind == "decile_wise_lift"
                    else "Model (Empirical Discriminative Power)"
                )
                self.assertEqual(
                    self._texts(self._draw(df, kind)),
                    [f"{score}, score = {table[column][0]:.4g}", model, *lines],
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
