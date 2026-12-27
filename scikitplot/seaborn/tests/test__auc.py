# scikitplot/seaborn/tests/test__auc.py

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Test suite for scikitplot.seaborn._auc (aucplot / _AucPlotter).

Coverage
--------
- _prepare_subset : type coercion, NaN drops, weight validation,
  scores of any range, two classes.
- _validate_curve_inputs : static validator invariants.
- _compute_pr : AP in [0,1], recall starts at 0, sample_weight path.
- _compute_roc : AUC in [0,1], fpr starts at 0, error message says "ROC" (Bug #2).
- _plot_pr : drawstyle default and override (Bug #3).
- aucplot public API : kind normalisation, returns Axes, hue, legend, labels.
- aucplot legend with hue : every group is named once, beside its own color.
- aucplot scores : any finite number gives the curve of scikit-learn; text and
  dates are refused.
"""

from __future__ import annotations

import io
import sys
import unittest
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .._auc import _AucPlotter, aucplot


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_binary(n=200, seed=42):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 2, size=n).astype(int)
    y_score = np.clip(y_true * 0.6 + rng.uniform(0, 0.4, size=n), 0.0, 1.0)
    return y_true, y_score.astype(float)


def _make_df(n=200, seed=42):
    y_true, y_score = _make_binary(n, seed)
    return pd.DataFrame({"x": y_true, "y": y_score})


# ---------------------------------------------------------------------------
# Base: auto close figures
# ---------------------------------------------------------------------------

class _Base(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def _p(self):
        return _AucPlotter()

    def _sub(self, x, y, weights=None):
        d = {"x": x, "y": y}
        if weights is not None:
            d["weights"] = weights
        return pd.DataFrame(d)


# ===========================================================================
# 1. _prepare_subset
# ===========================================================================

class TestPrepareSubset(_Base):

    def test_returns_ndarray_and_none_weights(self):
        y_true, y_score, w = self._p()._prepare_subset(
            self._sub([0, 1, 0, 1], [0.1, 0.9, 0.3, 0.7])
        )
        self.assertIsInstance(y_true, np.ndarray)
        self.assertIsInstance(y_score, np.ndarray)
        self.assertIsNone(w)

    def test_y_true_dtype_int(self):
        y_true, _, _ = self._p()._prepare_subset(self._sub([0.0, 1.0], [0.2, 0.8]))
        self.assertTrue(np.issubdtype(y_true.dtype, np.integer))

    def test_y_score_dtype_float(self):
        _, y_score, _ = self._p()._prepare_subset(self._sub([0, 1], [0, 1]))
        self.assertTrue(np.issubdtype(y_score.dtype, np.floating))

    def test_empty_after_dropna_returns_none_triple(self):
        sub = pd.DataFrame({"x": [np.nan], "y": [np.nan]})
        self.assertEqual(self._p()._prepare_subset(sub), (None, None, None))

    def test_nan_rows_dropped(self):
        sub = self._sub([0, np.nan, 1], [0.1, 0.5, 0.9])
        y_true, y_score, _ = self._p()._prepare_subset(sub)
        self.assertEqual(len(y_true), 2)
        self.assertEqual(len(y_score), 2)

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

    def test_y_score_above_1_is_kept(self):
        _, y_score, _ = self._p()._prepare_subset(self._sub([0, 1], [0.5, 1.5]))
        np.testing.assert_array_equal(y_score, [0.5, 1.5])

    def test_y_score_below_0_is_kept(self):
        _, y_score, _ = self._p()._prepare_subset(self._sub([0, 1], [-0.1, 0.8]))
        np.testing.assert_array_equal(y_score, [-0.1, 0.8])

    def test_infinite_y_score_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self._p()._prepare_subset(self._sub([0, 1], [0.1, np.inf]))
        self.assertIn("y contains NaN or infinite", str(ctx.exception))

    def test_infinite_label_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self._p()._prepare_subset(self._sub([-np.inf, 0], [0.1, 0.9]))
        self.assertIn("x contains NaN or infinite", str(ctx.exception))

    def test_other_than_two_classes_raises(self):
        for x in ([1, 1, 1], [0, 1, 2], [0.2, 0.7, 1.0]):
            with self.subTest(x=x), self.assertRaises(ValueError) as ctx:
                self._p()._prepare_subset(self._sub(x, [0.1, 0.5, 0.9]))
            self.assertIn("two classes", str(ctx.exception))


# ===========================================================================
# 2. _validate_curve_inputs (static)
# ===========================================================================

class TestValidateCurveInputs(_Base):

    def test_valid_inputs_pass(self):
        yt, ys, sw = _AucPlotter._validate_curve_inputs(
            np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.3, 0.7]), None
        )
        self.assertEqual(yt.shape, (4,))
        self.assertEqual(ys.shape, (4,))
        self.assertIsNone(sw)

    def test_non_binary_y_true_raises(self):
        with self.assertRaises(ValueError) as ctx:
            _AucPlotter._validate_curve_inputs(
                np.array([0, 1, 2]), np.array([0.1, 0.5, 0.9]), None
            )
        self.assertIn("binary", str(ctx.exception))

    def test_negative_sample_weight_raises(self):
        with self.assertRaises(ValueError) as ctx:
            _AucPlotter._validate_curve_inputs(
                np.array([0, 1]), np.array([0.2, 0.8]), np.array([-1.0, 1.0])
            )
        self.assertIn("non-negative", str(ctx.exception))

    def test_length_mismatch_raises(self):
        with self.assertRaises(Exception):
            _AucPlotter._validate_curve_inputs(
                np.array([0, 1, 0]), np.array([0.2, 0.8]), None
            )


# ===========================================================================
# 3. _compute_pr
# ===========================================================================

class TestComputePR(_Base):

    def test_returns_three_items(self):
        y_true, y_score = _make_binary()
        recall, precision, ap = _AucPlotter._compute_pr(y_true, y_score, None)
        self.assertIsNotNone(recall)
        self.assertIsNotNone(precision)
        self.assertIsInstance(ap, float)

    def test_ap_in_unit_interval(self):
        y_true, y_score = _make_binary()
        _, _, ap = _AucPlotter._compute_pr(y_true, y_score, None)
        self.assertGreaterEqual(ap, 0.0)
        self.assertLessEqual(ap, 1.0)

    def test_recall_anchor_at_zero(self):
        # sklearn.precision_recall_curve appends the (recall=0, precision=1)
        # anchor as the LAST element (index -1), not the first.
        # See sklearn docs: "The last precision and recall values are 1. and 0."
        y_true, y_score = _make_binary()
        recall, precision, _ = _AucPlotter._compute_pr(y_true, y_score, None)
        self.assertAlmostEqual(float(recall[-1]), 0.0, places=9)
        self.assertAlmostEqual(float(precision[-1]), 1.0, places=9)

    def test_with_sample_weight(self):
        y_true, y_score = _make_binary(100)
        recall, precision, ap = _AucPlotter._compute_pr(y_true, y_score, np.ones(100))
        self.assertGreater(ap, 0.0)

    def test_degenerate_score_returns_three_items(self):
        result = _AucPlotter._compute_pr(
            np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5]), None
        )
        self.assertEqual(len(result), 3)


# ===========================================================================
# 4. _compute_roc  — Bug #2: warning must say "ROC" not "PR"
# ===========================================================================

class TestComputeROC(_Base):

    def test_returns_three_items(self):
        y_true, y_score = _make_binary()
        fpr, tpr, roc_auc = _AucPlotter._compute_roc(y_true, y_score, None)
        self.assertIsNotNone(fpr)
        self.assertIsNotNone(tpr)
        self.assertIsInstance(roc_auc, float)

    def test_auc_in_unit_interval(self):
        y_true, y_score = _make_binary()
        _, _, roc_auc = _AucPlotter._compute_roc(y_true, y_score, None)
        self.assertGreaterEqual(roc_auc, 0.0)
        self.assertLessEqual(roc_auc, 1.0)

    def test_fpr_starts_at_zero(self):
        y_true, y_score = _make_binary()
        fpr, _, _ = _AucPlotter._compute_roc(y_true, y_score, None)
        self.assertAlmostEqual(float(fpr[0]), 0.0, places=9)

    def test_with_sample_weight(self):
        y_true, y_score = _make_binary(100)
        fpr, tpr, roc_auc = _AucPlotter._compute_roc(y_true, y_score, np.ones(100))
        self.assertGreater(roc_auc, 0.0)

    def test_warning_message_says_roc_not_pr_curve(self):
        """Bug #2: _compute_roc warning must say 'ROC', never 'PR curve'."""
        # Force a failure: all-NaN scores cause sklearn to raise.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _AucPlotter._compute_roc(
                np.array([0, 1]), np.array([np.nan, np.nan]), None
            )
        if caught:
            for w in caught:
                msg = str(w.message)
                self.assertNotIn(
                    "PR curve", msg,
                    f"_compute_roc warning incorrectly mentions 'PR curve': {msg!r}"
                )
            self.assertTrue(
                any("ROC" in str(w.message) for w in caught),
                f"Expected 'ROC' in warning; got: {[str(w.message) for w in caught]}"
            )


# ===========================================================================
# 5. drawstyle — Bug #3
# ===========================================================================

class TestDrawstyle(_Base):

    def test_pr_default_drawstyle_is_steps_post(self):
        """Default drawstyle on PR curve must be 'steps-post'."""
        fig, ax = plt.subplots()
        y_true, y_score = _make_binary(100)
        p = self._p()
        p._plot_pr(
            y_true=y_true, y_score=y_score, sample_weight=None,
            classes=np.array([0, 1]), label_base="M", legend=False,
            ax=ax, fmt=".4g", digits=4, baseline=False,
        )
        lines = ax.get_lines()
        self.assertGreater(len(lines), 0)
        self.assertEqual(
            lines[0].get_drawstyle(), "steps-post",
            f"Expected 'steps-post', got '{lines[0].get_drawstyle()}'"
        )

    def test_pr_drawstyle_overridable(self):
        """Bug #3: caller must be able to override drawstyle to 'default'."""
        fig, ax = plt.subplots()
        y_true, y_score = _make_binary(100)
        p = self._p()
        p._plot_pr(
            y_true=y_true, y_score=y_score, sample_weight=None,
            classes=np.array([0, 1]), label_base="M", legend=False,
            ax=ax, fmt=".4g", digits=4, baseline=False,
            drawstyle="default",
        )
        lines = ax.get_lines()
        self.assertGreater(len(lines), 0)
        self.assertEqual(
            lines[0].get_drawstyle(), "default",
            f"drawstyle override failed; got '{lines[0].get_drawstyle()}'"
        )


# ===========================================================================
# 6. aucplot public API
# ===========================================================================

class TestAucplot(_Base):

    def test_returns_axes_roc(self):
        ax = aucplot(_make_df(), x="x", y="y", kind="roc")
        self.assertIsInstance(ax, plt.Axes)

    def test_returns_axes_pr(self):
        ax = aucplot(_make_df(), x="x", y="y", kind="pr")
        self.assertIsInstance(ax, plt.Axes)

    def test_kind_none_defaults_to_roc(self):
        fig, ax = plt.subplots()
        result = aucplot(_make_df(), x="x", y="y", ax=ax)
        self.assertIs(result, ax)

    def test_kind_uppercase_accepted(self):
        ax = aucplot(_make_df(), x="x", y="y", kind="ROC")
        self.assertIsInstance(ax, plt.Axes)

    def test_invalid_kind_raises(self):
        with self.assertRaises(Exception):
            aucplot(_make_df(), x="x", y="y", kind="bad_kind")

    def test_no_xy_returns_ax_immediately_no_lines(self):
        fig, ax = plt.subplots()
        result = aucplot(ax=ax)
        self.assertIs(result, ax)
        self.assertEqual(len(ax.get_lines()), 0)

    def test_accepts_numpy_arrays(self):
        y_true, y_score = _make_binary()
        ax = aucplot(x=y_true, y=y_score, kind="roc")
        self.assertIsInstance(ax, plt.Axes)

    def test_accepts_pandas_series(self):
        y_true, y_score = _make_binary(100)
        ax = aucplot(x=pd.Series(y_true), y=pd.Series(y_score), kind="pr")
        self.assertIsInstance(ax, plt.Axes)

    def test_roc_xlabel_contains_fpr(self):
        ax = aucplot(_make_df(), x="x", y="y", kind="roc")
        self.assertIn("False Positive Rate", ax.get_xlabel())

    def test_roc_ylabel_contains_tpr(self):
        ax = aucplot(_make_df(), x="x", y="y", kind="roc")
        self.assertIn("True Positive Rate", ax.get_ylabel())

    def test_pr_xlabel_contains_recall(self):
        ax = aucplot(_make_df(), x="x", y="y", kind="pr")
        self.assertIn("Recall", ax.get_xlabel())

    def test_pr_ylabel_contains_precision(self):
        ax = aucplot(_make_df(), x="x", y="y", kind="pr")
        self.assertIn("Precision", ax.get_ylabel())

    def test_hue_produces_multiple_lines(self):
        rng = np.random.default_rng(0)
        n = 100
        df = pd.DataFrame({
            "x": rng.integers(0, 2, n),
            "y": np.clip(rng.uniform(0, 1, n), 0, 1),
            "model": ["A"] * (n // 2) + ["B"] * (n // 2),
        })
        ax = aucplot(df, x="x", y="y", hue="model", kind="roc")
        self.assertGreaterEqual(len(ax.get_lines()), 2)

    def test_legend_false_no_legend(self):
        ax = aucplot(_make_df(), x="x", y="y", kind="roc", legend=False)
        self.assertIsNone(ax.get_legend())

    def test_ax_param_respected(self):
        fig, ax = plt.subplots()
        result = aucplot(_make_df(), x="x", y="y", kind="roc", ax=ax)
        self.assertIs(result, ax)

    def test_fill_true_does_not_crash(self):
        ax = aucplot(_make_df(), x="x", y="y", kind="pr", fill=True)
        self.assertIsInstance(ax, plt.Axes)

    def test_auc_in_legend_text_roc(self):
        ax = aucplot(_make_df(), x="x", y="y", kind="roc", legend=True)
        legend = ax.get_legend()
        if legend is not None:
            text = " ".join(t.get_text() for t in legend.get_texts())
            self.assertIn("AUC", text)

    def test_auc_in_legend_text_pr(self):
        ax = aucplot(_make_df(), x="x", y="y", kind="pr", legend=True)
        legend = ax.get_legend()
        if legend is not None:
            text = " ".join(t.get_text() for t in legend.get_texts())
            self.assertIn("AUC", text)

    def test_all_positive_no_crash(self):
        df = pd.DataFrame({"x": [1] * 50, "y": np.linspace(0.1, 0.9, 50)})
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            ax = aucplot(df, x="x", y="y", kind="roc")
        self.assertIsInstance(ax, plt.Axes)

    def test_minimum_two_samples(self):
        df = pd.DataFrame({"x": [0, 1], "y": [0.2, 0.8]})
        ax = aucplot(df, x="x", y="y", kind="roc")
        self.assertIsInstance(ax, plt.Axes)


# ===========================================================================
# 7. Scores: any finite number, read from what is drawn
# ===========================================================================

class TestScores(_Base):
    """ROC and precision-recall need the order of the scores, not probabilities."""

    KINDS = ("roc", "pr")

    @classmethod
    def setUpClass(cls):
        X, cls.y = make_classification(300, flip_y=0.2, random_state=0)
        model = LogisticRegression().fit(X, cls.y)
        cls.score = model.decision_function(X)
        cls.proba = model.predict_proba(X)[:, 1]
        assert cls.score.min() < 0 and cls.score.max() > 1

    def _draw(self, x, y, kind, **kws):
        """Return the curves without the dashed line, and the warnings."""
        _, ax = plt.subplots()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            aucplot(pd.DataFrame({"x": x, "y": y}), x="x", y="y", kind=kind, ax=ax, **kws)
        curves = [line for line in ax.get_lines() if line.get_linestyle() == "-"]
        return curves, [str(w.message) for w in caught]

    def _assert_curve(self, line, x, y, kind):
        """The drawn line and its area are those of scikit-learn."""
        if kind == "roc":
            horizontal, vertical, _ = roc_curve(x, y)
            area = roc_auc_score(x, y)
        else:
            vertical, horizontal, _ = precision_recall_curve(x, y)
            area = average_precision_score(x, y)
        np.testing.assert_allclose(line.get_xdata(), horizontal)
        np.testing.assert_allclose(line.get_ydata(), vertical)
        self.assertIn(f"(AUC={area:.4g})", line.get_label())

    def _assert_drawn(self, y, x=None, expected=None, **kws):
        x = self.y if x is None else x
        for kind in self.KINDS:
            with self.subTest(kind=kind):
                curves, messages = self._draw(x, y, kind, **kws)
                self.assertEqual(messages, [])
                self.assertEqual(len(curves), 1)
                self._assert_curve(curves[0], x, y if expected is None else expected, kind)

    def _assert_refused(self, x, y, reason):
        for kind in self.KINDS:
            with self.subTest(kind=kind):
                curves, messages = self._draw(x, y, kind)
                self.assertEqual(curves, [])
                self.assertEqual(len(messages), 1)
                self.assertIn(reason, messages[0])
                self.assertNotIn("allow_probs", messages[0])

    def test_decision_function(self):
        self._assert_drawn(self.score)

    def test_probabilities(self):
        self._assert_drawn(self.proba)

    def test_all_negative(self):
        self._assert_drawn(self.score - 100)

    def test_one_value_for_all_rows(self):
        self._assert_drawn(np.full(len(self.y), 7.0))

    def test_whole_numbers(self):
        self._assert_drawn(np.round(self.score * 3).astype(int))

    def test_numbers_of_a_categorical_column(self):
        rounded = np.round(self.score)
        self._assert_drawn(pd.Categorical(rounded), expected=rounded)

    def test_groups_with_different_ranges(self):
        group = np.repeat(["a", "b"], [150, 150])
        y = np.where(group == "a", self.proba, self.score * 1000)
        for kind in self.KINDS:
            with self.subTest(kind=kind):
                curves, messages = self._draw(self.y, y, kind, hue=group)
                self.assertEqual(messages, [])
                self.assertEqual(len(curves), 2)
                for line, name in zip(curves, "ab"):
                    rows = group == name
                    self._assert_curve(line, self.y[rows], y[rows], kind)

    def test_scale_of_the_axis_does_not_change_the_scores(self):
        self._assert_drawn(self.score, log_scale=(False, True))

    def test_rows_without_a_finite_score_are_left_out(self):
        for missing in (np.nan, np.inf, -np.inf):
            y = self.score.copy()
            y[[3, 50]] = missing
            rows = np.isfinite(y)
            for kind in self.KINDS:
                with self.subTest(missing=missing, kind=kind):
                    curves, messages = self._draw(self.y, y, kind)
                    self.assertEqual(messages, [])
                    self._assert_curve(curves[0], self.y[rows], y[rows], kind)

    def test_missing_values_of_an_object_column(self):
        y = pd.Series(self.score).astype(object)
        y[3], y[50] = None, pd.NA
        rows = y.notna().to_numpy()
        for kind in self.KINDS:
            with self.subTest(kind=kind):
                curves, messages = self._draw(self.y, y, kind)
                self.assertEqual(messages, [])
                self._assert_curve(curves[0], self.y[rows], self.score[rows], kind)

    def test_text_is_refused(self):
        words = np.array(["cat", "dog", "owl"])
        for y in (
            words[self.y],
            words[np.arange(len(self.y)) % 3],
            pd.Categorical(words[self.y]),
            [f"{value:.3f}" for value in self.proba],
        ):
            self._assert_refused(self.y, y, "y must hold scores (numbers)")

    def test_dates_are_refused(self):
        days = pd.date_range("2020-01-01", periods=len(self.y))
        self._assert_refused(self.y, days, "y must hold scores (numbers)")

    def test_labels_and_scores_swapped(self):
        # The highest probability is 1: cut to integers, only 0 and 1 are left.
        proba = self.proba / self.proba.max()
        for x in (self.score, proba):
            self._assert_refused(x, self.y, "x must hold two classes")


# ===========================================================================
# 8. Legend with groups, read from what is drawn
# ===========================================================================

class TestGroupLegend(_Base):
    CITIES = ("Ankara", "Berlin", "Cairo")

    def _df(self, groups=CITIES, n=80):
        rng = np.random.default_rng(1)
        score = rng.random(n * len(groups))
        return pd.DataFrame({
            "x": (rng.random(len(score)) < score).astype(int),
            "y": score,
            "g": np.repeat(np.asarray(groups), n),
        })

    def _entries(self, ax):
        legend = ax.get_legend()
        handles = getattr(legend, "legend_handles", None) or legend.legendHandles
        return [
            (text.get_text(), matplotlib.colors.to_hex(handle.get_color()))
            for text, handle in zip(legend.get_texts(), handles)
        ]

    def _expected(self, df, groups, kind, colors):
        metric = {"roc": roc_auc_score, "pr": average_precision_score}[kind]
        expected = []
        for group, color in zip(groups, colors):
            sub = df[df["g"] == group]
            area = metric(sub["x"], sub["y"])
            expected.append((f"{group}  {kind.upper()} (AUC={area:.4g})", color))
        return expected

    def test_every_group_is_named_beside_its_color(self):
        df = self._df()
        for kind in ("roc", "pr"):
            with self.subTest(kind=kind):
                _, ax = plt.subplots()
                aucplot(df, x="x", y="y", hue="g", kind=kind, ax=ax)
                # Each group draws its curve, then the line of comparison.
                colors = [
                    matplotlib.colors.to_hex(line.get_color())
                    for line in ax.get_lines()[::2]
                ]
                self.assertEqual(len(set(colors)), 3)
                self.assertEqual(
                    self._entries(ax), self._expected(df, self.CITIES, kind, colors)
                )
                self.assertEqual(ax.get_legend().get_title().get_text(), "g")

    def test_filled_curves(self):
        df = self._df()
        colors = ["#ff0000", "#008000", "#0000ff"]
        ax = aucplot(
            df, x="x", y="y", hue="g", kind="pr", fill=True,
            palette=dict(zip(self.CITIES, colors)),
        )
        self.assertEqual(
            self._entries(ax), self._expected(df, self.CITIES, "pr", colors)
        )

    def test_hue_order_and_numbers_as_groups(self):
        df = self._df(groups=(1, 2, 3))
        colors = ["#ff0000", "#008000", "#0000ff"]
        ax = aucplot(
            df, x="x", y="y", hue="g", kind="roc",
            hue_order=[3, 1, 2], palette=dict(zip((3, 1, 2), colors)),
        )
        self.assertEqual(
            self._entries(ax), self._expected(df, (3, 1, 2), "roc", colors)
        )

    def test_a_group_that_is_not_drawn_is_not_named(self):
        df = self._df()
        df.loc[df["g"] == "Berlin", "x"] = 1
        with self.assertWarnsRegex(UserWarning, "Berlin"):
            ax = aucplot(df, x="x", y="y", hue="g", kind="roc")
        texts = [text for text, _ in self._entries(ax)]
        self.assertEqual([text.split()[0] for text in texts], ["Ankara", "Cairo"])

    def test_no_legend_when_it_is_not_wanted(self):
        ax = aucplot(self._df(), x="x", y="y", hue="g", kind="roc", legend=False)
        self.assertIsNone(ax.get_legend())

    def test_without_groups_there_is_one_entry(self):
        df = self._df()
        ax = aucplot(df, x="x", y="y", kind="roc")
        area = roc_auc_score(df["x"], df["y"])
        self.assertEqual(
            [text for text, _ in self._entries(ax)], [f"ROC (AUC={area:.4g})"]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
