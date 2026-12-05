# scikitplot/seaborn/tests/test__model.py

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Test suite for scikitplot.seaborn._model (modelplot / _ModelPlotter).

Coverage
--------
- Source-level AST checks: no bare except, no ``assert statsmodels``, no
  optional statsmodels import.
- _ModelPlotter extraction: types, names, fitted/attribute/value checks.
- _ModelPlotter spread across ensemble members.
- _ModelPlotter.plot: bars, order, labels, error bars, top_n.
- modelplot: kind handling, required estimator, rejected data variables,
  ax handling, top_n validation (SBN-MODEL-001).
"""

from __future__ import annotations

import ast
import inspect
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .. import _model as _model_module
from .._model import _ModelPlotter, modelplot

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_xy(n=120, n_features=4, seed=0, frame=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    if frame:
        X = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_features)])
    return X, y


def _forest(**kw):
    X, y = _make_xy()
    return RandomForestClassifier(n_estimators=10, random_state=0, **kw).fit(X, y)


class _Fixed:
    """Minimal fitted 'estimator' with preset importances."""

    def __init__(self, values):
        self.feature_importances_ = np.asarray(values)
        self.n_features_in_ = len(self.feature_importances_)

    def fit(self, X, y=None):
        return self


class _Base(unittest.TestCase):
    def tearDown(self):
        plt.close("all")


# ===========================================================================
# 1. Source-level AST checks
# ===========================================================================


class TestSourceLevel(_Base):
    def setUp(self):
        self._src = inspect.getsource(_model_module)
        self._tree = ast.parse(self._src)

    def test_no_bare_except(self):
        """No bare ``except:`` anywhere in the module."""
        for node in ast.walk(self._tree):
            if isinstance(node, ast.ExceptHandler):
                self.assertIsNotNone(node.type, "Bare `except:` found in _model.py")

    def test_no_assert_statsmodels(self):
        """``assert statsmodels`` must not appear (disabled under python -O)."""
        for node in ast.walk(self._tree):
            if isinstance(node, ast.Assert):
                if isinstance(node.test, ast.Name) and node.test.id == "statsmodels":
                    self.fail("`assert statsmodels` found in _model.py")

    def test_no_optional_statsmodels_import(self):
        """The module needs no statsmodels; it must not import it at all."""
        for node in ast.walk(self._tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            self.assertFalse(any(n.split(".")[0] == "statsmodels" for n in names))


# ===========================================================================
# 2. _ModelPlotter extraction
# ===========================================================================


class TestExtraction(_Base):
    def test_correct_types(self):
        p = _ModelPlotter(_forest())
        self.assertIsInstance(p.importances, np.ndarray)
        self.assertEqual(p.importances.dtype, float)
        self.assertEqual(p.names.shape, p.importances.shape)

    def test_names_from_feature_names_in(self):
        self.assertEqual(list(_ModelPlotter(_forest()).names), ["f0", "f1", "f2", "f3"])

    def test_default_names_without_feature_names(self):
        X, y = _make_xy(frame=False)
        est = DecisionTreeClassifier(random_state=0).fit(X, y)
        self.assertEqual(list(_ModelPlotter(est).names), ["x0", "x1", "x2", "x3"])

    def test_unfitted_raises_not_fitted(self):
        with self.assertRaises(NotFittedError):
            _ModelPlotter(RandomForestClassifier())

    def test_missing_attribute_raises_type_error(self):
        X, y = _make_xy()
        with self.assertRaisesRegex(TypeError, "has no feature_importances_"):
            _ModelPlotter(LogisticRegression().fit(X, y))

    def test_pipeline_hint(self):
        X, y = _make_xy()
        pipe = make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=0)).fit(X, y)
        with self.assertRaisesRegex(TypeError, r"pipeline\[-1\]"):
            _ModelPlotter(pipe)
        self.assertEqual(_ModelPlotter(pipe[-1]).importances.size, 4)

    def test_non_finite_raises(self):
        with self.assertRaisesRegex(ValueError, "NaN or infinite"):
            _ModelPlotter(_Fixed([0.5, np.nan]))

    def test_empty_raises(self):
        with self.assertRaisesRegex(ValueError, "non-empty 1-D"):
            _ModelPlotter(_Fixed([]))


# ===========================================================================
# 3. Spread across ensemble members
# ===========================================================================


class TestSpread(_Base):
    def test_forest_spread_matches_members(self):
        est = _forest()
        expected = np.std([t.feature_importances_ for t in est.estimators_], axis=0)
        np.testing.assert_allclose(_ModelPlotter(est).spread, expected)

    def test_single_model_has_no_spread(self):
        X, y = _make_xy()
        self.assertIsNone(_ModelPlotter(DecisionTreeClassifier(random_state=0).fit(X, y)).spread)

    def test_gradient_boosting_2d_members(self):
        X, y = _make_xy()
        est = GradientBoostingClassifier(n_estimators=5, random_state=0).fit(X, y)
        self.assertEqual(_ModelPlotter(est).spread.shape, (4,))

    def test_members_on_feature_subsets_give_no_spread(self):
        # e.g. bagging with max_features: member importances cover subsets
        est = _Fixed([0.5, 0.3, 0.2])
        est.estimators_ = [_Fixed([0.6, 0.4]), _Fixed([0.5, 0.5])]
        self.assertIsNone(_ModelPlotter(est).spread)

    def test_ensemble_without_importances_rejected(self):
        X, y = _make_xy()
        est = BaggingClassifier(DecisionTreeClassifier(), n_estimators=3, random_state=0).fit(X, y)
        with self.assertRaisesRegex(TypeError, "BaggingClassifier has no feature_importances_"):
            _ModelPlotter(est)

    def test_duck_typed_model_accepted(self):
        class Plain:  # not a scikit-learn estimator, no fit()
            feature_importances_ = np.array([0.2, 0.8])

        self.assertEqual(list(_ModelPlotter(Plain()).names), ["x0", "x1"])

    def test_single_member_gives_no_spread(self):
        X, y = _make_xy()
        est = RandomForestClassifier(n_estimators=1, random_state=0).fit(X, y)
        self.assertIsNone(_ModelPlotter(est).spread)


# ===========================================================================
# 4. Drawing
# ===========================================================================


class TestPlotOutput(_Base):
    def _draw(self, est, **kw):
        fig, ax = plt.subplots()
        bars = _ModelPlotter(est).plot(ax, **kw)
        return ax, bars

    def test_one_bar_per_feature(self):
        ax, bars = self._draw(_Fixed([0.1, 0.6, 0.3]))
        self.assertEqual(len(bars), 3)

    def test_largest_first_and_labelled(self):
        ax, bars = self._draw(_Fixed([0.1, 0.6, 0.3]))
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["x1", "x2", "x0"])
        self.assertEqual([b.get_width() for b in bars], [0.6, 0.3, 0.1])
        self.assertTrue(ax.yaxis_inverted())

    def test_ties_keep_input_order(self):
        ax, _ = self._draw(_Fixed([0.25, 0.25, 0.5]))
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["x2", "x0", "x1"])

    def test_axis_labels(self):
        ax, _ = self._draw(_Fixed([0.5, 0.5]))
        self.assertEqual(ax.get_xlabel(), "Importance")
        self.assertEqual(ax.get_title(), "Feature importances")

    def test_error_bars_drawn_for_ensembles(self):
        ax, bars = self._draw(_forest())
        self.assertIsNotNone(bars.errorbar)
        ax2, bars2 = self._draw(_forest(), error_bars=False)
        self.assertIsNone(bars2.errorbar)

    def test_top_n(self):
        ax, bars = self._draw(_Fixed([0.1, 0.6, 0.3]), top_n=2)
        self.assertEqual(len(bars), 2)


# ===========================================================================
# 5. modelplot public API
# ===========================================================================


class TestModelplot(_Base):
    def test_returns_axes(self):
        ax = modelplot(x_estimator=_forest(), kind="feature_importances")
        self.assertIsInstance(ax, plt.Axes)

    def test_kind_none_is_feature_importances(self):
        ax = modelplot(x_estimator=_forest())
        self.assertEqual(ax.get_title(), "Feature importances")

    def test_invalid_kind_raises(self):
        with self.assertRaises(ValueError):
            modelplot(x_estimator=_forest(), kind="bad_kind")

    def test_missing_estimator_raises(self):
        with self.assertRaisesRegex(ValueError, "requires a fitted x_estimator"):
            modelplot()

    def test_ax_param_respected(self):
        fig, ax = plt.subplots()
        self.assertIs(modelplot(x_estimator=_forest(), ax=ax), ax)

    def test_data_variables_rejected_with_pointer(self):
        X, y = _make_xy()
        df = pd.DataFrame({"x": y, "y": y})
        with self.assertRaisesRegex(ValueError, r"does not use data, x, y.*evalplot"):
            modelplot(df, x="x", y="y", x_estimator=_forest())

    def test_kind_case_insensitive(self):
        ax = modelplot(x_estimator=_forest(), kind="Feature_Importances")
        self.assertIsInstance(ax, plt.Axes)

    def test_top_n_validated(self):
        for bad in (0, -1, 1.5, True, "2"):
            with self.subTest(top_n=bad), self.assertRaisesRegex(ValueError, "top_n"):
                modelplot(x_estimator=_forest(), top_n=bad)

    def test_bar_kwargs_forwarded(self):
        ax = modelplot(x_estimator=_Fixed([0.4, 0.6]), color="red", alpha=0.5)
        self.assertEqual(ax.patches[0].get_alpha(), 0.5)
        np.testing.assert_allclose(ax.patches[0].get_facecolor(), (1.0, 0.0, 0.0, 0.5))

    def test_estimators_give_different_plots(self):
        # SBN-MODEL-001: the drawn values come from the estimator.
        a = modelplot(x_estimator=_Fixed([0.9, 0.1]), ax=plt.subplots()[1])
        b = modelplot(x_estimator=_Fixed([0.1, 0.9]), ax=plt.subplots()[1])
        self.assertNotEqual(
            [t.get_text() for t in a.get_yticklabels()],
            [t.get_text() for t in b.get_yticklabels()],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
