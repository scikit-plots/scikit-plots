import unittest
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris as load_data
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

import scikitplot as sp
from scikitplot.api import decomposition, estimators, metrics


class TestPlotPCAComponentVariance(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.X, self.y = load_data(return_X_y=True)
        p = np.random.permutation(len(self.X))
        self.X, self.y = self.X[p], self.y[p]
        self.clf_not_fitted = PCA()
        self.clf = PCA().fit(self.X)

    def tearDown(self):
        plt.close("all")

    def test_fitted(self):
        self.assertRaises(
            TypeError, sp.api.plotters.plot_pca_component_variance, self.clf_not_fitted
        )

    def test_target_explained_variance(self):
        ax = sp.api.plotters.plot_pca_component_variance(
            self.clf, target_explained_variance=0
        )
        ax = sp.api.plotters.plot_pca_component_variance(
            self.clf, target_explained_variance=0.5
        )
        ax = sp.api.plotters.plot_pca_component_variance(
            self.clf, target_explained_variance=1
        )
        ax = sp.api.plotters.plot_pca_component_variance(
            self.clf, target_explained_variance=1.5
        )

    def test_ax(self):
        fig, ax = plt.subplots(1, 1)
        out_ax = sp.api.plotters.plot_pca_component_variance(self.clf)
        assert ax is not out_ax
        out_ax = sp.api.plotters.plot_pca_component_variance(self.clf, ax=ax)
        assert ax is out_ax


class TestPlotPCA2DProjection(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.X, self.y = load_data(return_X_y=True)
        p = np.random.permutation(len(self.X))
        self.X, self.y = self.X[p], self.y[p]
        self.clf_not_fitted = PCA()
        self.clf = PCA().fit(self.X)

    def tearDown(self):
        plt.close("all")

    def test_ax(self):
        fig, ax = plt.subplots(1, 1)
        out_ax = sp.api.plotters.plot_pca_2d_projection(self.clf, self.X, self.y)
        assert ax is not out_ax
        out_ax = sp.api.plotters.plot_pca_2d_projection(self.clf, self.X, self.y, ax=ax)
        assert ax is out_ax

    def test_cmap(self):
        _fig, _ax = plt.subplots(1, 1)
        _ax = sp.api.plotters.plot_pca_2d_projection(
            self.clf, self.X, self.y, cmap="Spectral"
        )
        _ax = sp.api.plotters.plot_pca_2d_projection(
            self.clf, self.X, self.y, cmap=plt.cm.Spectral
        )


class TestValidateLabels(unittest.TestCase):
    def test_valid_equal(self):
        known_labels = ["A", "B", "C"]
        passed_labels = ["A", "B", "C"]
        arg_name = "true_labels"

        actual = sp.api._utils._helpers.validate_labels(
            known_labels, passed_labels, arg_name
        )
        self.assertEqual(actual, None)

    def test_valid_subset(self):
        known_labels = ["A", "B", "C"]
        passed_labels = ["A", "B"]
        arg_name = "true_labels"

        actual = sp.api._utils._helpers.validate_labels(
            known_labels, passed_labels, arg_name
        )
        self.assertEqual(actual, None)

    def test_invalid_one_duplicate(self):
        known_labels = ["A", "B", "C"]
        passed_labels = ["A", "B", "B"]
        arg_name = "true_labels"

        with self.assertRaises(ValueError) as context:
            sp.api._utils._helpers.validate_labels(
                known_labels, passed_labels, arg_name
            )

        msg = "The following duplicate labels were passed into true_labels: B"
        self.assertEqual(msg, str(context.exception))

    def test_invalid_two_duplicates(self):
        known_labels = ["A", "B", "C"]
        passed_labels = ["A", "B", "A", "B"]
        arg_name = "true_labels"

        with self.assertRaises(ValueError) as context:
            sp.api._utils._helpers.validate_labels(
                known_labels, passed_labels, arg_name
            )

        msg = "The following duplicate labels were passed into true_labels: A, B"
        self.assertEqual(msg, str(context.exception))

    def test_invalid_one_missing(self):
        known_labels = ["A", "B", "C"]
        passed_labels = ["A", "B", "D"]
        arg_name = "true_labels"

        with self.assertRaises(ValueError) as context:
            sp.api._utils._helpers.validate_labels(
                known_labels, passed_labels, arg_name
            )

        msg = "The following labels were passed into true_labels, but were not found in labels: D"
        self.assertEqual(msg, str(context.exception))

    def test_invalid_two_missing(self):
        known_labels = ["A", "B", "C"]
        passed_labels = ["A", "E", "B", "D"]
        arg_name = "true_labels"

        with self.assertRaises(ValueError) as context:
            sp.api._utils._helpers.validate_labels(
                known_labels, passed_labels, arg_name
            )

        msg = "The following labels were passed into true_labels, but were not found in labels: E, D"
        self.assertEqual(msg, str(context.exception))

    def test_numerical_labels(self):
        known_labels = [0, 1, 2]
        passed_labels = [0, 2]
        arg_name = "true_labels"

        actual = sp.api._utils._helpers.validate_labels(
            known_labels, passed_labels, arg_name
        )
        self.assertEqual(actual, None)

    def test_invalid_duplicate_numerical_labels(self):
        known_labels = [0, 1, 2]
        passed_labels = [0, 2, 2]
        arg_name = "true_labels"

        with self.assertRaises(ValueError) as context:
            sp.api._utils._helpers.validate_labels(
                known_labels, passed_labels, arg_name
            )

        msg = "The following duplicate labels were passed into true_labels: 2"
        self.assertEqual(msg, str(context.exception))

    def test_invalid_missing_numerical_labels(self):
        known_labels = [0, 1, 2]
        passed_labels = [0, 2, 3]
        arg_name = "true_labels"

        with self.assertRaises(ValueError) as context:
            sp.api._utils._helpers.validate_labels(
                known_labels, passed_labels, arg_name
            )

        msg = "The following labels were passed into true_labels, but were not found in labels: 3"
        self.assertEqual(msg, str(context.exception))


if __name__ == "__main__":
    unittest.main()


X, Y = load_data(return_X_y=True)
MIXED = np.random.RandomState(0).permutation(len(X))
X, Y = X[MIXED], Y[MIXED]
MODEL = LogisticRegression(max_iter=1000).fit(X, Y)
GUESS, SCORES = MODEL.predict(X), MODEL.predict_proba(X)
FEW = np.arange(20.0)
PLOTS = {
    "roc": lambda **more: metrics.plot_roc(Y, SCORES, **more),
    "precision_recall": lambda **more: metrics.plot_precision_recall(Y, SCORES, **more),
    "confusion_matrix": lambda **more: metrics.plot_confusion_matrix(Y, GUESS, **more),
    "classifier_eval": lambda **more: metrics.plot_classifier_eval(Y, GUESS, **more),
    "calibration": lambda **more: metrics.plot_calibration(Y == 1, [np.c_[1 - SCORES[:, 1], SCORES[:, 1]]], **more),
    "silhouette": lambda **more: metrics.plot_silhouette(X, Y, **more),
    "residuals": lambda **more: metrics.plot_residuals_distribution(FEW, FEW + np.sin(FEW), **more),
    "importances": lambda **more: estimators.plot_feature_importances(MODEL, **more),
    "learning_curve": lambda **more: estimators.plot_learning_curve(MODEL, X, Y, cv=2, train_sizes=[0.5, 1.0], **more),
    "elbow": lambda **more: estimators.plot_elbow(KMeans(n_init=1), X, cluster_ranges=[2, 3], **more),
    "component_variance": lambda **more: decomposition.plot_pca_component_variance(PCA().fit(X), **more),
    "projection": lambda **more: decomposition.plot_pca_2d_projection(PCA().fit(X), X, Y, **more),
}


@pytest.fixture
def two_figures():
    """The figure that a plot is given, and another one that is current."""
    plt.close("all")
    mine = plt.figure()
    other, axes = plt.subplots(1, 2)
    axes[0].plot([1, 2])
    yield mine, other
    plt.close("all")


def _look(fig):
    """What stands where in a figure."""
    return [(ax.get_position().bounds, len(ax.get_children()), ax.get_legend()) for ax in fig.axes]


@pytest.mark.parametrize("name", PLOTS)
def test_a_plot_touches_only_its_own_figure(two_figures, monkeypatch, name):
    mine, other = two_figures
    before, saved = _look(other), []
    monkeypatch.setattr(Figure, "savefig", lambda self, *_args, **_more: saved.append(self))
    PLOTS[name](fig=mine, save_fig=True)
    assert mine.axes
    assert _look(other) == before
    assert saved == [mine]
    assert plt.get_fignums() == [mine.number, other.number]


@pytest.mark.parametrize("plot", [metrics.plot_confusion_matrix, sp.api.plotters.plot_confusion_matrix])
def test_the_colour_bar_is_beside_its_own_plot(two_figures, plot):
    mine, _other = two_figures
    with warnings.catch_warnings():
        # Matplotlib warns when a colour bar is asked for at another figure.
        warnings.filterwarnings("error", message="Adding colorbar to a different Figure")
        plot(Y, GUESS, ax=mine.subplots())
    assert len(mine.axes) == 2
