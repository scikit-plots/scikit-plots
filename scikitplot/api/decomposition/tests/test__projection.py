import unittest

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris as load_data
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from scikitplot.api.decomposition import plot_pca_2d_projection


class TestPlotPCA2DProjection(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.X, self.y = load_data(return_X_y=True)
        p = np.random.permutation(len(self.X))
        self.X, self.y = self.X[p], self.y[p]

    def tearDown(self):
        plt.close("all")

    def test_ax(self):
        np.random.seed(0)
        clf = PCA()
        clf.fit(self.X)
        fig, ax = plt.subplots(1, 1)
        out_ax = plot_pca_2d_projection(clf, self.X, self.y)
        assert ax is not out_ax
        out_ax = plot_pca_2d_projection(clf, self.X, self.y, ax=ax)
        assert ax is out_ax

    def test_cmap(self):
        np.random.seed(0)
        clf = PCA()
        clf.fit(self.X)
        plot_pca_2d_projection(clf, self.X, self.y, cmap="Spectral")
        plot_pca_2d_projection(clf, self.X, self.y, cmap=plt.cm.Spectral)

    def test_biplot(self):
        np.random.seed(0)
        clf = PCA()
        clf.fit(self.X)
        ax = plot_pca_2d_projection(
            clf, self.X, self.y, biplot=True, feature_labels=load_data().feature_names
        )

    def test_label_order(self):
        """Plot labels should be in the same order as the classes in the provided y-array"""
        np.random.seed(0)
        clf = PCA()
        clf.fit(self.X)

        # define y such that the first entry is 1
        y = np.copy(self.y)
        y[0] = 1  # load_iris is be default orderer (i.e.: 0 0 0 ... 1 1 1 ... 2 2 2)

        # test with len(y) == X.shape[0] with multiple rows belonging to the same class
        ax = plot_pca_2d_projection(clf, self.X, y, cmap="Spectral")
        legend_labels = ax.get_legend_handles_labels()[1]
        self.assertListEqual(["1", "0", "2"], legend_labels)

        # test with len(y) == #classes with each row belonging to an individual class
        y = list(range(len(y)))
        np.random.shuffle(y)
        ax = plot_pca_2d_projection(clf, self.X, y, cmap="Spectral")
        legend_labels = ax.get_legend_handles_labels()[1]
        self.assertListEqual([str(v) for v in y], legend_labels)


class TestDimensions(unittest.TestCase):
    """``dimensions``: a fresh default per call, validated, never modified."""

    def setUp(self):
        self.X, self.y = load_data(return_X_y=True)
        self.clf = PCA().fit(self.X)

    def tearDown(self):
        plt.close("all")

    def _labels(self, **kwargs):
        ax = plot_pca_2d_projection(self.clf, self.X, self.y, **kwargs)
        return ax.get_xlabel(), ax.get_ylabel()

    def test_the_default_is_the_first_two_components_on_every_call(self):
        import inspect

        assert inspect.signature(plot_pca_2d_projection).parameters["dimensions"].default is None
        first = self._labels()
        self._labels(dimensions=[2, 3])
        assert self._labels() == first == ("PCA Component 1", "PCA Component 2")

    def test_a_list_passed_twice_is_not_modified(self):
        dims = [1, 3]
        self._labels(dimensions=dims)
        assert self._labels(dimensions=dims) == ("PCA Component 2", "PCA Component 4")
        assert dims == [1, 3]

    def test_a_tuple_and_an_array_work(self):
        assert self._labels(dimensions=(0, 2)) == ("PCA Component 1", "PCA Component 3")
        assert self._labels(dimensions=np.array([3, 1])) == ("PCA Component 4", "PCA Component 2")

    def test_a_negative_index_names_the_component_it_plots(self):
        # 4 components: -1 is the 4th, and the label says so; the caller's
        # list keeps its negative index (it is read, never normalised in place).
        dims = [-1, 0]
        assert self._labels(dimensions=dims) == ("PCA Component 4", "PCA Component 1")
        assert dims == [-1, 0]

    def test_wrong_dimensions_are_refused_before_plotting(self):
        for dims, error in (
            ([0], ValueError), ([0, 1, 2], ValueError), ([0, 4], ValueError),
            ([-5, 0], ValueError), ([0.0, 1], TypeError), ([True, 1], TypeError),
            (3, TypeError), ("01", TypeError),
        ):  # fmt: skip
            with self.subTest(dims=dims), self.assertRaises(error):
                plot_pca_2d_projection(self.clf, self.X, self.y, dimensions=dims)


class _Scalings:
    """A model like LDA whose weights the test chooses."""

    def __init__(self, weights, offset=0.0):
        self.scalings_ = np.asarray(weights, dtype=float)
        self.offset = offset

    def transform(self, X):
        return np.asarray(X) @ self.scalings_ + self.offset


class TestBiplotArrows(unittest.TestCase):
    """The arrow of a feature points where its two weights point."""

    def setUp(self):
        self.X, self.y = load_data(return_X_y=True)

    def tearDown(self):
        plt.close("all")

    def _arrows(self, clf, X, y, **kwargs):
        """Return the axes, the ends of the arrows and the places of the names."""
        ax = plot_pca_2d_projection(clf, X, y, biplot=True, **kwargs)
        ends = np.array([text.xy for text in ax.texts if not text.get_text()])
        names = np.array([text.get_position() for text in ax.texts if text.get_text()])
        return ax, ends, names

    def _check(self, clf, X, y):
        ax, ends, names = self._arrows(clf, X, y)
        signs = np.sign(clf.scalings_[:, :2])
        np.testing.assert_array_equal(np.sign(ends), signs)
        np.testing.assert_array_equal(np.sign(names), signs)
        # Matplotlib does not draw an arrow that ends outside the view.
        for column, (low, high) in enumerate((ax.get_xlim(), ax.get_ylim())):
            assert low <= min(0, ends[:, column].min())
            assert high >= max(0, ends[:, column].max())
        return ends

    def test_lda_arrows_have_the_signs_of_the_weights(self):
        for load in (load_data, load_wine):
            X, y = load(return_X_y=True)
            for solver in ("svd", "eigen"):
                with self.subTest(data=load.__name__, solver=solver):
                    self._check(LinearDiscriminantAnalysis(solver=solver).fit(X, y), X, y)

    def test_lda_arrows_stay_visible_with_uneven_groups(self):
        keep = np.r_[0:5, 50:150]  # 5 rows of the first class, all of the others
        X, y = self.X[keep], self.y[keep]
        self._check(LinearDiscriminantAnalysis().fit(X, y), X, y)

    def test_weights_below_zero_equal_or_zero(self):
        for weights in (
            [[-1, -2], [-3, -1], [-2, -2], [-1, -1]],
            [[0, 1], [-1, 0], [0, 0], [2, -1]],
            [[-2, -2]] * 4,
        ):
            for offset in (0.0, -500.0):
                with self.subTest(weights=weights, offset=offset):
                    self._check(_Scalings(weights, offset), self.X, self.y)

    def test_only_the_length_of_an_lda_arrow_is_scaled(self):
        clf = LinearDiscriminantAnalysis().fit(self.X, self.y)
        ends = self._check(clf, self.X, self.y)
        weights = clf.scalings_[:, :2]
        edge = clf.transform(self.X)[:, :2].max(axis=0)
        np.testing.assert_allclose(ends, weights / np.abs(weights).max() * edge)

    def test_the_limits_of_the_user_stay(self):
        fig, ax = plt.subplots()
        ax.set_xlim(-2, 2)
        ax.set_ylim(-1, 1)
        clf = LinearDiscriminantAnalysis().fit(self.X, self.y)
        ax, _, _ = self._arrows(clf, self.X, self.y, ax=ax, fig=fig)
        assert (ax.get_xlim(), ax.get_ylim()) == ((-2, 2), (-1, 1))

    def test_pca_is_not_changed(self):
        clf = PCA(random_state=0).fit(self.X)
        ax, ends, names = self._arrows(clf, self.X, self.y)
        expected = clf.components_[:2].T * clf.transform(self.X)[:, :2].max(axis=0)
        np.testing.assert_allclose(ends, expected)
        np.testing.assert_allclose(names, expected * 1.05)
        plain = plot_pca_2d_projection(clf, self.X, self.y)
        assert (ax.get_xlim(), ax.get_ylim()) == (plain.get_xlim(), plain.get_ylim())
