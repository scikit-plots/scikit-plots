import unittest

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris as load_data
from sklearn.decomposition import PCA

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
