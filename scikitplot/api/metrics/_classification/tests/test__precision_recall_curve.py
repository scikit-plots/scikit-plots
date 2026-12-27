import unittest

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.datasets import load_iris as load_data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

from scikitplot.api.metrics import (
    plot_precision_recall,
    plot_precision_recall_curve,
)


def convert_labels_into_string(y_true):
    return ["A" if x == 0 else x for x in y_true]


class TestPlotPrecisionRecallCurve(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.X, self.y = load_data(return_X_y=True)
        p = np.random.permutation(len(self.X))
        self.X, self.y = self.X[p], self.y[p]

    def tearDown(self):
        plt.close("all")

    def test_string_classes(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, convert_labels_into_string(self.y))
        probas = clf.predict_proba(self.X)
        plot_precision_recall_curve(convert_labels_into_string(self.y), probas)

    def test_ax(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        fig, ax = plt.subplots(1, 1)
        out_ax = plot_precision_recall_curve(self.y, probas)
        assert ax is not out_ax
        out_ax = plot_precision_recall_curve(self.y, probas, ax=ax)
        assert ax is out_ax

    def test_curve_diffs(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        ax_micro = plot_precision_recall_curve(self.y, probas, curves="micro")
        ax_class = plot_precision_recall_curve(self.y, probas, curves="each_class")
        self.assertNotEqual(ax_micro, ax_class)

    def test_cmap(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        plot_precision_recall_curve(self.y, probas, cmap="nipy_spectral")
        plot_precision_recall_curve(self.y, probas, cmap=plt.cm.nipy_spectral)

    def test_invalid_curve_arg(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        self.assertRaises(
            ValueError, plot_precision_recall_curve, self.y, probas, curves="zzz"
        )

    def test_array_like(self):
        plot_precision_recall_curve([0, 1], [[0.8, 0.2], [0.2, 0.8]])
        plot_precision_recall_curve([0, "a"], [[0.8, 0.2], [0.2, 0.8]])
        plot_precision_recall_curve(["b", "a"], [[0.8, 0.2], [0.2, 0.8]])


class TestPlotPrecisionRecall(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.X, self.y = load_data(return_X_y=True)
        p = np.random.permutation(len(self.X))
        self.X, self.y = self.X[p], self.y[p]

    def tearDown(self):
        plt.close("all")

    def test_string_classes(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, convert_labels_into_string(self.y))
        probas = clf.predict_proba(self.X)
        plot_precision_recall(convert_labels_into_string(self.y), probas)

    def test_ax(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        fig, ax = plt.subplots(1, 1)
        out_ax = plot_precision_recall(self.y, probas)
        assert ax is not out_ax
        out_ax = plot_precision_recall(self.y, probas, ax=ax)
        assert ax is out_ax

    def test_plot_micro(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        plot_precision_recall(self.y, probas, plot_micro=True)
        plot_precision_recall(self.y, probas, plot_micro=False)

    def test_cmap(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        plot_precision_recall(self.y, probas, cmap="nipy_spectral")
        plot_precision_recall(self.y, probas, cmap=plt.cm.nipy_spectral)

    def test_classes_to_plot(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        plot_precision_recall(self.y, probas, to_plot_class_index=[0, 1])
        plot_precision_recall(self.y, probas, to_plot_class_index=np.array([0, 1]))

    def test_array_like(self):
        plot_precision_recall([0, 1], [[0.8, 0.2], [0.2, 0.8]])
        plot_precision_recall([0, "a"], [[0.8, 0.2], [0.2, 0.8]])
        plot_precision_recall(["b", "a"], [[0.8, 0.2], [0.2, 0.8]])


NAMES = ["setosa", "versicolor", "virginica"]


@pytest.fixture(name="iris", scope="module")
def _iris():
    X, y = load_data(return_X_y=True)
    clf = LogisticRegression(C=0.01, max_iter=int(1e5)).fit(X, y)
    return y, clf.predict_proba(X)


def curves(y_true, y_probas, **options):
    """Return the names in the legend, and the lines without their names."""
    plt.close("all")
    ax = plot_precision_recall(y_true, y_probas, **options)
    texts = [text.get_text() for text in ax.get_legend().get_texts()]
    lines = [(line.get_xydata().tolist(), line.get_color()) for line in ax.get_lines()]
    ax.figure.canvas.draw()
    plt.close("all")
    names = [t.split(" (area")[0] for t in texts if t.startswith(("Class ", "Not "))]
    return names, lines


def right(is_it, score):
    """Return the curve of scikit-learn for one class."""
    y, x, _ = precision_recall_curve(is_it, score)
    return np.c_[x, y].tolist()


class TestLegendNamesTheClass:
    @pytest.mark.parametrize("index", [None, 0, 1, 2])
    def test_each_name_stands_beside_the_curve_of_its_class(self, iris, index):
        y, probas = iris
        names, lines = curves(y, probas, class_names=NAMES, class_index=index)
        for name, (points, _color) in zip(names, lines):
            kind, label = name.split(" ")
            column = NAMES.index(label)
            is_it, score = y == column, probas[:, column]
            if kind == "Not":
                is_it, score = ~is_it, 1 - score
            np.testing.assert_allclose(points, right(is_it, score), err_msg=name)

    @pytest.mark.parametrize("wide", [False, True])
    def test_each_name_stands_beside_its_curve_with_two_classes(self, iris, wide):
        y, probas = iris
        sick = np.where(y == 2, "sick", "healthy")
        score = probas[:, 2]
        names, lines = curves(sick, np.c_[1 - score, score] if wide else score)
        assert names == ["Class healthy", "Class sick"]
        np.testing.assert_allclose(lines[0][0], right(sick == "healthy", 1 - score))
        np.testing.assert_allclose(lines[1][0], right(sick == "sick", score))

    def test_one_column_of_each_is_the_second_class(self, iris):
        y, probas = iris
        sick = np.where(y == 2, "sick", "healthy")
        names, lines = curves(sick[:, None], probas[:, 2:])
        assert names == ["Class sick"]
        np.testing.assert_allclose(lines[0][0], right(y == 2, probas[:, 2]))

    def test_a_table_of_labels(self, iris):
        y, probas = iris
        table = np.eye(3, dtype=int)[y]
        assert curves(table, probas) == curves(y, probas)
        assert curves(table, probas, class_names=NAMES)[0] == [
            f"Class {n}" for n in NAMES
        ]

    def test_prices_as_labels(self, iris):
        y, probas = iris
        names = curves(np.array(["$0-$50", "$10_$20", "more"])[y], probas)[0]
        assert names == [r"Class \$0-\$50", r"Class \$10_\$20", "Class more"]

    def test_the_given_names(self, iris):
        names, lines = curves(*iris, class_names=NAMES)
        assert names == ["Class setosa", "Class versicolor", "Class virginica"]
        assert lines == curves(*iris)[1]

    def test_words_as_labels(self, iris):
        y, probas = iris
        names, lines = curves(np.array(NAMES)[y], probas)
        assert names == ["Class setosa", "Class versicolor", "Class virginica"]
        assert lines == curves(y, probas)[1]

    def test_numbers_as_labels(self, iris):
        y, probas = iris
        assert curves(y, probas)[0] == ["Class 0", "Class 1", "Class 2"]
        assert curves((y + 1) * 10, probas)[0] == ["Class 10", "Class 20", "Class 30"]

    def test_one_class_against_all_others(self, iris):
        y, probas = iris
        assert curves(y, probas, class_index=2)[0] == ["Not 2", "Class 2"]
        names = curves(y, probas, class_index=2, class_names=NAMES)[0]
        assert names == ["Not virginica", "Class virginica"]

    def test_some_of_the_classes(self, iris):
        names = curves(*iris, class_names=NAMES, to_plot_class_index=[0, 2])[0]
        assert names == ["Class setosa", "Class virginica"]

    def test_two_classes(self):
        y = ["sick", "healthy", "sick", "healthy"]
        scores = [0.9, 0.2, 0.7, 0.4]
        assert curves(y, scores)[0] == ["Class healthy", "Class sick"]
        assert curves(y, scores, class_names=["no", "yes"])[0] == [
            "Class no",
            "Class yes",
        ]

    def test_a_wrong_number_of_names(self, iris):
        with pytest.raises(ValueError, match="one name for each of the 3 classes"):
            curves(*iris, class_names=NAMES[:2])

    def test_a_class_index_out_of_range_is_told(self, iris):
        with pytest.raises(ValueError, match="class_index 3 out of bounds"):
            curves(*iris, class_names=NAMES, class_index=3)
