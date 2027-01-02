from __future__ import annotations

import re
import unittest
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.datasets import load_iris as load_data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_auc_score, roc_curve

from scikitplot.api.metrics import (
    plot_roc,
    plot_roc_curve,
)


def convert_labels_into_string(y_true):
    return ["A" if x == 0 else x for x in y_true]


class TestPlotROCCurve(unittest.TestCase):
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
        plot_roc_curve(convert_labels_into_string(self.y), probas)

    def test_ax(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        fig, ax = plt.subplots(1, 1)
        out_ax = plot_roc_curve(self.y, probas)
        assert ax is not out_ax
        out_ax = plot_roc_curve(self.y, probas, ax=ax)
        assert ax is out_ax

    def test_cmap(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        plot_roc_curve(self.y, probas, cmap="nipy_spectral")
        plot_roc_curve(self.y, probas, cmap=plt.cm.nipy_spectral)

    def test_curve_diffs(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        ax_macro = plot_roc_curve(self.y, probas, curves="macro")
        ax_micro = plot_roc_curve(self.y, probas, curves="micro")
        ax_class = plot_roc_curve(self.y, probas, curves="each_class")
        self.assertNotEqual(ax_macro, ax_micro, ax_class)

    def test_invalid_curve_arg(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        self.assertRaises(ValueError, plot_roc_curve, self.y, probas, curves="zzz")

    def test_array_like(self):
        plot_roc_curve([0, "a"], [[0.8, 0.2], [0.2, 0.8]])
        plot_roc_curve([0, 1], [[0.8, 0.2], [0.2, 0.8]])
        plot_roc_curve(["b", "a"], [[0.8, 0.2], [0.2, 0.8]])


class TestPlotROC(unittest.TestCase):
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
        plot_roc(convert_labels_into_string(self.y), probas)

    def test_ax(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        fig, ax = plt.subplots(1, 1)
        out_ax = plot_roc(self.y, probas)
        assert ax is not out_ax
        out_ax = plot_roc(self.y, probas, ax=ax)
        assert ax is out_ax

    def test_cmap(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        plot_roc(self.y, probas, cmap="nipy_spectral")
        plot_roc(self.y, probas, cmap=plt.cm.nipy_spectral)

    def test_plot_micro(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        plot_roc(self.y, probas, plot_micro=False)
        plot_roc(self.y, probas, plot_micro=True)

    def test_plot_macro(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        plot_roc(self.y, probas, plot_macro=False)
        plot_roc(self.y, probas, plot_macro=True)

    def test_classes_to_plot(self):
        np.random.seed(0)
        clf = LogisticRegression(max_iter=int(1e5))
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)
        plot_roc(self.y, probas, to_plot_class_index=[0, 1])
        plot_roc(self.y, probas, to_plot_class_index=np.array([0, 1]))

    def test_array_like(self):
        plot_roc([0, "a"], [[0.8, 0.2], [0.2, 0.8]])
        plot_roc([0, 1], [[0.8, 0.2], [0.2, 0.8]])
        plot_roc(["b", "a"], [[0.8, 0.2], [0.2, 0.8]])


NAMES = ["setosa", "versicolor", "virginica"]


@pytest.fixture(name="iris", scope="module")
def _iris():
    X, y = load_data(return_X_y=True)
    clf = LogisticRegression(C=0.01, max_iter=int(1e5)).fit(X, y)
    return y, clf.predict_proba(X)


def curves(y_true, y_probas, **options):
    """Return the names in the legend, and the lines without their names."""
    plt.close("all")
    ax = plot_roc(y_true, y_probas, **options)
    texts = [text.get_text() for text in ax.get_legend().get_texts()]
    lines = [(line.get_xydata().tolist(), line.get_color()) for line in ax.get_lines()]
    ax.figure.canvas.draw()
    plt.close("all")
    names = [t.split(" (area")[0] for t in texts if t.startswith(("Class ", "Not "))]
    return names, lines


def right(is_it, score):
    """Return the curve of scikit-learn for one class."""
    x, y, _ = roc_curve(is_it, score)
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


def _old_plotters(*args, **options):
    """Call the third copy, in a module that warns when it is imported."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from scikitplot.api import plotters

        return plotters.plot_roc_curve(*args, **options)


def _rows(seed, classes=3, rows=24, equal_scores=False):
    """Return labels and scores of a model, where each class has a row at least."""
    rng = np.random.default_rng(seed)
    y = np.append(np.arange(classes), rng.integers(0, classes, rows - classes))
    scores = rng.dirichlet(np.ones(classes), rows) + 0.5 * np.eye(classes)[y]
    scores /= scores.sum(axis=1, keepdims=True)
    return y, scores.round(1) if equal_scores else scores


class TestMacroAverage:
    """The macro average is the mean of the curves and of the areas of all classes."""

    PLOTS = [
        pytest.param(plot_roc, {"plot_macro": True, "digits": 12}, id="plot_roc"),
        pytest.param(plot_roc_curve, {}, id="plot_roc_curve"),
        pytest.param(_old_plotters, {}, id="plotters"),
    ]
    # Three classes of two rows, and their curves as points
    SMALL = (
        np.array([0, 0, 1, 1, 2, 2]),
        np.array([[6, 1, 3], [3, 5, 2], [2, 6, 2], [4, 3, 3], [1, 2, 7], [5, 4, 1]]) / 10,
    )

    @pytest.fixture(autouse=True)
    def _close(self):
        yield
        plt.close("all")

    @staticmethod
    def macro(plot, *args, **options):
        """Return the number in the label, and the line."""
        plt.close("all")
        ax = plot(*args, **options)
        (line,) = (one for one in ax.get_lines() if "macro" in one.get_label())
        number = re.search(r"area = ([\d.]*nan|[\d.]+)", line.get_label())[1]
        return float("nan" if "nan" in number else number), line.get_xydata()

    @pytest.mark.parametrize(("plot", "options"), PLOTS)
    def test_by_hand(self, plot, options):
        """The heights of the classes are 0.5, 0.5, 0.5, and from 0.5 on 1, 1, 0.5."""
        area, points = self.macro(plot, *self.SMALL, **options)
        assert area == pytest.approx(2 / 3, abs=0.005)
        want = [[0, 0], [0, 1 / 2], [0.5, 1 / 2], [0.5, 5 / 6], [1, 5 / 6], [1, 1]]
        np.testing.assert_allclose(points, want, atol=1e-12)

    @pytest.mark.parametrize("equal_scores", [False, True])
    @pytest.mark.parametrize("classes", [2, 3, 5])
    @pytest.mark.parametrize(("plot", "options"), PLOTS)
    def test_the_area_is_that_of_scikit_learn(self, plot, options, classes, equal_scores):
        for seed in range(8):
            y, scores = _rows(seed, classes, equal_scores=equal_scores)
            areas = [roc_auc_score(y == k, scores[:, k]) for k in range(classes)]
            area, points = self.macro(plot, y, scores, **options)
            assert area == pytest.approx(np.mean(areas), abs=1e-11 if options else 0.00501)
            assert auc(*points.T) == pytest.approx(np.mean(areas), abs=1e-12)

    def test_equal_scores_stay_slanted(self):
        """One group of equal scores in each class: the chance line, without a step."""
        area, points = self.macro(plot_roc, [0, 1, 2], np.full((3, 3), 1 / 3), plot_macro=True)
        assert area == 0.5
        np.testing.assert_allclose(points[:, 0], points[:, 1])

    def test_drawing_one_class_keeps_the_average_of_all(self):
        y, scores = _rows(3)
        want = self.macro(plot_roc, y, scores, plot_macro=True)
        found = self.macro(plot_roc, y, scores, plot_macro=True, to_plot_class_index=[1])
        assert found[0] == want[0]
        np.testing.assert_array_equal(found[1], want[1])

    def test_the_average_lies_in_its_interval(self):
        """The interval has always been that of the mean of the areas."""
        y, scores = _rows(3, rows=40)
        ax = plot_roc(y, scores, plot_macro=True, digits=6, ci=0.95, n_boot=50)
        (text,) = (one for one in ax.get_legend_handles_labels()[1] if "macro" in one)
        areas = [roc_auc_score(y == k, scores[:, k]) for k in range(3)]
        area, low, high = map(float, re.findall(r"\d\.\d+", text))
        assert area == pytest.approx(np.mean(areas), abs=1e-6)
        assert low < area < high

    @pytest.mark.filterwarnings("ignore:No positive samples")
    def test_a_class_without_a_row_has_no_average(self):
        y, scores = _rows(0, classes=2, rows=12)
        y, scores = np.eye(3)[y], np.column_stack([scores * 0.9, np.full(12, 0.1)])
        area, points = self.macro(plot_roc, y, scores, plot_macro=True)
        assert np.isnan(area)
        assert np.isnan(points[:, 1]).all()
