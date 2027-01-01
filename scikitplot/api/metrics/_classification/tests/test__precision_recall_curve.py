import unittest

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex
from sklearn.datasets import load_iris as load_data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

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


SHARES = [0.7, 0.2, 0.1]


@pytest.fixture(name="three", scope="module")
def _three():
    """Return the labels and scores of three classes with 70, 20 and 10 of 100 rows."""
    rng = np.random.default_rng(0)
    y = rng.permutation(np.repeat([0, 1, 2], [70, 20, 10]))
    return y, rng.dirichlet([1, 1, 1], len(y))


def without_skill(is_it):
    """Return what scikit-learn gives to a model with the same score for each row."""
    return average_precision_score(is_it, np.ones(len(is_it)))


def chance_lines(y_true, y_probas, **options):
    """
    Return the height of the flat dashed line of each curve, and its legend text.

    The line belongs to the curve with the same colour. The red one is the average
    precision and not a chance level.
    """
    plt.close("all")
    options = {"ap_score": False, **options}
    ax = plot_precision_recall(y_true, y_probas, **options)
    flat, named = {}, {}
    for line in ax.get_lines():
        color, label = to_hex(line.get_color()), line.get_label()
        x, y = np.asarray(line.get_xdata()), np.asarray(line.get_ydata())
        if not label.startswith("_"):
            named[color] = label
        elif y[0] == y[-1]:
            assert (x.tolist(), line.get_linestyle()) == ([0, 1], "--")
            assert color not in flat, "two levels for one curve"
            flat[color] = float(y[0])
    plt.close("all")
    assert set(flat) <= set(named), "a level without a curve"
    return {label: flat.get(color) for color, label in named.items()}


def levels(y_true, y_probas, **options):
    """Return the height of the chance line for the name of each curve."""
    found = chance_lines(y_true, y_probas, **options)
    return {label.split(" (area")[0]: height for label, height in found.items()}


class TestChanceLevel:
    def test_a_rare_class(self):
        y = np.repeat([0, 1], [90, 10])
        score = np.linspace(0.05, 0.95, 100)
        assert levels(y, np.c_[1 - score, score]) == {
            "Class 0": pytest.approx(without_skill(y == 0)),
            "Class 1": pytest.approx(without_skill(y == 1)),
            "micro-average": pytest.approx(0.5),
        }

    def test_three_classes(self, three):
        y, probas = three
        found = levels(y, probas)
        want = [without_skill(y == column) for column in range(3)]
        np.testing.assert_allclose(want, SHARES)
        np.testing.assert_allclose([found[f"Class {i}"] for i in range(3)], want)

    def test_the_averages(self, three):
        y, probas = three
        found = levels(y, probas, plot_macro=True)
        table = np.eye(3)[y]
        for kind in ("micro", "macro"):
            right_one = average_precision_score(table, np.ones((100, 3)), average=kind)
            assert found[f"{kind}-average"] == pytest.approx(right_one)

    def test_the_legend_says_the_level_of_its_curve(self, three):
        for label, height in chance_lines(*three, plot_macro=True).items():
            assert label.endswith(f", chance = {height:.4f})"), label
        assert any("chance = 0.2)" in label for label in chance_lines(*three, digits=1))

    @pytest.mark.parametrize(
        ("rows", "digits", "text"),
        [
            (19_999, 4, "0.0001"),
            (20_001, 4, "5e-05"),
            (30_000, 4, "3.333e-05"),
            (100_000, 4, "1e-05"),
            (100_000, 7, "0.0000100"),
            (100, 1, "0.01"),
            (10, 0, "0.1"),
        ],
    )
    def test_a_share_that_is_not_zero_is_not_called_zero(self, rows, digits, text):
        y = np.zeros(rows, dtype=int)
        y[0] = 1
        score = np.linspace(0.9, 0, rows)
        found = chance_lines(y, np.c_[1 - score, score], digits=digits)
        label = next(label for label in found if label.startswith("Class 1 "))
        assert label.endswith(f", chance = {text})")
        assert found[label] == 1 / rows

    @pytest.mark.filterwarnings("ignore:No positive class found:UserWarning")
    def test_a_class_without_a_row_has_the_level_zero(self):
        table = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]])
        probas = np.array([[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.5, 0.3, 0.2]])
        found = chance_lines(table, probas)
        label = next(label for label in found if label.startswith("Class 2 "))
        assert label.endswith(", chance = 0.0000)")
        assert found[label] == 0

    def test_equal_scores_reach_the_level_by_average_precision(self):
        y = np.repeat([0, 1], [90, 10])
        found = chance_lines(y, np.full((100, 2), 0.5), pr_auc="average_precision")
        assert "Class 1 (area = 0.1000, chance = 0.1000)" in found

    @pytest.mark.parametrize("index", [0, 1, 2])
    def test_one_class_against_all_others(self, three, index):
        found = levels(*three, class_index=index)
        assert found[f"Class {index}"] == pytest.approx(SHARES[index])
        assert found[f"Not {index}"] == pytest.approx(1 - SHARES[index])

    @pytest.mark.parametrize("index", [None, 0, 1])
    def test_class_index_changes_nothing_with_two_classes(self, index):
        y = np.repeat([0, 1], [3, 1])
        score = np.array([0.1, 0.6, 0.3, 0.8])
        found = levels(y, np.c_[1 - score, score], class_index=index)
        assert (found["Class 0"], found["Class 1"]) == (0.75, 0.25)

    def test_only_the_drawn_classes_have_a_level(self, three):
        found = levels(*three, to_plot_class_index=[2], plot_micro=False)
        assert found == {"Class 2": pytest.approx(0.1)}

    def test_no_chance_level(self, three):
        found = chance_lines(*three, plot_chance_level=False, plot_macro=True)
        assert set(found.values()) == {None}
        assert not [label for label in found if "chance" in label]

    @pytest.mark.parametrize("labels", [["no", "yes"], [False, True], [1, 2], [-1, 1]])
    def test_every_kind_of_label(self, labels):
        y = np.array(labels)[[0, 0, 0, 1]]
        score = np.array([0.1, 0.6, 0.3, 0.8])
        for probas in (score, np.c_[1 - score, score]):
            found = levels(y, probas)
            assert found[f"Class {labels[1]}"] == 0.25
            assert found[f"Class {labels[0]}"] == 0.75

    def test_a_table_of_labels(self, three):
        y, probas = three
        found = levels(np.eye(3, dtype=int)[y], probas)
        assert found == levels(y, probas)
        assert found["Class 1"] == pytest.approx(0.2)

    def test_one_column_of_each(self):
        y = np.array([[0], [0], [0], [1]])
        score = np.array([[0.1], [0.6], [0.3], [0.8]])
        assert levels(y, score) == {"Class 1": 0.25, "micro-average": 0.25}

    def test_the_index_of_pandas_is_not_used(self, three):
        pd = pytest.importorskip("pandas")
        y, probas = three
        found = levels(
            pd.Series(y, index=range(500, 600)),
            pd.DataFrame(probas, index=range(900, 1000)),
        )
        assert found == levels(y, probas)
        assert found["Class 1"] == pytest.approx(0.2)

    def test_the_curves_come_first(self, three):
        """Code that reads ``ax.lines[0]`` still gets the curve of the first class."""
        y, probas = three
        ax = plot_precision_recall(y, probas)
        names = [line.get_label().split(" (")[0] for line in ax.get_lines()[:4]]
        assert names == ["Class 0", "Class 1", "Class 2", "micro-average"]
        plt.close("all")
