import unittest

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.calibration import calibration_curve
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from scikitplot.api.metrics import (
    plot_calibration,
)


def convert_labels_into_string(y_true):
    return ["A" if x == 0 else x for x in y_true]


class TestPlotCalibration(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.X, self.y = load_breast_cancer(return_X_y=True, as_frame=False)
        p = np.random.permutation(len(self.X))
        self.X, self.y = self.X[p], self.y[p]
        self.lr = LogisticRegression(max_iter=int(1e5))
        self.rf = RandomForestClassifier(random_state=8)
        self.svc = LinearSVC()
        self.lr_probas = self.lr.fit(self.X, self.y).predict_proba(self.X)
        self.rf_probas = self.rf.fit(self.X, self.y).predict_proba(self.X)
        self.svc_scores = self.svc.fit(self.X, self.y).decision_function(self.X)

    def tearDown(self):
        plt.close("all")

    def test_decision_function(self):
        plot_calibration(
            self.y,
            [self.lr_probas, self.rf_probas, self.svc_scores],
        )

    def test_plot_calibration(self):
        plot_calibration(
            self.y,
            [self.lr_probas, self.rf_probas],
        )

    def test_string_classes(self):
        plot_calibration(
            convert_labels_into_string(self.y),
            [self.lr_probas, self.rf_probas],
        )

    def test_cmap(self):
        plot_calibration(self.y, [self.lr_probas, self.rf_probas], cmap="Spectral")
        plot_calibration(self.y, [self.lr_probas, self.rf_probas], cmap=plt.cm.Spectral)

    def test_ax(self):
        plot_calibration(
            self.y,
            [self.lr_probas, self.rf_probas],
        )
        fig, ax = plt.subplots(1, 1)
        out_ax = plot_calibration(
            self.y,
            [self.lr_probas, self.rf_probas],
        )
        assert ax is not out_ax
        out_ax = plot_calibration(self.y, [self.lr_probas, self.rf_probas], ax=ax)
        assert ax is out_ax

    def test_array_like(self):
        plot_calibration(
            self.y,
            [self.lr_probas.tolist(), self.rf_probas.tolist()],
        )
        plot_calibration(
            convert_labels_into_string(self.y),
            [self.lr_probas.tolist(), self.rf_probas.tolist()],
        )

    def test_invalid_probas_list(self):
        self.assertRaises(
            ValueError,
            plot_calibration,
            self.y,
            "notalist",
        )

    # def test_not_binary(self):
    #     wrong_y = self.y.copy()
    #     wrong_y[-1] = 3
    #     self.assertRaises(
    #         ValueError,
    #         plot_calibration,
    #         wrong_y,
    #         [self.lr_probas, self.rf_probas],
    #     )

    def test_wrong_estimator_names(self):
        self.assertRaises(
            ValueError,
            plot_calibration,
            self.y,
            [self.lr_probas, self.rf_probas],
            estimator_names=["One"],
        )

    def test_wrong_probas_shape(self):
        # self.assertRaises(
        #     ValueError,
        #     plot_calibration,
        #     self.y,
        #     [self.lr_probas.reshape(-1), self.rf_probas],
        # )
        self.assertRaises(
            ValueError,
            plot_calibration,
            self.y,
            [np.random.randn(1, 5)],
        )


@pytest.fixture(name="two", scope="module")
def _two():
    """Return labels 0 and 1, and the table of a model that is a little wrong."""
    rng = np.random.default_rng(0)
    score = rng.random(600)
    y = (rng.random(600) < score**2).astype(int)
    return y, np.column_stack([1 - score, score])


@pytest.fixture(name="three", scope="module")
def _three():
    """Return labels 0, 1 and 2, and a table of three columns."""
    rng = np.random.default_rng(1)
    table = rng.dirichlet([1, 2, 3], 900)
    y = (rng.random(900)[:, None] > table.cumsum(axis=1)).sum(axis=1)
    return y, table


def right(is_class, score, **options):
    """Return the points of scikit-learn for one class."""
    # By name: the defaults of scikit-learn change in version 1.12
    options = {"n_bins": 10, "strategy": "uniform", **options}
    y, x = calibration_curve(is_class, score, **options)
    return np.column_stack([x, y])


def curves(y_true, scores, **options):
    """Return the points of each curve that is drawn, by its text in the legend."""
    plt.close("all")
    ax = plot_calibration(y_true, scores, **options)
    lines = ax.get_lines()
    assert lines[-1].get_label() == "Perfectly calibrated"
    found = {line.get_label(): line.get_xydata() for line in lines[:-1]}
    assert len(found) == len(lines) - 1, "two curves with one name"
    plt.close("all")
    return found


def same(found, want):
    """Compare the names, their order and the points."""
    assert list(found) == list(want)
    for name, points in want.items():
        np.testing.assert_allclose(found[name], points, err_msg=name)


class TestEachCurveIsThatOfItsClass:
    def test_two_classes(self, two):
        y, table = two
        want = [right(y == 0, table[:, 0]), right(y == 1, table[:, 1])]
        same(curves(y, [table]), {"Class 1, Clf_1": want[1]})
        for index in (0, np.int64(0), np.array(0), [0], (0,), {0}, np.array([0])):
            found = curves(y, [table], to_plot_class_index=index)
            same(found, {"Class 0, Clf_1": want[0]})
        for index in (None, [0, 1], {0, 1}, range(2)):
            found = curves(y, [table], to_plot_class_index=index)
            same(found, {"Class 0, Clf_1": want[0], "Class 1, Clf_1": want[1]})

    @pytest.mark.parametrize("labels", [["no", "yes"], [False, True], [1, 2], [-1, 1]])
    def test_every_kind_of_label(self, two, labels):
        y, table = two
        found = curves(np.array(labels)[y], [table], to_plot_class_index=None)
        want = [right(y == 0, table[:, 0]), right(y == 1, table[:, 1])]
        same(found, {f"Class {k}, Clf_1": w for k, w in zip(labels, want)})

    def test_every_form_of_the_scores(self, two):
        y, table = two
        want = {"Class 1, Clf_1": right(y, table[:, 1])}
        for scores in (table, table[:, 1], table[:, 1:], table.tolist()):
            same(curves(y, [scores]), want)
        same(curves(y[:, None], [table[:, 1:]]), want)
        same(curves(np.eye(2, dtype=int)[y], [table]), want)

    def test_a_table_of_labels_and_one_column_of_scores(self, two, three):
        y, table = two
        found = curves(np.eye(2, dtype=int)[y], [table[:, 1]])
        same(found, {"Class 1, Clf_1": right(y, table[:, 1])})
        y, table = three
        for index, name in enumerate("abc"):
            options = {"class_index": index, "class_names": list("abc")}
            found = curves(np.eye(3, dtype=int)[y], [table[:, index]], **options)
            want = right(y == index, table[:, index])
            same(found, {f"Class {name}, Clf_1": want})
        with pytest.raises(ValueError, match="class_index 3 out of bounds"):
            plot_calibration(np.eye(3, dtype=int)[y], [table[:, 0]], class_index=3)

    def test_two_models(self, two):
        y, table = two
        other = table[:, 1] ** 2
        found = curves(y, [table, other], estimator_names=["A", "B"])
        want = {"Class 1, A": right(y, table[:, 1]), "Class 1, B": right(y, other)}
        same(found, want)

    def test_the_index_of_pandas_is_not_used(self, two):
        pd = pytest.importorskip("pandas")
        y, table = two
        scores = pd.DataFrame(table, index=range(9000, 9600))
        found = curves(pd.Series(y, index=range(500, 1100)), [scores])
        same(found, {"Class 1, Clf_1": right(y, table[:, 1])})

    @pytest.mark.parametrize("options", [{}, {"n_bins": 4}, {"strategy": "quantile"}])
    def test_the_bins(self, two, options):
        y, table = two
        found = curves(y, [table], **options)
        same(found, {"Class 1, Clf_1": right(y, table[:, 1], **options)})

    def test_three_classes(self, three):
        y, table = three
        want = [right(y == i, table[:, i]) for i in range(3)]
        same(curves(y, [table]), {"Class 1, Clf_1": want[1]})
        found = curves(np.array(["a", "b", "c"])[y], [table], to_plot_class_index=None)
        same(found, {f"Class {k}, Clf_1": w for k, w in zip("abc", want)})
        found = curves(np.eye(3, dtype=int)[y], [table], to_plot_class_index=[0, 2])
        same(found, {"Class 0, Clf_1": want[0], "Class 2, Clf_1": want[2]})


class TestTheChosenClass:
    @pytest.mark.parametrize("column", [0, 1])
    def test_pos_label(self, two, column):
        """The table is in the order of the labels, and one column is the chosen class."""
        y, table = two
        words = np.array(["no", "yes"])[y]
        chosen, other = ["no", "yes"][column], ["yes", "no"][column]
        want = right(y == column, table[:, column])
        rest = right(y != column, table[:, 1 - column])
        for scores in (table, table[:, column]):
            found = curves(words, [scores], pos_label=chosen)
            same(found, {f"Class {chosen}, Clf_1": want})
            found = curves(words, [scores], pos_label=chosen, to_plot_class_index=None)
            same(found, {f"Class {other}, Clf_1": rest, f"Class {chosen}, Clf_1": want})

    def test_pos_label_with_names(self, two):
        y, table = two
        found = curves(y, [table], pos_label=0, class_names=["healthy", "sick"])
        same(found, {"Class healthy, Clf_1": right(y == 0, table[:, 0])})

    def test_pos_label_is_ignored_for_a_table_and_for_three_classes(self, two, three):
        """0 is no class in a table of zeros and ones."""
        y, table = two
        found = curves(np.eye(2, dtype=int)[y], [table], pos_label=0)
        same(found, {"Class 1, Clf_1": right(y, table[:, 1])})
        y, table = three
        for labels in (y, np.eye(3, dtype=int)[y]):
            found = curves(labels, [table], pos_label=0)
            same(found, {"Class 1, Clf_1": right(y == 1, table[:, 1])})

    @pytest.mark.parametrize("index", [0, 1])
    def test_class_index_changes_nothing_with_two_classes(self, two, index):
        y, table = two
        for labels in (y, np.eye(2, dtype=int)[y]):
            found = curves(labels, [table], class_index=index)
            same(found, {"Class 1, Clf_1": right(y, table[:, 1])})
        found = curves(y, [table], class_index=index, pos_label=0)
        same(found, {"Class 0, Clf_1": right(y == 0, table[:, 0])})

    @pytest.mark.parametrize("index", [0, 1, 2])
    def test_class_index_with_three_classes(self, three, index):
        y, table = three
        name, score = "abc"[index], table[:, index]
        want = {
            f"Not {name}, Clf_1": right(y != index, 1 - score),
            f"Class {name}, Clf_1": right(y == index, score),
        }
        options = {"class_index": index, "class_names": list("abc")}
        for labels in (y, np.eye(3, dtype=int)[y]):
            found = curves(labels, [table], to_plot_class_index=None, **options)
            same(found, want)
        found = curves(y, [score], **options)
        same(found, {f"Class {name}, Clf_1": want[f"Class {name}, Clf_1"]})


class TestNoEmptyPlotInSilence:
    def test_two_classes_and_three_columns(self, two):
        y, table = two
        wide = np.column_stack([table / 2, np.full(len(y), 0.5)])
        with pytest.raises(ValueError, match="2 classes .* 3 columns"):
            plot_calibration(y, [wide])

    def test_the_second_model_does_not_fit(self, two, three):
        y, table = two
        with pytest.raises(ValueError, match="2 classes .* 3 columns"):
            plot_calibration(y, [table, three[1][:600]])

    def test_three_classes_and_one_column(self, three):
        y, table = three
        with pytest.raises(ValueError, match="3 classes .* 1 column.*class_index"):
            plot_calibration(y, [table[:, 2]])

    def test_a_class_that_is_missing(self, three):
        y, table = three
        with pytest.raises(ValueError, match="2 classes .* 3 columns"):
            plot_calibration(y[y < 2], [table[y < 2]])

    def test_a_table_without_one_column(self, three):
        """`class_index` would take the column of another class."""
        y, table = three
        for index in (None, 0, 1):
            with pytest.raises(ValueError, match="3 classes .* 2 columns"):
                plot_calibration(y, [table[:, 1:]], class_index=index)

    def test_a_class_that_is_missing_with_class_index(self):
        table = np.random.default_rng(0).dirichlet([1, 1, 1, 1], 90)
        y = np.tile([0, 2, 3], 30)
        with pytest.raises(ValueError, match="3 classes .* 4 columns"):
            plot_calibration(y, [table], class_index=1)

    @pytest.mark.parametrize("missing", [0, 1, 2])
    def test_the_advice_for_two_classes_gives_the_right_curve(self, three, missing):
        """A class of the model has no row: the error says what to give."""
        y, table = three
        y, table = y[y != missing], table[y != missing]
        words = np.array(["a", "b", "c"])[y]
        with pytest.raises(ValueError, match="one column.* `pos_label`") as error:
            plot_calibration(words, [table])
        assert "class_index" not in str(error.value)
        for column, name in enumerate("abc"):
            if column != missing:
                assert name in str(error.value).split("(")[1].split(")")[0]
                found = curves(words, [table[:, column]], pos_label=name)
                want = right(y == column, table[:, column])
                same(found, {f"Class {name}, Clf_1": want})

    def test_the_advice_for_more_classes_gives_the_right_curve(self):
        """The place in the list of the error is not the number of the column."""
        table = np.random.default_rng(0).dirichlet([1, 2, 3, 4], 900)
        y = np.tile([0, 2, 3], 300)
        listed = r"3 classes \(0, 2, 3\).*`class_index` the place"
        with pytest.raises(ValueError, match=listed):
            plot_calibration(y, [table])
        for place, column in enumerate([0, 2, 3]):
            found = curves(y, [table[:, column]], class_index=place)
            want = right(y == column, table[:, column])
            same(found, {f"Class {column}, Clf_1": want})

    def test_the_names_are_those_of_the_classes_that_are_there(self):
        """The model knows four classes, and the data have three of them."""
        table = np.random.default_rng(0).dirichlet([1, 2, 3, 4], 900)
        y = np.tile([0, 2, 3], 300)
        with pytest.raises(ValueError, match="3 classes .* 4 columns"):
            plot_calibration(y, [table], class_names=list("abcd"))
        for place, column in enumerate([0, 2, 3]):
            options = {"class_index": place}
            with pytest.raises(ValueError, match="one name for each of the 3 classes"):
                names = list("abcd")
                plot_calibration(y, [table[:, column]], class_names=names, **options)
            names = list("acd")
            found = curves(y, [table[:, column]], class_names=names, **options)
            want = right(y == column, table[:, column])
            same(found, {f"Class {names[place]}, Clf_1": want})

    @pytest.mark.parametrize("index", [2, 7, -1])
    def test_class_index_is_no_class_of_two(self, two, index):
        y, table = two
        for labels in (y, np.eye(2, dtype=int)[y]):
            for scores in (table, table[:, 1]):
                with pytest.raises(ValueError, match="class_index.* between 0 and 1"):
                    plot_calibration(labels, [scores], class_index=index)

    def test_one_column_with_class_index_0_of_two_classes(self, two):
        """One column is that of the second class, and 0 names the first."""
        y, table = two
        words = np.array(["no", "yes"])[y]
        for scores in (table[:, 0], table[:, :1]):
            with pytest.raises(ValueError, match="both columns.*`pos_label='no'`"):
                plot_calibration(words, [scores], class_index=0)
            want = {"Class no, Clf_1": right(y == 0, table[:, 0])}
            same(curves(words, [scores], pos_label="no"), want)
            same(curves(words, [scores], pos_label="no", class_index=0), want)
        with pytest.raises(ValueError, match="both columns") as error:
            plot_calibration(np.eye(2, dtype=int)[y], [table[:, 0]], class_index=0)
        assert "pos_label" not in str(error.value)
        with pytest.raises(ValueError, match="`pos_label=0`"):
            plot_calibration(y, [table[:, 0]], class_index=0)
        found = curves(words, [table[:, 1]], class_index=1)
        same(found, {"Class yes, Clf_1": right(y == 1, table[:, 1])})

    def test_a_table_of_labels_can_have_a_class_without_a_row(self, three):
        y, table = three
        y, table = y[y != 2], table[y != 2]
        found = curves(np.eye(3, dtype=int)[y], [table], to_plot_class_index=[0, 1])
        want = [right(y == i, table[:, i]) for i in range(2)]
        same(found, {"Class 0, Clf_1": want[0], "Class 1, Clf_1": want[1]})

    def test_the_error_does_not_list_hundreds_of_labels(self):
        y = np.arange(300)
        with pytest.raises(ValueError, match=r"300 classes \(0, 1, .*, 9, \.\.\.\)"):
            plot_calibration(y, [np.full((300, 2), 0.5)])

    def test_nothing_is_drawn_when_one_model_does_not_fit(self, two, three):
        y, table = two
        _fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="3 columns"):
            plot_calibration(y, [table, three[1][:600]], ax=ax)
        assert not ax.get_lines()
        plt.close("all")

    @pytest.mark.parametrize("index", [2, -1, [7, 9], []])
    def test_no_curve_has_this_number(self, two, index):
        y, table = two
        with pytest.raises(ValueError, match="to_plot_class_index.* 0 to 1"):
            plot_calibration(y, [table], to_plot_class_index=index)

    def test_a_number_too_much_is_still_ignored(self, two):
        y, table = two
        found = curves(y, [table], to_plot_class_index=[1, 7])
        same(found, {"Class 1, Clf_1": right(y, table[:, 1])})

    def test_no_model(self, two):
        with pytest.raises(ValueError, match="at least one model"):
            plot_calibration(two[0], [])

    def test_a_wrong_number_of_names(self, two):
        y, table = two
        with pytest.raises(ValueError, match="one name for each of the 2 classes"):
            plot_calibration(y, [table], class_names=["only one"])

    def test_class_index_out_of_range(self, three):
        y, table = three
        with pytest.raises(ValueError, match="class_index 3 out of bounds"):
            plot_calibration(y, [table], class_index=3)
