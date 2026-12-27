import contextlib
import io
import re
import unittest

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.datasets import load_iris as load_data
from sklearn.linear_model import LogisticRegression

from .._kds import (
    decile_table,
    plot_cumulative_gain,
    plot_ks_statistic,
    plot_lift,
    plot_lift_decile_wise,
    print_labels,
    report,
)


def convert_labels_into_string(y_true):
    return ["A" if x == 0 else x for x in y_true]


class TestPlotLift(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.X, self.y = load_breast_cancer(return_X_y=True)
        p = np.random.permutation(len(self.X))
        self.X, self.y = self.X[p], self.y[p]

    def tearDown(self):
        plt.close("all")

    def test_string_classes(self):
        np.random.seed(0)
        clf = LogisticRegression()
        clf.fit(self.X, convert_labels_into_string(self.y))
        probas = clf.predict_proba(self.X)
        plot_lift(convert_labels_into_string(self.y), probas, class_index=1)

    # def test_two_classes(self):
    #     np.random.seed(0)
    #     # Test this one on Iris (3 classes)
    #     X, y = load_data(return_X_y=True)
    #     clf = LogisticRegression()
    #     clf.fit(X, y)
    #     probas = clf.predict_proba(X)
    #     self.assertRaises(ValueError, plot_lift, y, probas)

    def test_multi_classes(self):
        np.random.seed(0)
        # Test this one on Iris (3 classes)
        X, y = load_data(return_X_y=True)
        clf = LogisticRegression()
        clf.fit(X, y)
        probas = clf.predict_proba(X)
        plot_lift(y, probas)
        # self.assertRaises(ValueError, plot_lift, y, probas)

    def test_ax(self):
        np.random.seed(0)
        clf = LogisticRegression()
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)

        # Case 1: When ax is not passed, plot_cumulative_gain should return a new Axes object
        fig, ax = plt.subplots(1, 1)
        out_ax = plot_lift(self.y, probas)
        assert ax is not out_ax  # They should not be the same because ax was not passed

        # Case 2: When ax is passed, plot_cumulative_gain should return the same Axes object
        out_ax = plot_lift(self.y, probas, ax=ax)
        assert ax is out_ax  # They should be the same because ax was passed

    def test_array_like(self):
        plot_lift([0, 1], [[0.8, 0.2], [0.2, 0.8]])
        plot_lift([0, "a"], [[0.8, 0.2], [0.2, 0.8]])
        plot_lift(["b", "a"], [[0.8, 0.2], [0.2, 0.8]])

        # # Optionally, you could also add cases for invalid inputs
        # with pytest.raises(ValueError):
        #     plot_cumulative_gain(['a', 'b'], [[0.8, 0.2], [0.2, 0.8]])  # Invalid y_true


class TestPlotCumulativeGain(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.X, self.y = load_breast_cancer(return_X_y=True)
        p = np.random.permutation(len(self.X))
        self.X, self.y = self.X[p], self.y[p]

    def tearDown(self):
        plt.close("all")

    def test_string_classes(self):
        np.random.seed(0)
        clf = LogisticRegression()
        clf.fit(self.X, convert_labels_into_string(self.y))
        probas = clf.predict_proba(self.X)
        plot_cumulative_gain(convert_labels_into_string(self.y), probas)

    def test_multi_classes(self):
        np.random.seed(0)
        # Test this one on Iris (3 classes)
        X, y = load_data(return_X_y=True)
        clf = LogisticRegression()
        clf.fit(X, y)
        probas = clf.predict_proba(X)
        plot_cumulative_gain(y, probas)
        # self.assertRaises(ValueError, plot_cumulative_gain, y, probas)

    def test_ax(self):
        np.random.seed(0)
        clf = LogisticRegression()
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)

        # Case 1: When ax is not passed, plot_cumulative_gain should return a new Axes object
        fig, ax = plt.subplots(1, 1)
        out_ax = plot_cumulative_gain(self.y, probas)
        assert ax is not out_ax  # They should not be the same because ax was not passed

        # Case 2: When ax is passed, plot_cumulative_gain should return the same Axes object
        out_ax = plot_cumulative_gain(self.y, probas, ax=ax)
        assert ax is out_ax  # They should be the same because ax was passed

    def test_array_like(self):
        plot_cumulative_gain([0, 1], [[0.8, 0.2], [0.2, 0.8]])
        plot_cumulative_gain([0, "a"], [[0.8, 0.2], [0.2, 0.8]])
        plot_cumulative_gain(["b", "a"], [[0.8, 0.2], [0.2, 0.8]])

        # Optionally, you could also add cases for invalid inputs
        # with pytest.raises(ValueError):
        #     plot_cumulative_gain(['a', 'b'], [[0.8, 0.2], [0.2, 0.8]])  # Invalid y_true


class TestPlotKSStatistic(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.X, self.y = load_breast_cancer(return_X_y=True)
        p = np.random.permutation(len(self.X))
        self.X, self.y = self.X[p], self.y[p]

    def tearDown(self):
        plt.close("all")

    def test_string_classes(self):
        np.random.seed(0)
        clf = LogisticRegression()
        clf.fit(self.X, convert_labels_into_string(self.y))
        probas = clf.predict_proba(self.X)
        plot_ks_statistic(convert_labels_into_string(self.y), probas)

    def test_multi_classes(self):
        np.random.seed(0)
        # Test this one on Iris (3 classes)
        X, y = load_data(return_X_y=True)
        clf = LogisticRegression()
        clf.fit(X, y)
        probas = clf.predict_proba(X)
        # self.assertRaises(ValueError, plot_ks_statistic, y, probas)

    def test_ax(self):
        np.random.seed(0)
        clf = LogisticRegression()
        clf.fit(self.X, self.y)
        probas = clf.predict_proba(self.X)

        # Case 1: When ax is not passed, plot_cumulative_gain should return a new Axes object
        fig, ax = plt.subplots(1, 1)
        out_ax = plot_ks_statistic(self.y, probas)
        assert ax is not out_ax  # They should not be the same because ax was not passed

        # Case 2: When ax is passed, plot_cumulative_gain should return the same Axes object
        out_ax = plot_ks_statistic(self.y, probas, ax=ax)
        assert ax is out_ax  # They should be the same because ax was passed

    def test_array_like(self):
        plot_ks_statistic([0, 1], [[0.8, 0.2], [0.2, 0.8]])
        plot_ks_statistic([0, "a"], [[0.8, 0.2], [0.2, 0.8]])
        plot_ks_statistic(["b", "a"], [[0.8, 0.2], [0.2, 0.8]])

        # Optionally, you could also add cases for invalid inputs
        # with pytest.raises(ValueError):
        #     plot_cumulative_gain(['a', 'b'], [[0.8, 0.2], [0.2, 0.8]])  # Invalid y_true


class TestOwnFigure(unittest.TestCase):
    """A plot writes only on the axes that it gets, whichever figure is current."""

    def tearDown(self):
        plt.close("all")

    def test_title_names_and_grid_are_on_the_given_axes(self):
        y = np.arange(200) % 2
        p = np.clip(y * 0.3 + np.random.RandomState(0).rand(200) * 0.7, 0, 1)
        scores = np.c_[1 - p, p]
        for plot, title, name in (
            (plot_lift, "Lift Curves", "Lift"),
            (plot_lift_decile_wise, "Decile-wise Lift Plot", "Lift @ Decile"),
            (plot_cumulative_gain, "Cumulative Gain Plot", "% Resonders"),
            (plot_ks_statistic, "KS Statistic Plot", "% Resonders"),
        ):
            with self.subTest(plot.__name__):
                _, mine = plt.subplots()
                _, other = plt.subplots()  # current
                before = other.get_title(), other.get_xlabel(), other.get_ylabel()
                plot(y, scores, ax=mine)
                self.assertEqual(
                    (mine.get_title(), mine.get_xlabel(), mine.get_ylabel()),
                    (title, "Deciles", name),
                )
                self.assertTrue(mine.get_xgridlines()[0].get_visible())
                self.assertEqual(
                    (other.get_title(), other.get_xlabel(), other.get_ylabel()), before
                )
                self.assertFalse(other.get_xgridlines()[0].get_visible())

    def test_all_four_plots_of_the_report_have_their_title(self):
        y = np.arange(200) % 2
        p = np.clip(y * 0.3 + np.random.RandomState(0).rand(200) * 0.7, 0, 1)
        report(y, np.c_[1 - p, p])
        axes = plt.gcf().axes
        self.assertEqual(
            [ax.get_title() for ax in axes],
            [
                "Lift Curves",
                "Decile-wise Lift Plot",
                "Cumulative Gain Plot",
                "KS Statistic Plot",
            ],
        )
        self.assertEqual({ax.get_xlabel() for ax in axes}, {"Deciles"})


class TestSelectionIsForwarded(unittest.TestCase):
    """Every plot and ``report`` builds its table with the caller's selection.

    The plots used to call ``decile_table(y_true, y_score)``, so
    ``class_index`` and ``pos_label`` never reached it: ``plot_lift(...,
    class_index=0)`` drew the table of class 1. ``report`` also passed
    ``round_decimal`` (which ``decile_table`` swallows in ``**kwargs``)
    instead of ``digits``.
    """

    def setUp(self):
        rng = np.random.default_rng(0)
        self.y = rng.integers(0, 2, 400)
        p1 = rng.random(400)
        self.P = np.c_[1 - p1, p1]
        self.seen = []
        from .. import _kds

        self._kds = _kds
        self._orig = _kds.decile_table

        def spy(*args, **kwargs):
            table = self._orig(*args, **kwargs)
            self.seen.append(table)
            return table

        _kds.decile_table = spy

    def tearDown(self):
        self._kds.decile_table = self._orig
        plt.close("all")

    def _expected(self, **kwargs):
        return self._orig(self.y, self.P, **kwargs)["lift"].tolist()

    def test_each_plot_uses_the_requested_class(self):
        for plot in (plot_lift, plot_lift_decile_wise, plot_cumulative_gain, plot_ks_statistic):
            with self.subTest(plot=plot.__name__):
                self.seen.clear()
                plot(self.y, self.P, class_index=0)
                self.assertEqual(self.seen[0]["lift"].tolist(), self._expected(class_index=0))
                self.assertNotEqual(self._expected(class_index=0), self._expected(class_index=1))

    def test_report_forwards_selection_and_digits(self):
        self.seen.clear()
        table = report(self.y, self.P, class_index=0, digits=2)
        self.assertEqual(table["lift"].tolist(), self._expected(class_index=0, digits=2))
        self.assertTrue(all(round(v, 2) == v for v in table["lift"]))
        # the four panels were drawn from the same selection
        for drawn in self.seen[1:]:
            self.assertEqual(drawn["lift"].tolist(), self._expected(class_index=0))


class TestUnknownKeywordsWarn(unittest.TestCase):
    """decile_table used to swallow any keyword.

    report's round_decimal went unnoticed for that reason, and sample_weight
    gave a silently unweighted table.
    """

    def setUp(self):
        rng = np.random.default_rng(1)
        self.y = rng.integers(0, 2, 200)
        self.p = rng.random(200)

    def test_unknown_keyword_warns_and_table_is_unchanged(self):
        from .._kds import decile_table

        plain = decile_table(self.y, self.p)
        for extra in ({"round_decimal": 2}, {"sample_weight": np.ones(200)}, {"labels": [0, 1]}):
            with self.subTest(extra=sorted(extra)):
                with self.assertWarnsRegex(UserWarning, "decile_table ignores"):
                    table = decile_table(self.y, self.p, **extra)
                self.assertTrue(table.equals(plain))

    def test_known_options_do_not_warn(self):
        import warnings as _w

        from .._kds import decile_table

        with _w.catch_warnings():
            _w.simplefilter("error", UserWarning)
            decile_table(self.y, self.p, digits=2, change_deciles=5, class_index=1)


class TestPrintLabels(unittest.TestCase):
    """``print_labels`` explains the columns that the table has, and no other.

    The text is written by hand. It kept three names (``cnt_events``,
    ``cum_events``, ``cum_events_pct``) that the table does not have, left four
    columns out, and called ``prob_max`` the minimum.
    """

    def setUp(self):
        self.y = np.arange(20) % 2
        self.p = np.linspace(0.99, 0.01, 20)
        self.table = decile_table(self.y, self.p)
        self.text = self._printed(print_labels)
        # the first line is the title, the second is empty
        lines = self.text.splitlines()[2:]
        self.explained = [tuple(part.strip() for part in line.split(":", 1)) for line in lines]

    @staticmethod
    def _printed(func, *args, **kwargs):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            func(*args, **kwargs)
        return out.getvalue()

    def test_one_line_for_each_column_in_the_order_of_the_table(self):
        self.assertEqual([name for name, _ in self.explained], list(self.table.columns))
        for name, meaning in self.explained:
            with self.subTest(name=name):
                self.assertTrue(meaning)

    def test_a_name_used_in_a_meaning_is_explained_too(self):
        # resp_rate is explained with cnt_resp and cnt_cust
        names = {name for name, _ in self.explained}
        for name, meaning in self.explained:
            with self.subTest(name=name):
                self.assertLessEqual(set(re.findall(r"[a-z]+(?:_[a-z]+)+", meaning)), names)

    def test_the_words_say_what_the_columns_hold(self):
        meaning = dict(self.explained)
        self.assertTrue((self.table["prob_min"] < self.table["prob_max"]).all())
        self.assertIn("Minimum", meaning["prob_min"])
        self.assertIn("Maximum", meaning["prob_max"])
        self.assertEqual(self.table["decile"].iloc[self.table["prob_avg"].argmax()], 1)
        self.assertIn("1 has the highest probabilities", meaning["decile"])

    def test_feature_infos_prints_the_same_text(self):
        self.assertEqual(self._printed(decile_table, self.y, self.p, feature_infos=True), self.text)
        self.assertEqual(self._printed(decile_table, self.y, self.p), "")


class TestRandomColumnFollowsTheGroups(unittest.TestCase):
    """``cnt_resp_rndm`` is what a random choice finds in a group of this size.

    It was the number of positives divided by the number of deciles: the same
    for each group, also when the groups have different sizes, and too small in
    total when there are fewer rows than deciles.
    """

    @staticmethod
    def _data(rows):
        return np.arange(rows) % 2, np.linspace(0.99, 0.01, rows)

    def test_it_is_the_share_of_positives_times_the_rows_of_the_group(self):
        for rows in (5, 25, 100):
            for deciles in (3, 7, 10):
                with self.subTest(rows=rows, deciles=deciles):
                    y, p = self._data(rows)
                    table = decile_table(y, p, change_deciles=deciles)
                    np.testing.assert_allclose(table["cnt_resp_rndm"], table["cnt_cust"] * y.mean())
                    self.assertAlmostEqual(table["cnt_resp_rndm"].sum(), y.sum())

    def test_groups_of_one_size_keep_their_exact_values(self):
        for rows, positives, deciles in ((100, 33, 10), (21, 10, 7), (30, 1, 3)):
            with self.subTest(rows=rows, positives=positives, deciles=deciles):
                y = (np.arange(rows) < positives).astype(int)
                table = decile_table(y, self._data(rows)[1], change_deciles=deciles)
                self.assertEqual(set(table["cnt_cust"]), {rows / deciles})
                self.assertEqual(set(table["cnt_resp_rndm"]), {positives / deciles})

    def test_fewer_rows_than_deciles_keep_the_names_of_the_groups(self):
        table = decile_table(*self._data(5))
        self.assertEqual(table["decile"].tolist(), [1, 3, 5, 7, 9])
        np.testing.assert_allclose(table["cnt_resp_rndm"], [0.4] * 5)

    def test_the_plot_shows_the_rate_of_the_group_against_the_rate_of_all(self):
        y, p = self._data(25)
        table = decile_table(y, p)
        _, ax = plt.subplots()
        self.addCleanup(plt.close, "all")
        plot_lift_decile_wise(y, p, ax=ax)
        drawn = ax.get_lines()[0].get_ydata()
        np.testing.assert_allclose(drawn, table["resp_rate"] / (100 * y.mean()), rtol=1e-6)


class TestWithoutSeaborn(unittest.TestCase):
    """scikitplot.decile works without seaborn, a dependency of the core extra only."""

    def test_import_and_table_with_seaborn_blocked(self):
        import pathlib
        import subprocess
        import sys

        probe = (
            "import sys\n"
            "sys.modules['seaborn'] = None\n"
            "import numpy as np\n"
            "import scikitplot.decile\n"
            "from scikitplot.decile.kds import decile_table\n"
            "rng = np.random.default_rng(0)\n"
            "t = decile_table(rng.integers(0, 2, 100), rng.random(100))\n"
            "assert len(t) == 10, len(t)\n"
            "assert 'scikitplot.externals._seaborn' not in sys.modules\n"
        )
        root = pathlib.Path(__file__).resolve().parents[4]
        r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=str(root))
        self.assertEqual(r.returncode, 0, r.stderr[-800:])

    def test_include_groups_follows_the_pandas_version(self):
        from unittest import mock

        from .. import _kds

        with mock.patch.object(_kds.pd, "__version__", "2.1.4"):
            self.assertEqual(_kds._groupby_apply_include_groups(False), {})
        with mock.patch.object(_kds.pd, "__version__", "2.2.0"):
            self.assertEqual(_kds._groupby_apply_include_groups(False), {"include_groups": False})
