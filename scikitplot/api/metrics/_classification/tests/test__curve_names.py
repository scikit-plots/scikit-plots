# scikitplot/api/metrics/_classification/tests/test__curve_names.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""What the legend calls the curves."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from .._curve_names import curve_names, curve_names_decorator

THREE = ["cat", "dog", "owl", "dog"]
WIDE = np.full((4, 3), 1 / 3)
NAMES = ["Cat", "Dog", "Owl"]


@pytest.mark.parametrize(
    ("y_true", "expected"),
    [
        (THREE, ["Class cat", "Class dog", "Class owl"]),
        ([30, 10, 20, 10], ["Class 10", "Class 20", "Class 30"]),
        ([True, False, True, False], ["Class False", "Class True"]),
        ([0, "a", 0, "a"], ["Class 0", "Class a"]),
    ],
)
def test_without_names_the_labels_of_the_data_are_shown(y_true, expected):
    assert curve_names(y_true, [0.1, 0.2, 0.3, 0.4]) == expected


@pytest.mark.parametrize("kind", [list, tuple, np.array, iter])
def test_the_given_names_are_shown(kind):
    names = curve_names(THREE, WIDE, kind(NAMES))
    assert names == ["Class Cat", "Class Dog", "Class Owl"]


@pytest.mark.parametrize("index", [0, 1, 2, np.int64(2)])
def test_one_class_against_all_others(index):
    assert curve_names(THREE, WIDE, NAMES, index) == [
        f"Not {NAMES[index]}",
        f"Class {NAMES[index]}",
    ]


def test_one_class_against_all_others_without_names():
    assert curve_names(THREE, WIDE, class_index=2) == ["Not owl", "Class owl"]
    assert curve_names(THREE, [0.1, 0.2, 0.3, 0.4], class_index=2) == [
        "Not owl",
        "Class owl",
    ]


@pytest.mark.parametrize("index", [None, 0, 1])
@pytest.mark.parametrize(
    "scores", [[0.1, 0.9], [[0.1], [0.9]], [[0.9, 0.1], [0.1, 0.9]]]
)
def test_two_classes_keep_both_curves(scores, index):
    assert curve_names(["no", "yes"], scores, class_index=index) == [
        "Class no",
        "Class yes",
    ]
    assert curve_names([0, 1], scores, ["no", "yes"], index) == [
        "Class no",
        "Class yes",
    ]


@pytest.mark.parametrize(
    "names", [[], ["Cat"], NAMES[:2], [*NAMES, "Fox"], "Cat", "abc"]
)
@pytest.mark.parametrize("scores", [WIDE, WIDE[:, 0]])
def test_a_wrong_number_of_names_is_told(names, scores):
    with pytest.raises(ValueError, match="one name for each of the 3 classes"):
        curve_names(THREE, scores, names)


@pytest.mark.parametrize(
    "names", [dict(enumerate(NAMES)), set(NAMES), frozenset(NAMES)]
)
def test_names_without_an_order_are_refused(names):
    with pytest.raises(TypeError, match=f"got a {type(names).__name__}"):
        curve_names(THREE, WIDE, names)


def test_the_values_of_a_dict_are_names():
    names = curve_names(THREE, WIDE, dict(enumerate(NAMES)).values())
    assert names == ["Class Cat", "Class Dog", "Class Owl"]


TABLE = np.eye(3, dtype=int)[[0, 1, 2, 1]]


@pytest.mark.parametrize("kind", [np.array, np.ndarray.tolist, pd.DataFrame])
def test_a_table_of_zeros_and_ones_has_only_numbers(kind):
    assert curve_names(kind(TABLE), WIDE) == ["Class 0", "Class 1", "Class 2"]
    assert curve_names(kind(TABLE), WIDE, NAMES) == [
        "Class Cat",
        "Class Dog",
        "Class Owl",
    ]
    two = TABLE[:, :2] == 1
    assert curve_names(two, WIDE[:, :2]) == ["Class 0", "Class 1"]


def test_a_table_of_labels_says_how_many_classes_there_are():
    # That the scores do not fit is said by the check of the scores, not here.
    assert curve_names(TABLE, WIDE[:, 0]) == ["Class 0", "Class 1", "Class 2"]
    assert curve_names(TABLE, WIDE[:, 0], NAMES) == [
        "Class Cat",
        "Class Dog",
        "Class Owl",
    ]


def test_one_column_of_labels_and_one_of_scores_are_the_second_class():
    y_true, scores = np.array([["no"], ["yes"]]), np.array([[0.1], [0.9]])
    assert curve_names(y_true, scores) == ["Class yes"]
    assert curve_names(y_true, scores, ["No", "Yes"]) == ["Class Yes"]


MISSING = ["dog", "owl", "dog", "owl"]


def test_the_names_count_when_a_class_is_missing_in_the_data():
    assert curve_names(MISSING, WIDE, NAMES) == ["Class Cat", "Class Dog", "Class Owl"]
    assert curve_names(MISSING, WIDE, NAMES, 2) == ["Not Owl", "Class Owl"]
    # One column of scores does not say that there are three classes. The names do.
    assert curve_names(MISSING, WIDE[:, 0], NAMES, 2) == ["Not Owl", "Class Owl"]
    with pytest.raises(ValueError, match="each of the 2 classes, got 3"):
        curve_names(MISSING, WIDE[:, 0], NAMES)
    with pytest.raises(ValueError, match="each of the 2 classes, got 3"):
        curve_names(MISSING, WIDE[:, 0], NAMES, 3)
    with pytest.raises(ValueError, match="each of the 3 classes, got 2"):
        curve_names(THREE, WIDE[:, 0], NAMES[:2], 1)


def test_labels_do_not_name_columns_when_a_class_is_missing():
    assert curve_names(MISSING, WIDE) == ["Class 0", "Class 1", "Class 2"]
    assert curve_names(MISSING, WIDE, class_index=1) == ["Not 1", "Class 1"]
    assert curve_names(MISSING, WIDE[:, 0], class_index=2) == ["Not 2", "Class 2"]


def test_a_dollar_sign_in_a_label_begins_no_formula():
    assert curve_names(["$0-$50", "more"], [0.1, 0.9]) == [
        r"Class \$0-\$50",
        "Class more",
    ]
    assert curve_names([0, 1], [0.1, 0.9], [r"$\alpha$", "b"]) == [
        r"Class $\alpha$",
        "Class b",
    ]


@pytest.mark.parametrize("index", [-1, 3])
def test_an_index_out_of_range_is_left_to_the_check_of_the_labels(index):
    assert curve_names(THREE, WIDE, NAMES, index) == [
        "Class Cat",
        "Class Dog",
        "Class Owl",
    ]


@curve_names_decorator
def plot(y_true, y_probas, *, class_index=None, class_names=None, **kwargs):
    """Say what arrived."""
    return class_names, kwargs


def test_the_plot_gets_one_text_for_each_curve():
    assert plot(THREE, WIDE) == (["Class cat", "Class dog", "Class owl"], {})
    assert plot(
        y_true=THREE, y_probas=WIDE, class_names=NAMES, class_index=1, lw=2
    ) == (
        ["Not Dog", "Class Dog"],
        {"lw": 2},
    )
    # Names of the helper that the user may have as options of the plot.
    assert plot(THREE, WIDE, func=1, params=2)[1] == {"func": 1, "params": 2}
    assert plot.__doc__ == "Say what arrived."
