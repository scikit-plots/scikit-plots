# scikitplot/utils/tests/test__encode.py
#
# fmt: off
# ruff: noqa
# ruff: noqa: PGH004
# flake8: noqa
# pylint: skip-file
# mypy: ignore-errors
# type: ignore
#
# The tests up to the first section rule were copied from the scikit-learn
# project, unchanged but for the import line.
# https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/utils/tests/test_encode.py
# Source: scikit-learn main, commit 5f8d767e (2026-12-03).
#
# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause

import pickle

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from .._encode import _encode, _encode_labels, _get_counts, _unique


@pytest.mark.parametrize(
    "values, expected",
    [
        (np.array([2, 1, 3, 1, 3], dtype="int64"), np.array([1, 2, 3], dtype="int64")),
        (
            np.array([2, 1, np.nan, 1, np.nan], dtype="float32"),
            np.array([1, 2, np.nan], dtype="float32"),
        ),
        (
            np.array(["b", "a", "c", "a", "c"], dtype=object),
            np.array(["a", "b", "c"], dtype=object),
        ),
        (
            np.array(["b", "a", None, "a", None], dtype=object),
            np.array(["a", "b", None], dtype=object),
        ),
        (np.array(["b", "a", "c", "a", "c"]), np.array(["a", "b", "c"])),
    ],
    ids=["int64", "float32-nan", "object", "object-None", "str"],
)
@pytest.mark.parametrize("encode", [_encode, _encode_labels])
def test_encode_util(values, expected, encode):
    uniques = _unique(values)
    assert_array_equal(uniques, expected)

    result, encoded = _unique(values, return_inverse=True)
    assert_array_equal(result, expected)
    assert_array_equal(encoded, np.array([1, 0, 2, 0, 2]))

    encoded = encode(values, uniques=uniques)
    assert_array_equal(encoded, np.array([1, 0, 2, 0, 2]))

    result, counts = _unique(values, return_counts=True)
    assert_array_equal(result, expected)
    assert_array_equal(counts, np.array([2, 1, 2]))

    result, encoded, counts = _unique(values, return_inverse=True, return_counts=True)
    assert_array_equal(result, expected)
    assert_array_equal(encoded, np.array([1, 0, 2, 0, 2]))
    assert_array_equal(counts, np.array([2, 1, 2]))


def test_encode_unknown_values():
    uniques = np.array([1, 2, 3])
    values = np.array([1, 2, 3, 4])

    encoded, diff = _encode(values, uniques=uniques, return_diff=True)
    assert_array_equal(encoded, [0, 1, 2, -1])
    assert_array_equal(diff, [4])

    uniques = np.array(["a", "b", "c"], dtype=object)
    values = np.array(["a", "b", "c", "d"], dtype=object)

    encoded, diff = _encode(values, uniques=uniques, return_diff=True)
    assert_array_equal(encoded, [0, 1, 2, -1])
    assert_array_equal(diff, ["d"])


@pytest.mark.parametrize("missing_value", [None, np.nan, float("nan")])
def test_encode_unknown_missing_values(missing_value):
    values = np.array(["d", "c", "a", "b", missing_value], dtype=object)
    uniques = np.array(["c", "a", "b", missing_value], dtype=object)

    encoded, diff = _encode(values, uniques=uniques, return_diff=True)
    assert_array_equal(encoded, [-1, 0, 1, 2, 3])
    assert_array_equal(diff, ["d"])

    values = np.array(["d", "c", "a", "b", missing_value], dtype=object)
    uniques = np.array(["c", "a", "b"], dtype=object)

    encoded, diff = _encode(values, uniques=uniques, return_diff=True)
    assert_array_equal(encoded, [-1, 0, 1, 2, -1])
    assert_array_equal(diff[:-1], ["d"])
    if missing_value is None:
        assert diff[-1] is None
    else:
        assert np.isnan(diff[-1])

    values = np.array(["a", missing_value], dtype=object)
    uniques = np.array(["a", "b", "z"], dtype=object)

    encoded, diff = _encode(values, uniques=uniques, return_diff=True)
    assert_array_equal(encoded, [0, -1])
    if missing_value is None:
        assert diff[0] is None
    else:
        assert np.isnan(diff[0])


def test_encode_labels_unknown_values():
    with pytest.raises(ValueError, match="y contains previously unseen labels"):
        _encode_labels(np.array([1, 2, 4]), uniques=np.array([1, 2, 3]))


@pytest.mark.parametrize("missing_value", [np.nan, None, float("nan")])
def test_unique_util_missing_values_objects(missing_value):
    # check for _unique and _encode with missing values with object dtypes
    values = np.array(["a", "c", "c", missing_value, "b"], dtype=object)
    expected_uniques = np.array(["a", "b", "c", missing_value], dtype=object)

    uniques = _unique(values)

    if missing_value is None:
        assert_array_equal(uniques, expected_uniques)
    else:  # missing_value == np.nan
        assert_array_equal(uniques[:-1], expected_uniques[:-1])
        assert np.isnan(uniques[-1])

    encoded = _encode(values, uniques=uniques)
    assert_array_equal(encoded, np.array([0, 2, 2, 3, 1]))


def test_encode_uniques_survive_pickle():
    # Ensure that encoding is unaffected by whether np.nan values in uniques
    # have previously gone through a pickle round trip or not.
    values = np.array(["a", "c", np.nan, "b"], dtype=object)
    uniques = pickle.loads(pickle.dumps(_unique(values)))
    assert_array_equal(_encode(values, uniques=uniques), [0, 2, 3, 1])


def test_unique_util_missing_values_numeric():
    # Check missing values in numerical values
    values = np.array([3, 1, np.nan, 5, 3, np.nan], dtype=float)
    expected_uniques = np.array([1, 3, 5, np.nan], dtype=float)
    expected_inverse = np.array([1, 0, 3, 2, 1, 3])

    uniques = _unique(values)
    assert_array_equal(uniques, expected_uniques)

    uniques, inverse = _unique(values, return_inverse=True)
    assert_array_equal(uniques, expected_uniques)
    assert_array_equal(inverse, expected_inverse)

    encoded = _encode(values, uniques=uniques)
    assert_array_equal(encoded, expected_inverse)


def test_unique_util_with_all_missing_values():
    # test for all types of missing values for object dtype
    values = np.array([np.nan, "a", "c", "c", None, float("nan"), None], dtype=object)

    uniques = _unique(values)
    assert_array_equal(uniques[:-1], ["a", "c", None])
    # last value is nan
    assert np.isnan(uniques[-1])

    expected_inverse = [3, 0, 1, 1, 2, 3, 2]
    _, inverse = _unique(values, return_inverse=True)
    assert_array_equal(inverse, expected_inverse)


def test_encode_with_both_missing_values():
    # test for both types of missing values for object dtype
    values = np.array([np.nan, "a", "c", "c", None, np.nan, None], dtype=object)

    encoded, diff = _encode(
        values, uniques=np.array(["a", "c"], dtype=object), return_diff=True
    )
    assert_array_equal(encoded, [-1, 0, 1, 1, -1, -1, -1])
    assert diff[0] is None
    assert np.isnan(diff[1])


NAN1 = float("nan")
NAN2 = float("nan")


@pytest.mark.parametrize(
    "values, uniques, expected_counts",
    [
        (np.array([1] * 10 + [2] * 4 + [3] * 15), np.array([1, 2, 3]), [10, 4, 15]),
        (
            np.array([1] * 10 + [2] * 4 + [3] * 15),
            np.array([1, 2, 3, 5]),
            [10, 4, 15, 0],
        ),
        (
            np.array([np.nan] * 10 + [2] * 4 + [3] * 15),
            np.array([2, 3, np.nan]),
            [4, 15, 10],
        ),
        (
            np.array(["b"] * 4 + ["a"] * 16 + ["c"] * 20, dtype=object),
            ["a", "b", "c"],
            [16, 4, 20],
        ),
        (
            np.array(["b"] * 4 + ["a"] * 16 + ["c"] * 20, dtype=object),
            ["c", "b", "a"],
            [20, 4, 16],
        ),
        (
            np.array([np.nan] * 4 + ["a"] * 16 + ["c"] * 20, dtype=object),
            ["c", np.nan, "a"],
            [20, 4, 16],
        ),
        (
            np.array(["b"] * 4 + ["a"] * 16 + ["c"] * 20, dtype=object),
            ["a", "b", "c", "e"],
            [16, 4, 20, 0],
        ),
    ],
)
def test_get_counts(values, uniques, expected_counts):
    counts = _get_counts(values, uniques)
    assert_array_equal(counts, expected_counts)


def test_get_counts_multiple_nans():
    """
    When both np.nan and float("nan") are present, they get merged into np.nan.
    """
    values = np.array(
        ["a", np.nan, NAN1, np.nan, NAN2, NAN1, np.nan, "a"],
        dtype=object,
    )
    uniques = np.array(["a", np.nan], dtype=object)
    expected_counts = [2, 6]
    assert_array_equal(
        _get_counts(values, uniques, [np.nan, NAN1, NAN2]), expected_counts
    )

    # Now try it via _unique, to make sure this works end-to-end:
    real_uniques, real_counts = _unique(values, return_counts=True)
    # Comparing two arrays with nan fails cause the nans are not equal to
    # themselves. So compare as Python lists:
    assert list(uniques) == list(real_uniques)
    assert_array_equal(real_counts, expected_counts)


# ---------------------------------------------------------------------------
# Unknown values: the cases of the previous _check_unknown tests, kept and
# rewritten to the return_diff contract (diff, and encoded != -1 as the mask)
# ---------------------------------------------------------------------------


def _sorted_known(uniques):
    # The numeric path needs sorted uniques, nan last (np.sort puts it last).
    return np.sort(uniques) if uniques.dtype.kind in "fiub" else uniques


@pytest.mark.parametrize(
    "values, uniques, expected_diff, expected_mask",
    [
        (np.array([1, 2, 3, 4]), np.array([1, 2, 3]), [4], [True, True, True, False]),
        (np.array([2, 1, 4, 5]), np.array([2, 5, 1]), [4], [True, True, False, True]),
        (np.array([2, 1, np.nan]), np.array([2, 5, 1]), [np.nan], [True, True, False]),
        (
            np.array([2, 1, 4, np.nan]),
            np.array([2, 5, 1, np.nan]),
            [4],
            [True, True, False, True],
        ),
        (
            np.array([2, 1, 4, np.nan]),
            np.array([2, 5, 1]),
            [4, np.nan],
            [True, True, False, False],
        ),
        (
            np.array([2, 1, 4, 5]),
            np.array([2, 5, 1, np.nan]),
            [4],
            [True, True, False, True],
        ),
        (
            np.array(["a", "b", "c", "d"], dtype=object),
            np.array(["a", "b", "c"], dtype=object),
            np.array(["d"], dtype=object),
            [True, True, True, False],
        ),
        (
            np.array(["d", "c", "a", "b"], dtype=object),
            np.array(["a", "c", "b"], dtype=object),
            np.array(["d"], dtype=object),
            [False, True, True, True],
        ),
        (
            np.array(["a", "b", "c", "d"]),
            np.array(["a", "b", "c"]),
            np.array(["d"]),
            [True, True, True, False],
        ),
        (
            np.array(["d", "c", "a", "b"]),
            np.array(["a", "c", "b"]),
            np.array(["d"]),
            [False, True, True, True],
        ),
    ],
)
def test_encode_return_diff_and_mask(values, uniques, expected_diff, expected_mask):
    encoded, diff = _encode(values, uniques=_sorted_known(uniques), return_diff=True)
    assert_array_equal(diff, expected_diff)
    assert_array_equal(encoded != -1, expected_mask)


@pytest.mark.parametrize("missing_value", [None, np.nan, float("nan")])
@pytest.mark.parametrize("pickle_uniques", [True, False])
def test_encode_return_diff_missing_values_pickled(missing_value, pickle_uniques):
    # As test_encode_unknown_missing_values, with uniques that may have gone
    # through a pickle round trip (a nan is then a different object).
    def known(*items):
        uniques = np.array(items, dtype=object)
        return pickle.loads(pickle.dumps(uniques)) if pickle_uniques else uniques

    values = np.array(["d", "c", "a", "b", missing_value], dtype=object)
    encoded, diff = _encode(values, uniques=known("c", "a", "b", missing_value), return_diff=True)
    assert_array_equal(diff, ["d"])
    assert_array_equal(encoded != -1, [False, True, True, True, True])

    encoded, diff = _encode(values, uniques=known("c", "a", "b"), return_diff=True)
    assert_array_equal(diff[:-1], ["d"])
    assert diff[-1] is None if missing_value is None else np.isnan(diff[-1])
    assert_array_equal(encoded != -1, [False, True, True, True, False])

    values = np.array(["a", missing_value], dtype=object)
    encoded, diff = _encode(values, uniques=known("a", "b", "z"), return_diff=True)
    assert len(diff) == 1
    assert diff[0] is None if missing_value is None else np.isnan(diff[0])
    assert_array_equal(encoded != -1, [True, False])


# ---------------------------------------------------------------------------
# Same results as scikit-learn's own helpers, with whichever API the
# installed scikit-learn has: _encode(return_diff=...) and _encode_labels
# (scikit-learn main), or _check_unknown and _encode(check_unknown=...)
# (up to 1.9). Skipped only where a helper is absent.
# ---------------------------------------------------------------------------

_INPUTS = [
    # (values, known): known values are unique and sorted where numeric
    (np.array([3, 1, 2, 3, 1]), np.array([1, 2, 3])),
    (np.array([3, 1, 4, 5]), np.array([1, 2, 3])),
    (np.array([0.5, np.nan, 1.5, np.nan, 0.5]), np.array([0.5, 1.5, np.nan])),
    (np.array([0.5, np.nan, 2.5]), np.array([0.5, 1.5])),
    (np.array([0.5, np.nan, np.nan]), np.array([0.5])),
    (np.array([True, False, True]), np.array([False, True])),
    (np.array(["b", "a", "c", "a"]), np.array(["a", "b", "c"])),
    (np.array(["b", "z", "a"]), np.array(["a", "b"])),
    (np.array(["y", "b", "z", "x"]), np.array(["a", "b"])),
    (np.array(["b", None, "a", None], dtype=object), np.array(["a", "b", None], dtype=object)),
    (np.array(["b", np.nan, "a", None], dtype=object), np.array(["a", "b"], dtype=object)),
    (np.array(["b", np.nan, "a"], dtype=object), np.array(["a", "b", np.nan], dtype=object)),
    (np.array(["a", 1], dtype=object), np.array(["a"], dtype=object)),
    (np.array([], dtype=float), np.array([1.0])),
]


def _sklearn_encode():
    try:
        from sklearn.utils import _encode as sk  # noqa: PLC0415
    except ImportError:
        pytest.skip("this scikit-learn has no sklearn.utils._encode")
    return sk


def _helper(sk, name):
    if not hasattr(sk, name):
        pytest.skip(f"this scikit-learn has no {name}")
    return getattr(sk, name)


def _new_api(sk):
    # scikit-learn main: _encode_labels exists and _check_unknown is gone.
    return hasattr(sk, "_encode_labels")


def _same(a, b):
    if isinstance(a, tuple):
        assert isinstance(b, tuple) and len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
        return
    a_arr, b_arr = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    assert a_arr.shape == b_arr.shape
    for x, y in zip(a_arr.ravel().tolist(), b_arr.ravel().tolist()):
        both_nan = isinstance(x, float) and isinstance(y, float) and x != x and y != y
        assert both_nan or (x is None and y is None) or x == y, (a, b)


def _outcome(call):
    """The result of *call*, or the type of the exception it raises."""
    try:
        return ("value", call())
    except Exception as exc:  # noqa: BLE001 - compared, not handled
        return ("raises", type(exc))


def _same_outcome(ours, theirs):
    assert ours[0] == theirs[0], (ours, theirs)
    if ours[0] == "raises":
        assert ours[1] is theirs[1]
    else:
        _same(ours[1], theirs[1])


@pytest.mark.parametrize(("values", "known"), _INPUTS)
@pytest.mark.parametrize(("inverse", "counts"), [(False, False), (True, False), (False, True), (True, True)])
def test_unique_matches_sklearn(values, known, inverse, counts):
    sk_unique = _helper(_sklearn_encode(), "_unique")
    _same_outcome(
        _outcome(lambda: _unique(values, return_inverse=inverse, return_counts=counts)),
        _outcome(lambda: sk_unique(values, return_inverse=inverse, return_counts=counts)),
    )


@pytest.mark.parametrize(("values", "known"), _INPUTS)
def test_unknown_values_match_sklearn(values, known):
    # The unknown values and the mask of known ones. scikit-learn up to 1.9
    # lists a nan once per nan and in set order: compared as a set of reprs.
    sk = _sklearn_encode()
    ours = _outcome(lambda: _encode(values, uniques=known, return_diff=True))
    if _new_api(sk):
        _same_outcome(ours, _outcome(lambda: sk._encode(values, uniques=known, return_diff=True)))
        return
    sk_check_unknown = _helper(sk, "_check_unknown")
    theirs = _outcome(lambda: sk_check_unknown(values, known, return_mask=True))
    assert ours[0] == theirs[0], (ours, theirs)
    if ours[0] == "value":
        (encoded, diff), (sk_diff, sk_mask) = ours[1], theirs[1]
        assert set(map(repr, diff)) == set(map(repr, sk_diff))
        _same(encoded != -1, sk_mask)


@pytest.mark.parametrize(("values", "known"), _INPUTS)
def test_get_counts_and_encode_labels_match_sklearn(values, known):
    # Outcomes, errors included: scikit-learn's own _get_counts raises
    # IndexError on an empty array, and so must the copy. Up to 1.9 the
    # labels encoder is _encode with check_unknown=True (its default).
    sk = _sklearn_encode()
    sk_get_counts = _helper(sk, "_get_counts")
    _same_outcome(_outcome(lambda: _get_counts(values, known)), _outcome(lambda: sk_get_counts(values, known)))
    sk_encode_labels = sk._encode_labels if _new_api(sk) else _helper(sk, "_encode")
    _same_outcome(
        _outcome(lambda: _encode_labels(values, uniques=known)),
        _outcome(lambda: sk_encode_labels(values, uniques=known)),
    )


def test_no_private_sklearn_module_is_imported():
    # The helpers keep scikit-learn's array API logic, but through
    # scikitplot's own _array_api and the vendored array-api-compat /
    # array-api-extra, never scikit-learn's private modules, which change
    # between releases (CI broke on scikit-learn 1.10.0rc1; sklearn.externals
    # has the array API packages only from 1.7).
    import ast  # noqa: PLC0415
    import pathlib  # noqa: PLC0415

    from .. import _array_api, _encode  # noqa: PLC0415

    def imported(module):
        tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                yield node.module or ""
            elif isinstance(node, ast.Import):
                yield from (a.name for a in node.names)

    assert not [m for m in imported(_encode) if m.startswith("sklearn")]
    assert not [m for m in imported(_array_api) if m.startswith("sklearn.externals")]
    assert _array_api.array_api_compat.__name__ == "scikitplot.externals.array_api_compat"
    assert _array_api.xpx.__name__ == "scikitplot.externals.array_api_extra"
