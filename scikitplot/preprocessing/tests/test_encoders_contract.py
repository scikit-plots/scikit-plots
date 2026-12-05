# preprocessing/tests/test_encoders_contract.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Output-layout contract tests for the preprocessing encoders.

Coverage map
------------
- PRE-DCE-001: equal labels in different columns keep separate columns
- PRE-DCE-002: infrequent grouping is applied to the returned matrix
- ``drop`` with infrequent grouping, dropped labels, NaN categories
- ``handle_unknown`` infrequent_if_exist / warn / error message
- seeded randomized check against an independent oracle
- PRE-GD-001: GetDummies validates ``handle_unknown`` at fit
- GetDummies ``drop`` is applied against the fitted labels

Notes
-----
Developer note
    The oracle in :func:`_expected_names` derives each row's expected output
    names only from public fitted attributes (``categories_``,
    ``infrequent_categories_``, ``drop_idx_``) and the feature-name rule, never
    from the encoder's private column map, so a layout bug cannot hide in
    both the code and the test.
"""

from __future__ import annotations

import unittest
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.utils._param_validation import InvalidParameterError

from .._encoders import DummyCodeEncoder, GetDummies


def _split(cell, sep=","):
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    return [p.strip() for p in str(cell).split(sep) if p.strip()]


def _expected_names(enc, df):
    """Expected output names per row, from public fitted attributes only."""
    rows = []
    for _, row in df.iterrows():
        names = set()
        for i, col in enumerate(df.columns):
            cats = list(enc.categories_[i])
            infreq = enc.infrequent_categories_[i] if enc._infrequent_enabled else None
            infreq = set() if infreq is None else set(infreq)
            drop = None if enc.drop_idx_ is None else enc.drop_idx_[i]
            dropped = None if drop is None else cats[int(drop)]
            for label in _split(row[col]):
                if label == dropped or (dropped in infreq and label in infreq):
                    continue
                shown = "infrequent_sklearn" if label in infreq else label
                names.add(f"{col}_{shown}")
        rows.append(names)
    return rows


class TestDummyCodeLayout(unittest.TestCase):
    def test_shared_label_across_columns_keeps_separate_columns(self):
        # PRE-DCE-001: "x" in both columns used to collapse to one column.
        df = pd.DataFrame({"a": ["x", "y"], "b": ["x", "z"]})
        enc = DummyCodeEncoder(sparse_output=False).fit(df)
        X = enc.transform(df)
        names = list(enc.get_feature_names_out())
        self.assertEqual(names, ["a_x", "a_y", "b_x", "b_z"])
        self.assertEqual(X.shape[1], len(names))
        np.testing.assert_array_equal(X, [[1, 0, 1, 0], [0, 1, 0, 1]])
        self.assertEqual(enc.inverse_transform(X), [("x", "x"), ("y", "z")])

    def test_infrequent_grouping_applied_to_matrix(self):
        # PRE-DCE-002: infrequent labels share the grouped column.
        df = pd.DataFrame({"a": ["x", "y", "x,z", "x"]})
        enc = DummyCodeEncoder(sep=",", min_frequency=2, sparse_output=False).fit(df)
        self.assertEqual(list(enc.get_feature_names_out()), ["a_x", "a_infrequent_sklearn"])
        X = enc.transform(df)
        np.testing.assert_array_equal(X, [[1, 0], [0, 1], [1, 1], [1, 0]])
        self.assertEqual(
            enc.inverse_transform(X),
            [("x",), ("infrequent_sklearn",), ("x,infrequent_sklearn",), ("x",)],
        )

    def test_max_categories_matches_feature_names(self):
        df = pd.DataFrame({"a": ["p,q", "q,r", "s", "q"]})
        enc = DummyCodeEncoder(sep=",", max_categories=2, sparse_output=True).fit(df)
        X = enc.transform(df)
        self.assertTrue(sp.issparse(X))
        self.assertEqual(X.shape[1], len(enc.get_feature_names_out()))

    def test_drop_first_decodes_remaining_labels(self):
        df = pd.DataFrame({"a": ["x", "y", "x,z"]})
        enc = DummyCodeEncoder(sep=",", drop="first", sparse_output=False).fit(df)
        X = enc.transform(df)
        np.testing.assert_array_equal(X, [[0, 0], [1, 0], [0, 1]])
        self.assertEqual(enc.inverse_transform(X), [(None,), ("y",), ("z",)])

    def test_dropped_label_is_known_not_unknown(self):
        df = pd.DataFrame({"a": ["x", "y"]})
        enc = DummyCodeEncoder(drop=["x"], handle_unknown="error", sparse_output=False)
        enc.fit(df)
        np.testing.assert_array_equal(enc.transform(pd.DataFrame({"a": ["x"]})), [[0]])

    def test_dropping_an_infrequent_label_is_rejected(self):
        df = pd.DataFrame({"a": ["x", "x", "y", "z"]})
        with self.assertRaisesRegex(ValueError, "because it is infrequent"):
            DummyCodeEncoder(drop=["y"], min_frequency=2).fit(df)

    def test_drop_frequent_label_with_infrequent_group(self):
        df = pd.DataFrame({"a": ["x", "x", "w", "w", "y", "z"]})
        enc = DummyCodeEncoder(drop=["w"], min_frequency=2, sparse_output=False).fit(df)
        self.assertEqual(list(enc.get_feature_names_out()), ["a_x", "a_infrequent_sklearn"])
        X = enc.transform(df)
        np.testing.assert_array_equal(X, [[1, 0], [1, 0], [0, 0], [0, 0], [0, 1], [0, 1]])

    def test_nan_category_matches_any_nan_object(self):
        df = pd.DataFrame({"a": np.array(["x", np.nan], dtype=object)})
        enc = DummyCodeEncoder(dummy_na=True, sparse_output=False).fit(df)
        other_nan = float("nan")
        X = enc.transform(pd.DataFrame({"a": np.array([other_nan, "x"], dtype=object)}))
        self.assertEqual(X.shape[1], len(enc.get_feature_names_out()))
        self.assertEqual(X.sum(axis=1).tolist(), [1.0, 1.0])

    def test_unknown_to_infrequent_column(self):
        df = pd.DataFrame({"a": ["x", "x", "y"]})
        enc = DummyCodeEncoder(
            min_frequency=2, handle_unknown="infrequent_if_exist", sparse_output=False
        ).fit(df)
        np.testing.assert_array_equal(enc.transform(pd.DataFrame({"a": ["q"]})), [[0, 1]])

    def test_warn_names_column_and_label(self):
        df = pd.DataFrame({"a": ["x"], "b": ["y"]})
        enc = DummyCodeEncoder(handle_unknown="warn", sparse_output=False).fit(df)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            X = enc.transform(pd.DataFrame({"a": ["x"], "b": ["q"]}))
        np.testing.assert_array_equal(X, [[1, 0]])
        msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        self.assertTrue(any("['q'] in column 1" in m for m in msgs), msgs)

    def test_error_message_names_column(self):
        enc = DummyCodeEncoder().fit(pd.DataFrame({"a": ["x"], "b": ["y"]}))
        with self.assertRaisesRegex(ValueError, r"\['q'\] in column 1 during transform"):
            enc.transform(pd.DataFrame({"a": ["x"], "b": ["q"]}))

    def test_missing_cell_is_not_unknown_by_default(self):
        # With dummy_na=False fit skips missing cells, so the default
        # handle_unknown="error" must accept the training data back.
        df = pd.DataFrame({"a": ["x,y", None, np.nan, "x"]})
        X = DummyCodeEncoder(sep=",", sparse_output=False).fit_transform(df)
        np.testing.assert_array_equal(X, [[1, 1], [0, 0], [0, 0], [1, 0]])

    def test_missing_cell_is_a_category_with_dummy_na(self):
        df = pd.DataFrame({"a": ["x", None]})
        enc = DummyCodeEncoder(dummy_na=True, sparse_output=False).fit(df)
        X = enc.transform(df)
        self.assertEqual(X.shape[1], len(enc.get_feature_names_out()))
        self.assertEqual(X.sum(axis=1).tolist(), [1.0, 1.0])

    def test_csr_rows_have_sorted_indices(self):
        df = pd.DataFrame({"a": ["z,x,y"], "b": ["y,x"]})
        X = DummyCodeEncoder(sep=",").fit_transform(df)
        self.assertTrue(X.has_sorted_indices)


class TestDummyCodeRandomizedOracle(unittest.TestCase):
    """Seeded random data against the independent oracle (deterministic)."""

    LABELS = ["a", "b", "c", "d", "e", "x"]

    def _frame(self, rng, n_rows, n_cols):
        data = {}
        for c in range(n_cols):
            cells = []
            for _ in range(n_rows):
                k = int(rng.integers(0, 4))
                picked = rng.choice(self.LABELS, size=k, replace=False)
                cells.append(",".join(picked) if k else None)
            data[f"f{c}"] = cells
        return pd.DataFrame(data)

    def test_layout_matches_oracle(self):
        params = [
            {},
            {"drop": "first"},
            {"drop": "if_binary"},
            {"min_frequency": 3},
            {"max_categories": 3},
            {"min_frequency": 3, "drop": "first"},
            {"max_categories": 2, "drop": "if_binary"},
        ]
        for seed in range(40):
            rng = np.random.default_rng(seed)
            df = self._frame(rng, n_rows=int(rng.integers(3, 12)), n_cols=int(rng.integers(1, 4)))
            if not all(any(_split(v) for v in df[c]) for c in df.columns):
                continue
            for kw in params:
                with self.subTest(seed=seed, **kw):
                    enc = DummyCodeEncoder(
                        sep=",", handle_unknown="error", sparse_output=True, **kw
                    ).fit(df)
                    names = list(enc.get_feature_names_out())
                    X = enc.transform(df)
                    self.assertEqual(X.shape, (len(df), len(names)))
                    expected = _expected_names(enc, df)
                    for r in range(len(df)):
                        got = {names[c] for c in X[r].indices}
                        self.assertEqual(got, expected[r])
                    # inverse returns the same labels, per feature
                    inv = enc.inverse_transform(X)
                    for r, row in enumerate(inv):
                        got = {
                            f"{col}_{lab}"
                            for col, cell in zip(df.columns, row)
                            for lab in _split(cell)
                        }
                        self.assertEqual(got, expected[r])


class TestGetDummiesContract(unittest.TestCase):
    def test_invalid_handle_unknown_rejected_at_fit(self):
        # PRE-GD-001
        with self.assertRaises(InvalidParameterError):
            GetDummies(handle_unknown="bogus").fit(pd.DataFrame({"t": ["a,b"]}))

    def test_drop_first_uses_fitted_first_label(self):
        g = GetDummies(columns="t", sep=",", drop="first").fit(
            pd.DataFrame({"t": ["a", "b", "c"]})
        )
        out = g.transform(pd.DataFrame({"t": ["b", "c"]}))
        self.assertEqual(out.to_dict("list"), {"t_b": [1.0, 0.0], "t_c": [0.0, 1.0]})

    def test_dropped_label_is_known(self):
        g = GetDummies(columns="t", sep=",", drop="first", handle_unknown="error").fit(
            pd.DataFrame({"t": ["a", "b"]})
        )
        out = g.transform(pd.DataFrame({"t": ["a"]}))
        self.assertEqual(out.to_dict("list"), {"t_b": [0.0]})

    def test_unknown_error_lists_sorted_labels(self):
        g = GetDummies(columns="t", sep=",").fit(pd.DataFrame({"t": ["a"]}))
        with self.assertRaisesRegex(ValueError, r"\['t_y', 't_z'\] in column 't'"):
            g.transform(pd.DataFrame({"t": ["z,y"]}))

    def test_output_dtype_uniform(self):
        g = GetDummies(columns="t", sep=",").fit(pd.DataFrame({"t": ["a", "b"]}))
        out = g.transform(pd.DataFrame({"t": ["a"]}))
        self.assertEqual(set(out.dtypes), {np.dtype("float64")})


if __name__ == "__main__":
    unittest.main(verbosity=2)
