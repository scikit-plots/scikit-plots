# preprocessing/tests/_helpers.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Shared test helpers for the ``preprocessing`` submodule test suite.

Reusable ``pandas.DataFrame`` builders covering common edge cases (NaN,
whitespace, mixed separators, numeric columns, sparse output).

Notes
-----
Developer note
    The tests import the real package through relative imports, so they run
    under pytest or as ``python -m scikitplot.preprocessing.tests.<module>``
    from a built or installed checkout. No ``scikitplot`` stub is used: a
    stub would test a fake package, not the shipped one. The helpers work
    with both ``unittest`` and ``pytest``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# DataFrame fixture factory
# ---------------------------------------------------------------------------

def make_tags_df() -> pd.DataFrame:
    """
    Return a standard multi-label DataFrame used across most tests.

    Returns
    -------
    df : pd.DataFrame
        Columns: ``tags`` (multi-label, comma-sep), ``color`` (single-label),
        ``value`` (int).

    Examples
    --------
    >>> df = make_tags_df()
    >>> df.shape
    (4, 3)
    """
    return pd.DataFrame(
        {
            "tags": ["a,b,", " A , b", "a,B,C", None],
            "color": ["red", "blue", "green", "Red"],
            "value": [1, 2, 3, 4],
        }
    )


def make_simple_df() -> pd.DataFrame:
    """
    Return a minimal 3-row DataFrame with no NaN values.

    Returns
    -------
    df : pd.DataFrame
        Columns: ``tags`` (multi-label), ``val`` (int).
    """
    return pd.DataFrame(
        {
            "tags": ["a,b", "b,c", "a"],
            "val": [1, 2, 3],
        }
    )


def make_multi_col_df() -> pd.DataFrame:
    """
    Return a DataFrame with two multi-label string columns.

    Returns
    -------
    df : pd.DataFrame
        Columns: ``tags``, ``color``, ``val``.
    """
    return pd.DataFrame(
        {
            "tags": ["a,b", "b,c", "a"],
            "color": ["red", "blue", "red"],
            "val": [1, 2, 3],
        }
    )


def make_nan_df() -> pd.DataFrame:
    """
    Return a DataFrame with NaN values in the label column.

    Returns
    -------
    df : pd.DataFrame
        Columns: ``tags`` (contains ``None``), ``val``.
    """
    return pd.DataFrame(
        {
            "tags": ["a,b", None, "b,c"],
            "val": [1, 2, 3],
        }
    )


def make_prefix_collision_df() -> pd.DataFrame:
    """
    Return a DataFrame whose column names produce abbreviated-prefix collisions.

    Both ``"ta"`` and ``"tags"`` abbreviate to ``"ta"`` under the first-2-chars
    rule, triggering the collision-fallback path.

    Returns
    -------
    df : pd.DataFrame
        Columns: ``ta``, ``tags``, ``v``.
    """
    return pd.DataFrame(
        {
            "ta": ["a,b", "b"],
            "tags": ["x,y", "y"],
            "v": [1, 2],
        }
    )


def make_mixed_type_df() -> pd.DataFrame:
    """
    Return a DataFrame with a string passthrough column alongside dummy columns.

    This exercises the sparse-output path on mixed-type DataFrames (Bug 3).

    Returns
    -------
    df : pd.DataFrame
        Columns: ``tags`` (multi-label), ``name`` (string passthrough), ``val``.
    """
    return pd.DataFrame(
        {
            "tags": ["a,b", "b,c", "a"],
            "name": ["alice", "bob", "carol"],
            "val": [1, 2, 3],
        }
    )


def make_infrequent_df() -> pd.DataFrame:
    """
    Return a DataFrame suited for testing infrequent-category grouping.

    ``"a"`` appears 3×, ``"b"`` once, ``"c"`` once — so with
    ``min_frequency=2``, only ``"a"`` is frequent.

    Returns
    -------
    df : pd.DataFrame
        Columns: ``tags``, ``val``.
    """
    return pd.DataFrame(
        {
            "tags": ["a", "a", "a", "b", "c"],
            "val": [1, 1, 1, 2, 3],
        }
    )
