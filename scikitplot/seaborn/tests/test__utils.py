# scikitplot/seaborn/tests/test__utils.py

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Tests for scikitplot.seaborn._utils._resolve_color (SBN-COMPAT-001).

Coverage
--------
- Same result as seaborn's private ``_default_color`` on plain Axes.
- A wrapped ``Axes.plot`` (decorator without ``functools.wraps``) still gets
  a real color; every public plotter draws under that wrapper.
- hue / explicit color / kws handling, cycle advance, kind validation.
"""

from __future__ import annotations

import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb

from .._utils import _resolve_color


class _Base(unittest.TestCase):
    def tearDown(self):
        plt.close("all")


class TestResolveColor(_Base):
    def test_line_is_next_cycle_color(self):
        fig, ax = plt.subplots()
        self.assertEqual(to_rgb(_resolve_color(ax)), to_rgb("C0"))
        self.assertEqual(to_rgb(_resolve_color(ax)), to_rgb("C1"))  # cycle advances

    def test_fill_uses_patch_cycle(self):
        fig, ax = plt.subplots()
        self.assertEqual(_resolve_color(ax, kind="fill"), to_rgb("C0"))

    def test_hue_returns_none(self):
        fig, ax = plt.subplots()
        self.assertIsNone(_resolve_color(ax, hue="h", color="red"))

    def test_explicit_color_unchanged(self):
        fig, ax = plt.subplots()
        self.assertEqual(_resolve_color(ax, color="red"), "red")

    def test_color_in_kws(self):
        fig, ax = plt.subplots()
        self.assertEqual(to_rgb(_resolve_color(ax, kws={"c": "green"})), to_rgb("green"))
        self.assertEqual(to_rgb(_resolve_color(ax, kind="fill", kws={"fc": "blue"})), to_rgb("blue"))

    def test_kws_not_modified_and_no_artist_left(self):
        fig, ax = plt.subplots()
        kws = {"label": "x", "c": "k"}
        _resolve_color(ax, kws=kws)
        _resolve_color(ax, kind="fill", kws={"label": "x"})
        self.assertEqual(kws, {"label": "x", "c": "k"})
        self.assertEqual(len(ax.lines) + len(ax.collections), 0)

    def test_bad_kind(self):
        fig, ax = plt.subplots()
        with self.assertRaisesRegex(ValueError, "kind must be one of"):
            _resolve_color(ax, kind="scatter")

    def test_matches_seaborn_private_helper(self):
        try:
            from seaborn.utils import _default_color
        except ImportError:  # pragma: no cover - seaborn optional
            self.skipTest("seaborn not installed")
        for kind, name in (("line", "plot"), ("fill", "fill_between")):
            fig, (a, b) = plt.subplots(1, 2)
            for _ in range(3):
                ours = _resolve_color(a, kind=kind)
                theirs = _default_color(getattr(b, name), None, None, {})
                self.assertEqual(to_rgb(ours), to_rgb(theirs))


class TestWrappedAxesPlot(_Base):
    """A decorator without functools.wraps renames Axes.plot to 'wrapper'."""

    def setUp(self):
        self._orig = Axes.plot
        orig = self._orig

        def wrapper(self, *args, **kwargs):  # deliberately no functools.wraps
            return orig(self, *args, **kwargs)

        Axes.plot = wrapper

    def tearDown(self):
        Axes.plot = self._orig
        super().tearDown()

    def test_resolver_still_returns_a_color(self):
        fig, ax = plt.subplots()
        self.assertEqual(ax.plot.__name__, "wrapper")
        self.assertEqual(to_rgb(_resolve_color(ax)), to_rgb("C0"))

    def test_public_plotters_draw(self):
        from .. import aucplot, decileplot, evalplot

        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 200)
        s = np.clip(y * 0.4 + rng.random(200) * 0.6, 0, 1)
        df = pd.DataFrame({"y": y, "s": s, "p": (s > 0.5).astype(int)})
        for fn, kw in (
            (aucplot, {"x": "y", "y": "s"}),
            (evalplot, {"x": "y", "y": "p"}),
            (decileplot, {"x": "y", "y": "s", "kind": "cumulative_lift"}),
        ):
            with self.subTest(fn=fn.__name__):
                fig, ax = plt.subplots()
                self.assertIs(fn(df, ax=ax, **kw), ax)


if __name__ == "__main__":
    unittest.main(verbosity=2)
