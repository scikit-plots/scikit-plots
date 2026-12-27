"""Tests of :mod:`scikitplot.stats._profiling`, which holds only comments so far."""

from __future__ import annotations

from .. import _profiling


def test_it_imports_and_adds_no_public_name():
    names = {name for name in vars(_profiling) if not name.startswith("_")}
    assert names == {"annotations", "suppress"}
