"""Public names of :mod:`scikitplot.stats` that this package defines itself.

``scikitplot/tests/test_stats_api.py`` tests the names of the bundled backends;
it needs a build.
"""

from __future__ import annotations

import pytest

from ... import stats


@pytest.mark.parametrize("name", ["cochran_q_test", "delong_test", "mcnemar_test"])
def test_a_model_comparison_is_public(name):
    assert name in stats.__all__
    assert getattr(stats, name) is getattr(stats._model_comparison, name)


def test_the_interval_is_public():
    assert "bootstrap_interval" in stats.__all__
    assert stats.bootstrap_interval is stats._bootstrap_interval.bootstrap_interval
    own = {n for n in stats.__all__ if n in vars(stats._bootstrap_interval)}
    assert own == {"bootstrap_interval"}


def test_no_helper_and_no_result_class_is_public():
    own = {name for name in stats.__all__ if name in vars(stats._model_comparison)}
    assert own == {"cochran_q_test", "delong_test", "mcnemar_test"}
    own = {name for name in stats.__all__ if name in vars(stats._many_datasets)}
    assert own == {"friedman_posthoc_test"}
