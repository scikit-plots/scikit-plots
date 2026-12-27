# scikitplot/api/metrics/_retrieval/tests/test___init__.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The public names of the retrieval plots."""

import subprocess
import sys

import pytest

from ..... import api
from ..... import plot_retrieval_at_k, plot_retrieval_difference
from .... import metrics
from ... import _retrieval

FROM_THE_TOP = {
    "plot_retrieval_at_k": plot_retrieval_at_k,
    "plot_retrieval_difference": plot_retrieval_difference,
}


def test_the_package_exports_the_two_plots():
    assert _retrieval.__all__ == list(FROM_THE_TOP)


@pytest.mark.parametrize("name", FROM_THE_TOP)
def test_a_plot_is_found_where_the_other_plots_are(name):
    plot = getattr(_retrieval, name)
    assert getattr(metrics, name) is plot
    assert getattr(api, name) is plot
    assert FROM_THE_TOP[name] is plot
    assert name in api.__all__


def test_the_import_of_the_plots_does_not_load_the_corpus():
    code = (
        "import sys, scikitplot.api; "
        "sys.exit(any(name.startswith('scikitplot.corpus') for name in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
