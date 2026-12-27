# scikitplot/api/metrics/_retrieval/__init__.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Retrieval metrics
========================================================

Plots that show how good a search system is: a metric over the number of
results, and the difference between two systems for each query.
"""

from . import _at_k, _difference
from ._at_k import *  # noqa: F403
from ._difference import *  # noqa: F403

__all__: list = []
__all__ += _at_k.__all__
__all__ += _difference.__all__
