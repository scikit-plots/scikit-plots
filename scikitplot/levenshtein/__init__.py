# scikitplot/levenshtein/__init__.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Levenshtein distance facade with safe optional acceleration.

``scikitplot.levenshtein`` is always importable.  The default backend chain is
bundled Cython -> RapidFuzz -> dependency-free Python.  The GPL-licensed
``Levenshtein`` package is available only when explicitly requested.

Rows of numbers have distances of their own, ``dtw_distance``, ``dtw_path`` and
``dtw_pairwise``, which need NumPy and may stretch time.
"""

from __future__ import annotations

from . import _core, _dtw
from ._core import *  # noqa: F403
from ._dtw import *  # noqa: F403

__all__ = []
__all__ += _core.__all__
__all__ += _dtw.__all__
