# scikitplot/stats/__init__.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
scikitplot.stats
================

Elegant statistical tools for intuitive and insightful data visualization and interpretation.

The :py:mod:`~scikitplot.stats` module offers a wide range of probability distributions, summary
and frequency statistics, correlation functions, statistical tests,
masked statistics, and additional tools.
"""  # noqa: D205, D400

from __future__ import annotations

# import hashlib
import logging as _logging

from ..exceptions import ScikitplotException as _ScikitplotException
from . import _bootstrap_interval, _many_datasets, _model_comparison
from ._bootstrap_interval import *  # noqa: F403
from ._many_datasets import *  # noqa: F403
from ._model_comparison import *  # noqa: F403

logger = _logging.getLogger(__name__)

# The declared public API: each optional backend adds its names only when it
# imports, so ``__all__`` never lists a name that is absent (and
# ``import *`` no longer leaks ``logger``, ``suppress`` or ``annotations``).
__all__: list[str] = []
__all__ += _bootstrap_interval.__all__
__all__ += _many_datasets.__all__
__all__ += _model_comparison.__all__

# Both backends are bundled, so an ImportError here is a defect (it hid the
# astropy functions on Python 3.8-3.10 until PR 1134): log its cause.
try:
    try:
        from ..cexternals._astropy import stats as _astropy_stats
        from ..cexternals._astropy.stats import *  # noqa: F401,F403
    except ImportError as _exc:
        logger.warning(
            "scikitplot.stats: the bundled astropy statistics are unavailable: %s", _exc
        )
    else:
        __all__ += _astropy_stats.__all__
except _ScikitplotException:
    logger.warning(
        "Failed to import astropy.stats. Some features may not work as expected.",
    )

try:
    try:
        from ..externals import _tweedie
        from ..externals._tweedie import *  # noqa: F401,F403
    except ImportError as _exc:
        logger.warning(
            "scikitplot.stats: the bundled tweedie distribution is unavailable: %s",
            _exc,
        )
    else:
        __all__ += _tweedie.__all__
except _ScikitplotException:
    logger.warning(
        "Failed to import tweedie. Some features may not work as expected.",
    )
