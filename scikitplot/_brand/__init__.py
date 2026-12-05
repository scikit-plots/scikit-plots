# scikitplot/_brand/__init__.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Branding: the logo, the terminal banners, and the brand kit.

The names of ``_banner`` and ``_logo`` are package names
(``scikitplot._brand.figlet``, ``scikitplot._brand.draw``); the command lines
run as ``python -m scikitplot._brand._banner`` and
``python -m scikitplot._brand._logo``.
"""

from __future__ import annotations

from . import _banner, _logo  # noqa: F401
from ._banner import *  # noqa: F403
from ._logo import *  # noqa: F403

__all__ = []
__all__ += _banner.__all__
__all__ += _logo.__all__
