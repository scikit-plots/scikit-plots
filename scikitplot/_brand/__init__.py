# scikitplot/_brand/__init__.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Branding.

Import from the submodule you need, for example
``from scikitplot._brand._logo import draw`` or
``from scikitplot._brand._banner import generate_all``.

Notes
-----
User note: the logo and banner command lines run as
``python -m scikitplot._brand._logo`` and
``python -m scikitplot._brand._banner``.

Developer note: this package imports neither runnable module. Importing one
here would load it before ``runpy`` runs it as ``__main__``, so
``python -m`` would warn and execute a second copy; it would also pull in
Matplotlib and the figlet boundary for every ``import scikitplot._brand``.
"""

from __future__ import annotations

__all__: list[str] = []
