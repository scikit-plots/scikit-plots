# fmt: off
# ruff: noqa
# ruff: noqa: PGH004
# flake8: noqa
# pylint: skip-file
# mypy: ignore-errors
# type: ignore
#
# Vendored from numpy/meson, mesonbuild/modules/features (see vendor.lock.json);
# regenerate with `make mf` in tools/. scikit-plots' changes are the patches in
# tools/submodules/patches/meson_features/ (this header, comment typos, and the
# import guard in __init__.py).
#
# Copyright (c) 2023, NumPy Developers.

from typing import TYPE_CHECKING

# Only inside Meson (installed as mesonbuild/modules/features by
# scikitplot/_build_utils/install_meson_features.py): the relative imports
# below reach into mesonbuild, so importing this folder as part of scikitplot
# must do nothing.
if (__package__ or "").startswith("mesonbuild."):
    from .module import Module

    if TYPE_CHECKING:
        from ...interpreter import Interpreter

    def initialize(interpreter: 'Interpreter') -> Module:
        return Module()
