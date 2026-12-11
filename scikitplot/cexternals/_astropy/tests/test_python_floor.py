# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
scikit-plots: the bundled copy imports and works on scikit-plots' floor.

``scikitplot.stats`` re-exports this copy's ``stats`` under
``suppress(ImportError)``, so a copy that did not import on Python 3.8 to 3.10
lost ``sigma_clip``, ``bayesian_blocks`` and the rest there without a word.
Upstream needs newer releases in four ways, each changed for the copy:

- annotation-only names (``typing.Self``, ``numpy.typing.NDArray``,
  ``types.EllipsisType``): moved under ``TYPE_CHECKING`` by
  ``fix_submodule_import_v2.py --guard-typing``;
- ``importlib.metadata.packages_distributions`` (3.10): imported in the one
  fallback that calls it (patch ``utils/introspection``);
- ``str.removeprefix`` (3.9): a slice (patch ``utils/compat/optional_deps``);
- ``future_keyword_only(..., since=list[str])``, a default value evaluated at
  definition (an error before 3.9): ``since: list[str]``, a required keyword,
  as in ``scikitplot._utils.decorators`` (patch ``utils/decorators``).
"""

from __future__ import annotations

import ast
import pathlib

import pytest

COPY = pathlib.Path(__file__).resolve().parents[1]


def test_stats_and_utils_import():
    from .. import stats, utils  # noqa: F401

    assert callable(stats.sigma_clip)


def test_optional_dependency_flags():
    from ..utils.compat import optional_deps

    assert optional_deps.HAS_SCIPY in (True, False)
    with pytest.raises(AttributeError):
        optional_deps.HAS_NOT_A_LISTED_PACKAGE  # noqa: B018


def test_future_keyword_only_requires_since():
    from ..utils.decorators import future_keyword_only

    with pytest.raises(TypeError, match="since"):
        future_keyword_only(["b"])

    @future_keyword_only(["b"], since=["1.0"])
    def f(a, b=2):
        return a + b

    assert f(1, b=3) == 4


def test_minversion_fallback_has_no_module_level_import():
    tree = ast.parse((COPY / "utils" / "introspection.py").read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, ast.ImportFrom)]
    assert not any(a.name == "packages_distributions" for n in top for a in n.names)
