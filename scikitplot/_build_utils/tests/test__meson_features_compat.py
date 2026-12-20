"""
Tests for ``_meson_features/_compat.py``: one behaviour on Meson before and after 1.13.

The assertions are the same whichever Meson is installed: Meson < 1.13 runs its
own decorators, Meson >= 1.13 the ones built on ``TypedArgs``. Run under both
(``meson_features_sweep.py`` builds with each) to cover both branches.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

mesonbuild = pytest.importorskip("mesonbuild.interpreterbase.decorators")
from mesonbuild.interpreterbase import InvalidArguments  # noqa: E402
from mesonbuild.interpreterbase.decorators import KwargInfo  # noqa: E402

_SOURCE = Path(__file__).resolve().parents[1] / "_meson_features" / "_compat.py"
_NAME = "mesonbuild.modules.features"


@pytest.fixture
def compat(monkeypatch):
    """``_compat`` imported as ``mesonbuild.modules.features._compat``, nothing installed."""
    importlib.import_module("mesonbuild.modules")
    package = types.ModuleType(_NAME)
    package.__path__ = [str(_SOURCE.parent)]
    monkeypatch.setitem(sys.modules, _NAME, package)
    monkeypatch.delitem(sys.modules, _NAME + "._compat", raising=False)
    module = importlib.import_module(_NAME + "._compat")
    yield module
    sys.modules.pop(_NAME + "._compat", None)


class _Caller:
    """What Meson's decorators read from a method's first argument."""

    current_node = None
    subproject = ""


def _call(f, args, kwargs=None):
    return f(_Caller(), list(args), dict(kwargs or {}))


def _echo(caller, args, kwargs):
    return tuple(args), dict(kwargs)


def test_the_branch_follows_what_meson_provides(compat):
    old = hasattr(mesonbuild, "typed_pos_args")
    assert compat.API == ("decorators" if old else "TypedArgs")
    assert {"noKwargs", "noPosargs", "typed_kwargs", "typed_pos_args"} <= set(compat.__all__)


def test_no_kwargs(compat):
    f = compat.noKwargs(_echo)
    assert _call(f, ["a", 1]) == (("a", 1), {})  # positional arguments untouched
    with pytest.raises(InvalidArguments):
        _call(f, [], {"x": 1})


def test_no_posargs(compat):
    f = compat.noPosargs(_echo)
    assert _call(f, [], {"x": 1}) == ((), {"x": 1})  # keyword arguments untouched
    with pytest.raises(InvalidArguments):
        _call(f, ["a"])


def test_typed_pos_args_required_and_types(compat):
    f = compat.typed_pos_args("t.new", str, int)(_echo)
    assert _call(f, ["a", 1]) == (("a", 1), {})
    for bad in (["a"], ["a", 1, 2], ["a", "b"]):
        with pytest.raises(InvalidArguments):
            _call(f, bad)


def test_typed_pos_args_varargs_come_as_one_list(compat):
    f = compat.typed_pos_args("t.multi", str, varargs=(str, int), min_varargs=1)(_echo)
    assert _call(f, ["a", "b", 2]) == (("a", ["b", 2]), {})
    with pytest.raises(InvalidArguments):
        _call(f, ["a"])  # fewer than min_varargs
    g = compat.typed_pos_args("t.sort", varargs=int, min_varargs=1, max_varargs=2)(_echo)
    assert _call(g, [1, 2]) == (([1, 2],), {})
    with pytest.raises(InvalidArguments):
        _call(g, [1, 2, 3])


def test_typed_pos_args_missing_optional_arguments_are_none(compat):
    f = compat.typed_pos_args("t.opt", str, optargs=[int, str])(_echo)
    assert _call(f, ["a"]) == (("a", None, None), {})
    assert _call(f, ["a", 1]) == (("a", 1, None), {})
    with pytest.raises(InvalidArguments):
        _call(f, ["a", 1, "b", "c"])


def test_typed_kwargs_defaults_unknowns_and_types(compat):
    f = compat.typed_kwargs("t.test", KwargInfo("anyfet", bool, default=False))(_echo)
    assert _call(f, ["kept"]) == (("kept",), {"anyfet": False})  # positional untouched
    assert _call(f, [], {"anyfet": True}) == ((), {"anyfet": True})
    for bad in ({"anyfet": 1}, {"other": True}):
        with pytest.raises(InvalidArguments):
            _call(f, [], bad)
    g = compat.typed_kwargs("t.loose", KwargInfo("a", int, default=0), allow_unknown=True)(_echo)
    assert _call(g, [], {"b": "x"}) == ((), {"a": 0, "b": "x"})


@pytest.mark.parametrize("outer_is_pos", [True, False])
def test_stacked_pairs_check_both_halves_in_either_order(compat, outer_is_pos):
    pos = compat.typed_pos_args("t.get", str)
    if outer_is_pos:
        f = pos(compat.noKwargs(_echo))
    else:
        f = compat.noKwargs(pos(_echo))
    assert _call(f, ["a"]) == (("a",), {})
    with pytest.raises(InvalidArguments):
        _call(f, ["a"], {"x": 1})
    with pytest.raises(InvalidArguments):
        _call(f, [1])


@pytest.mark.parametrize("outer_is_pos", [True, False])
def test_typed_pos_args_with_typed_kwargs_as_features_test_uses_them(compat, outer_is_pos):
    # features.test, features.new and multi_targets stack these two: each layer
    # must pass the other half through to the next.
    pos = compat.typed_pos_args("t.test", varargs=str, min_varargs=1)
    kw = compat.typed_kwargs("t.test", KwargInfo("anyfet", bool, default=False))
    f = pos(kw(_echo)) if outer_is_pos else kw(pos(_echo))
    assert _call(f, ["a", "b"], {"anyfet": True}) == ((["a", "b"],), {"anyfet": True})
    assert _call(f, ["a"]) == ((["a"],), {"anyfet": False})
    with pytest.raises(InvalidArguments):
        _call(f, ["a"], {"other": 1})
    with pytest.raises(InvalidArguments):
        _call(f, [], {"anyfet": True})
