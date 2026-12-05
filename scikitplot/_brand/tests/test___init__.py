"""Tests for scikitplot._brand: lazy access to the submodules and their names."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import scikitplot._brand as brand
from scikitplot._brand import _banner, _logo

#: The folder that holds the ``scikitplot`` package these tests import.
_ROOT = Path(__file__).resolve().parents[3]


def _run(code: str) -> str:
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], cwd=_ROOT, capture_output=True, text=True, check=True, timeout=120
    )
    return done.stdout.strip()


def test_exports_are_the_submodules_own():
    assert brand._EXPORTS["_banner"] == tuple(_banner.__all__)
    assert brand._EXPORTS["_logo"] == tuple(_logo.__all__)


def test_all_is_every_name_except_a_shared_one():
    shared = set(_banner.__all__) & set(_logo.__all__)
    assert shared == {"main"}
    assert sorted(brand.__all__) == sorted((set(_banner.__all__) | set(_logo.__all__)) - shared)
    assert len(brand.__all__) == len(set(brand.__all__))
    assert sorted(brand.__all__) == sorted(brand._OWNER)  # the literal matches the map


def test_type_checking_imports_match_all():
    # Linters and type checkers see the lazy names through these imports.
    tree = ast.parse(Path(brand.__file__).read_text(encoding="utf-8"))
    block = next(n for n in tree.body if isinstance(n, ast.If) and getattr(n.test, "id", "") == "TYPE_CHECKING")
    names = [a.asname or a.name for n in block.body if isinstance(n, ast.ImportFrom) and n.module for a in n.names]
    assert sorted(names) == sorted(brand.__all__)
    assert "main" not in brand.__all__
    with pytest.raises(AttributeError):
        brand.main  # noqa: B018 - ambiguous on purpose; use _banner.main or _logo.main


def test_names_resolve_to_the_submodules_objects_and_are_cached():
    assert brand.figlet is _banner.figlet
    assert brand.draw is _logo.draw
    assert brand.BannerSpec is _banner.BannerSpec
    assert "figlet" in vars(brand)  # cached: the next access skips __getattr__


def test_submodules_are_attributes():
    for name in brand._SUBMODULES:
        module = getattr(brand, name)
        assert module.__name__ == f"scikitplot._brand.{name}"


def test_an_unknown_name_is_an_attribute_error():
    with pytest.raises(AttributeError, match="has no attribute 'nope'"):
        brand.nope  # noqa: B018
    assert not hasattr(brand, "nope")


def test_dir_lists_lazy_names_without_loading_them():
    out = _run(
        "import sys, scikitplot._brand as b; names = dir(b); "
        "print('figlet' in names, '_logo' in names, 'scikitplot._brand._logo' in sys.modules)"
    )
    assert out == "True True False"


def test_star_import_gives_every_name():
    out = _run(
        "from scikitplot._brand import *; import scikitplot._brand as b; "
        "print(all(n in globals() for n in b.__all__), 'main' in globals())"
    )
    assert out == "True False"


def test_importing_the_package_loads_nothing_heavy():
    out = _run(
        "import sys, scikitplot._brand; "
        "print([m for m in ('scikitplot._brand._banner', 'scikitplot._brand._logo', 'matplotlib') if m in sys.modules])"
    )
    assert out == "[]"


@pytest.mark.parametrize("module", ["scikitplot._brand._banner", "scikitplot._brand._logo"])
def test_each_command_runs_as_a_module_without_a_preload_warning(module):
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-W", "error::RuntimeWarning", "-m", module, "--help"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
