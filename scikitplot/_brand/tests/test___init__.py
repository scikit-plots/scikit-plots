"""Tests for scikitplot._brand: the package namespace of _banner and _logo."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import scikitplot._brand as brand
from scikitplot._brand import _banner, _logo

#: The folder that holds the ``scikitplot`` package these tests import.
_ROOT = Path(__file__).resolve().parents[3]


def test_all_is_both_submodules_all_without_duplicates():
    assert brand.__all__ == list(_banner.__all__) + list(_logo.__all__)
    assert len(brand.__all__) == len(set(brand.__all__))


def test_names_resolve_to_the_submodules_objects():
    assert brand.figlet is _banner.figlet
    assert brand.draw is _logo.draw
    assert brand.BannerSpec is _banner.BannerSpec
    for name in brand.__all__:
        assert getattr(brand, name) is getattr(_banner if name in _banner.__all__ else _logo, name)


def test_main_is_the_banner_command():
    # _logo leaves main out of its __all__, so the star imports do not shadow
    # it; the logo command line is reached through its submodule.
    assert "main" not in _logo.__all__
    assert brand.main is _banner.main
    assert _logo.main is not _banner.main


def test_submodules_are_attributes():
    assert brand._banner is _banner
    assert brand._logo is _logo


def test_an_unknown_name_is_an_attribute_error():
    with pytest.raises(AttributeError):
        brand.nope  # noqa: B018


def test_star_import_and_dir_give_every_name():
    namespace: dict = {}
    exec("from scikitplot._brand import *", namespace)  # noqa: S102 - the import under test
    assert set(brand.__all__) <= set(namespace)
    assert set(brand.__all__) <= set(dir(brand))


@pytest.mark.parametrize("module", ["scikitplot._brand._banner", "scikitplot._brand._logo"])
def test_each_command_runs_as_a_module(module):
    # The package imports both submodules, so python -m warns that the module
    # was already imported (accepted in maintenances/_brand/MAINTENANCE.json);
    # the command still runs.
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-m", module, "--help"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "usage:" in done.stdout
