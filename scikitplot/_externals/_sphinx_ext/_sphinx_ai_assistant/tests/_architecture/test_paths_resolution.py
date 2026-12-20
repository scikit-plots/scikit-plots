# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
How ``tests/_paths.py`` resolves the repository plane, inside and outside a checkout.

These tests need only ``TESTS_ROOT``, so they run from an installed wheel as
well as from a checkout: each places a copy of ``_paths.py`` in a temporary
layout and asks it for the repository-plane names.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from .._paths import TESTS_ROOT

_RUNTIME_IN_REPOSITORY = ("scikitplot", "_externals", "_sphinx_ext", "_sphinx_ai_assistant")


def _paths_copy(root: Path, *, with_maintenance_plane: bool):
    """Load a copy of ``tests/_paths.py`` placed under ``root`` as a checkout would hold it."""
    tests = root.joinpath(*_RUNTIME_IN_REPOSITORY, "tests")
    tests.mkdir(parents=True)
    shutil.copyfile(TESTS_ROOT / "_paths.py", tests / "_paths.py")
    if with_maintenance_plane:
        (root / "maintenances").mkdir()
    spec = importlib.util.spec_from_file_location("_paths_copy", tests / "_paths.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, tests


def test_repository_plane_skips_outside_a_checkout(tmp_path: Path) -> None:
    """An installed package has ``scikitplot/`` but no ``maintenances/``: skip, not error."""
    paths, _ = _paths_copy(tmp_path / "site-packages", with_maintenance_plane=False)
    for name in ("REPOSITORY_ROOT", "MAINTENANCE_ROOT"):
        with pytest.raises(pytest.skip.Exception) as caught:
            getattr(paths, name)
        assert "'maintenances/'" in str(caught.value), name
    assert paths.RUNTIME_ROOT == (tmp_path / "site-packages").joinpath(*_RUNTIME_IN_REPOSITORY)


def test_repository_plane_resolves_in_a_checkout(tmp_path: Path) -> None:
    """A checkout (or an unpacked sdist) owns both planes and resolves to its root."""
    checkout = tmp_path / "checkout"
    paths, _ = _paths_copy(checkout, with_maintenance_plane=True)
    assert paths.REPOSITORY_ROOT == checkout.resolve()
    assert paths.MAINTENANCE_ROOT == checkout.resolve().joinpath(
        "maintenances", *_RUNTIME_IN_REPOSITORY[1:]
    )


def test_importing_a_repository_name_outside_a_checkout_is_a_skip_not_a_collection_error(
    tmp_path: Path,
) -> None:
    """
    ``from ._paths import MAINTENANCE_ROOT`` at module level is the case the wheel hit.

    The import resolves the name, so it must end in a module-level skip; a
    plain error there is a collection error for the whole installed suite.
    """
    _, tests = _paths_copy(tmp_path / "site-packages", with_maintenance_plane=False)
    (tests / "test_needs_records.py").write_text(
        "from _paths import MAINTENANCE_ROOT\n\n\n"
        "def test_reads_records():\n    assert MAINTENANCE_ROOT.is_dir()\n",
        encoding="utf-8",
    )
    # An empty ini of its own keeps the repository's pytest configuration out.
    (tests / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-c", str(tests / "pytest.ini"),
         "--rootdir", str(tests), "-rs", "-q", str(tests / "test_needs_records.py")],
        cwd=str(tests), capture_output=True, text=True, timeout=120, check=False,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
    )
    report = run.stdout + run.stderr
    # A module skipped at import leaves nothing collected (exit 5); a
    # collection error interrupts the session (exit 2).
    assert run.returncode == pytest.ExitCode.NO_TESTS_COLLECTED, report
    # The summary line alone: "1 skipped in 0.01s" (an error would add ", 1 error").
    assert re.search(r"^1 skipped in [0-9.]+s$", run.stdout, re.MULTILINE), report


def test_a_proxy_guide_resolves_in_the_maintenance_plane(tmp_path: Path) -> None:
    """Release-gate guides are read from ``maintenances/``, not the installed library."""
    checkout = tmp_path / "checkout"
    paths, _ = _paths_copy(checkout, with_maintenance_plane=True)
    assert paths.proxy_guide("security", "X.md") == checkout.resolve().joinpath(
        "maintenances", *_RUNTIME_IN_REPOSITORY[1:], "_hf_spaces_proxy", "security", "X.md"
    )


def test_a_proxy_guide_skips_outside_a_checkout(tmp_path: Path) -> None:
    """In a wheel only the test that reads a guide skips, at the point it asks."""
    paths, _ = _paths_copy(tmp_path / "site-packages", with_maintenance_plane=False)
    with pytest.raises(pytest.skip.Exception):
        paths.proxy_guide("security", "X.md")


@pytest.mark.parametrize(
    "parts",
    [
        (),
        ("",),
        ("..", "x.md"),
        ("security", "../../x.md"),
        ("/etc/passwd",),  # rooted: absolute on POSIX, drive-root on Windows
        ("\\etc\\passwd",),
        ("C:x.md",),  # drive-relative on Windows
        ("C:\\x.md",),
        ("security", "..\\..\\x.md"),
        ("//server/share/x.md",),
        (None,),
    ],
)
def test_a_proxy_guide_stays_inside_its_folder(tmp_path: Path, parts) -> None:
    paths, _ = _paths_copy(tmp_path / "checkout", with_maintenance_plane=True)
    with pytest.raises(ValueError, match="relative parts"):
        paths.proxy_guide(*parts)


def test_every_exported_repository_path_exists_in_a_checkout():
    """A path ``_paths`` exports must exist, or a test that uses it fails for the wrong reason."""
    from .. import _paths

    repository = _paths.REPOSITORY_ROOT  # skips outside a checkout
    assert repository.is_dir()
    for name in ("MAINTENANCE_ROOT", "SKILL_ROOT"):
        path = getattr(_paths, name)
        assert path.is_dir(), f"{name} -> {path.relative_to(repository)} does not exist"
    assert (_paths.SKILL_ROOT / "SKILL.md").is_file()
    assert _paths.RELEASE_BOOTSTRAP.is_file(), _paths.RELEASE_BOOTSTRAP.relative_to(repository)
