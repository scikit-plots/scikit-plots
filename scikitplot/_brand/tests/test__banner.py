"""Tests for scikitplot._brand._banner: the figlet subprocess boundary."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from .. import _banner


@pytest.fixture
def figlet_present():
    with mock.patch.object(_banner.shutil, "which", return_value="/usr/bin/figlet"):
        yield


def _completed(stdout: str = " _\n|_|\n") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(["figlet"], 0, stdout=stdout, stderr="")


def test_render_is_bounded_but_not_tight(figlet_present):
    with mock.patch.object(_banner.subprocess, "run", return_value=_completed()) as run:
        assert _banner.figlet("x", "standard") == " _\n|_|"
    (argv,), options = run.call_args
    assert argv[0] == "figlet" and argv[-2:] == ["standard", "x"]
    assert options["timeout"] == 10  # 0.1 s failed on slow or cold starts
    assert "shell" not in options


def test_a_render_timeout_is_a_banner_error(figlet_present):
    expired = subprocess.TimeoutExpired(["figlet"], 10)
    with mock.patch.object(_banner.subprocess, "run", side_effect=expired):
        with pytest.raises(_banner.BannerGenerationError, match="did not finish within 10"):
            _banner.figlet("x", "standard")


def test_a_failing_figlet_is_a_banner_error(figlet_present):
    failed = subprocess.CalledProcessError(1, ["figlet"], stderr="no font")
    with mock.patch.object(_banner.subprocess, "run", side_effect=failed):
        with pytest.raises(_banner.BannerGenerationError, match="exit code 1"):
            _banner.figlet("x", "standard")


def test_font_dir_query_is_bounded_and_falls_back():
    with mock.patch.object(_banner.subprocess, "run", return_value=_completed("/opt/figlet\n")) as run:
        assert str(_banner._figlet_font_dir()) == "/opt/figlet"
    assert run.call_args[1]["timeout"] == 10
    expired = subprocess.TimeoutExpired(["figlet", "-I2"], 10)
    with mock.patch.object(_banner.subprocess, "run", side_effect=expired):
        assert str(_banner._figlet_font_dir()) == "/usr/share/figlet"


def test_missing_figlet_is_reported():
    with mock.patch.object(_banner.shutil, "which", return_value=None):
        with pytest.raises(_banner.FigletNotFoundError):
            _banner.figlet("x", "standard")


#: The folder that holds the ``scikitplot`` package these tests import.
_ROOT = Path(__file__).resolve().parents[3]


def test_importing_the_package_loads_no_runnable_module():
    code = (
        "import sys, scikitplot._brand; "
        "print(sorted(m for m in ('scikitplot._brand._banner', 'scikitplot._brand._logo') if m in sys.modules))"
    )
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], cwd=_ROOT, capture_output=True, text=True, check=True, timeout=60
    )
    assert done.stdout.strip() == "[]"


def test_run_as_a_module_without_a_preload_warning():
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "scikitplot._brand._banner", "--help"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "RuntimeWarning" not in done.stderr


def test_main_fails_when_no_banner_was_generated():
    with mock.patch.object(_banner, "generate_all", return_value={}):
        assert _banner.main(["--dry-run"]) == 1
    with mock.patch.object(_banner, "generate_all", return_value={"a.txt": "A"}):
        assert _banner.main(["--dry-run"]) == 0
