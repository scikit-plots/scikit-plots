# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``tools/maint_tools/area_tests.py``."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("area_tests", ROOT / "tools/maint_tools/area_tests.py")
at = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(at)


def folder(root, area, body, extra=None):
    path = root / "maintenances" / area / "_maintenance" / "tests"
    path.mkdir(parents=True)
    (path / "test_x.py").write_text(body, encoding="utf-8")
    if extra is not None:
        (path / "requirements.txt").write_text(extra, encoding="utf-8")
    return path.relative_to(root).as_posix()


@pytest.mark.parametrize("parts", [1, 2, 3, 7, 40])
def test_every_folder_is_in_exactly_one_part(parts):
    names = at.folders(ROOT)
    assert len(names) > 15
    assert sorted(name for row in at.share(names, parts) for name in row) == names


def test_the_workflow_runs_every_part():
    text = (ROOT / ".github/workflows/pr_check_records.yml").read_text(encoding="utf-8")
    assert "part: [1, 2, 3]" in text
    assert 'run --part "$PART/3"' in text


def test_slow_folders_exist_and_are_spread():
    assert set(at.SLOW) <= set(at.folders(ROOT))
    slowest = sorted(at.SLOW, key=at.SLOW.get)[-3:]
    assert all(sum(name in slowest for name in row) == 1 for row in at.share(at.folders(ROOT), 3))


def test_archives_are_left_out(tmp_path):
    name = folder(tmp_path, "a", "")
    folder(tmp_path, "a/history/old", "")
    assert at.folders(tmp_path) == [name]


def test_a_failure_does_not_hide_the_next_folder(tmp_path, capfd, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    bad = folder(tmp_path, "a", "def test_a():\n    assert 0\n")
    good = folder(tmp_path, "b", "import sys\ndef test_b():\n    assert sys.dont_write_bytecode\n")
    assert at.main(["--root", str(tmp_path), "run", "--part", "1/1"]) == 1
    out = capfd.readouterr().out
    assert f"::error title=Maintenance tests failed::{bad} (exit 1)" in out
    assert "1 passed" in out
    assert f"| `{bad}` | **failed** (1) |" in summary.read_text(encoding="utf-8")
    assert f"| `{good}` | ok |" in summary.read_text(encoding="utf-8")
    assert at.main(["--root", str(tmp_path), "run", "--folder", good + "/"]) == 0


def test_a_folder_without_tests_is_not_a_success(tmp_path, capfd):
    folder(tmp_path, "a", "")
    assert at.main(["--root", str(tmp_path), "run", "--part", "1/1"]) == 1


def test_requirements_get_an_environment_of_their_own(tmp_path, monkeypatch):
    plain, special = folder(tmp_path, "a", ""), folder(tmp_path, "b", "", "x\n")
    calls = []
    monkeypatch.setattr(at.venv, "create", lambda home, with_pip: calls.append(home))
    monkeypatch.setattr(at.subprocess, "run", lambda command, check: calls.append(command))
    assert at.interpreter(tmp_path, plain, tmp_path) == at.sys.executable
    assert calls == []
    python = at.interpreter(tmp_path, special, tmp_path)
    assert python.startswith(str(calls[0]))
    assert calls[1][0] == python
    assert calls[1][-2:] == ["-r", str(tmp_path / special / "requirements.txt")]


@pytest.mark.parametrize("part", ["0/3", "4/3", "3", "a/b", "-1/3"])
def test_a_wrong_part_is_refused(part):
    with pytest.raises(SystemExit) as stop:
        at.main(["run", "--part", part])
    assert stop.value.code == 2


def test_an_unknown_folder_is_named(capsys):
    assert at.main(["run", "--folder", "maintenances/none"]) == 2
    assert "maintenances/none" in capsys.readouterr().err
    with pytest.raises(ValueError, match="1 or more"):
        at.share([], 0)
