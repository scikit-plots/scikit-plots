# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``tools/maint_tools/sphinx_lanes.py``, and the gate on the committed lanes."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("sphinx_lanes", ROOT / "tools/maint_tools/sphinx_lanes.py")
lanes = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lanes)

GOOD = {
    "contract": lanes.CONTRACT,
    "requires": ["pytest"],
    "lanes": {
        "oldest": {"python": "3.10", "sphinx": "5.0.2", "why": "w"},
        "newest": {"python": "3.13", "sphinx": "", "why": "w"},
    },
    "suites": ["_a", "_b/tests/test_one.py", "tests"],
    "left_out": {"_c": "no Sphinx in it"},
}


@pytest.fixture
def repo(tmp_path):
    folder = tmp_path / lanes.EXTENSIONS
    for name in ("_a/tests", "_b/tests", "_c/tests", "tests"):
        (folder / name).mkdir(parents=True)
        (folder / name / "test_one.py").write_text("", encoding="utf-8")
    (folder / "_d/tests").mkdir(parents=True)  # a folder without a test is no suite
    (tmp_path / lanes.PACKAGE).parent.mkdir(parents=True)
    (tmp_path / lanes.PACKAGE).write_text('  "sphinx>=5.0",\n', encoding="utf-8")
    (tmp_path / lanes.LANES).parent.mkdir(parents=True)

    def make(**changes):
        (tmp_path / lanes.LANES).write_text(json.dumps({**GOOD, **changes}), encoding="utf-8")
        return tmp_path

    return make


def test_the_committed_lanes_fit_the_repository(capsys):
    assert lanes.main(["check"]) == 0
    assert "PASS" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"contract": "x"}, "contract"),
        ({"suites": ["_a", "tests"]}, "_b"),
        ({"suites": [*GOOD["suites"], "_gone"]}, "_gone"),
        ({"suites": [*GOOD["suites"], "_a/tests/test_gone.py"]}, "test_gone.py"),
        ({"suites": [*GOOD["suites"], "_c"]}, "_c"),
        ({"left_out": {"_c": ""}}, "reason"),
        ({"lanes": {**GOOD["lanes"], "7": {"python": "3.10", "sphinx": "7.4.7"}}}, "reason"),
        ({"lanes": {"newest": GOOD["lanes"]["newest"]}}, "no lane tests Sphinx 5.0"),
        ({"lanes": {"oldest": GOOD["lanes"]["oldest"]}}, "exactly one lane"),
    ],
)
def test_a_wrong_lane_file_is_refused(repo, capsys, changes, message):
    assert lanes.main(["check", "--root", str(repo(**changes))]) == 2
    assert message in capsys.readouterr().err


def test_a_floor_is_compared_as_a_version(repo, capsys):
    root = repo(lanes={**GOOD["lanes"], "oldest": {"python": "3.10", "sphinx": "5.01.2", "why": "w"}})
    assert lanes.main(["check", "--root", str(root)]) == 2
    (root / lanes.PACKAGE).write_text('"sphinx"\n', encoding="utf-8")  # a package without a floor
    assert lanes.main(["check", "--root", str(root)]) == 2
    assert "Sphinx ?" in capsys.readouterr().err


def test_the_matrix_and_the_requirements(repo, capsys):
    root = str(repo())
    assert lanes.main(["matrix", "--root", root]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "include": [
            {"lane": "oldest", "python": "3.10", "sphinx": "5.0.2"},
            {"lane": "newest", "python": "3.13", "sphinx": "newest"},
        ]
    }
    assert lanes.main(["requirements", "--lane", "oldest", "--root", root]) == 0
    assert lanes.main(["requirements", "--lane", "newest", "--root", root]) == 0
    assert capsys.readouterr().out.split() == ["sphinx==5.0.2", "pytest", "sphinx", "pytest"]
    assert lanes.main(["requirements", "--lane", "6", "--root", root]) == 2


def test_a_lane_with_another_sphinx_does_not_run(repo, monkeypatch, capsys):
    monkeypatch.setattr(lanes, "installed", lambda python: "9.2.0")
    assert lanes.main(["run", "--lane", "oldest", "--root", str(repo())]) == 2
    assert "needs Sphinx 5.0.2" in capsys.readouterr().err


@pytest.mark.parametrize(("status", "expected"), [(0, 0), (1, 1), (5, 1)])
def test_failed_and_missing_tests_fail_the_lane(repo, monkeypatch, status, expected):
    calls = []

    def fake(command, **options):
        calls.append(command)
        return type("Done", (), {"returncode": status if "pytest" in command else 0})()

    monkeypatch.setattr(lanes, "installed", lambda python: "5.0.2")
    monkeypatch.setattr(lanes.subprocess, "run", fake)
    assert lanes.main(["run", "--lane", "oldest", "--python", "py", "--root", str(repo())]) == expected
    assert calls[1][0] == "py"
    assert [Path(name).name for name in calls[1][-3:]] == ["_a", "test_one.py", "tests"]


@pytest.mark.parametrize(("newest", "expected"), [("9.2.0", 0), ("10.0.0", 2)])
def test_a_sphinx_that_the_newest_lane_cannot_see_is_reported(repo, monkeypatch, capsys, newest, expected):
    monkeypatch.setattr(lanes, "installed", lambda python: "9.2.0")
    monkeypatch.setattr(lanes, "newest_release", lambda: newest)
    assert lanes.main(["published", "--root", str(repo())]) == expected
    assert newest in "".join(capsys.readouterr())


def test_an_interpreter_without_sphinx_is_a_clear_error(tmp_path):
    (tmp_path / "sphinx.py").write_text("raise ImportError('none here')", encoding="utf-8")
    python = tmp_path / "python"
    python.write_text(f"#!/bin/sh\ncd '{tmp_path}' && exec '{sys.executable}' \"$@\"\n", encoding="utf-8")
    python.chmod(0o755)
    with pytest.raises(lanes.LaneError, match="none here"):
        lanes.installed(str(python))


def test_an_unreachable_index_is_a_clear_error(monkeypatch):
    def refuse(*args, **options):
        raise OSError("no route")

    monkeypatch.setattr(lanes.urllib.request, "urlopen", refuse)
    with pytest.raises(lanes.LaneError, match="no route"):
        lanes.newest_release()
