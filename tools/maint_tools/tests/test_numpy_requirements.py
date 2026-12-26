# SPDX-License-Identifier: BSD-3-Clause
"""
Every supported Python may install the newest NumPy.

Until 2026-12 Python 3.13 alone was held at ``numpy <= 2.4.6``. The reason
beside the limit had ended with NumPy 2.5.0, and nothing noticed. These tests
read every requirement list of the repository, for every Python of
``docker/environments.json``, and fail when one of them has an upper limit on
NumPy again. A limit that is needed one day comes with a reproduced failure
beside it, and with an entry in ``LIMITS`` here.

The pinned environments (``docker/env_uv``, ``docker/env_pipenv``) follow the
lists: ``.github/scripts/tests`` compares them.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "tools" / "maint_tools" / "check_refused_requirements.py"
SPEC = importlib.util.spec_from_file_location("check_refused_requirements", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
LISTS = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = LISTS
SPEC.loader.exec_module(LISTS)

WHEELS = REPO / ".github" / "workflows" / "ci_wheels_conda.yml"
PYTHONS = json.loads((REPO / "docker" / "environments.json").read_text(encoding="utf-8"))["all"]

#: An operator that keeps a newer NumPy out.
UPPER = frozenset({"<", "<=", "==", "===", "~="})
#: ``(place, Python) -> reason``: the limits that a reproduced failure needs.
LIMITS: dict[tuple[str, str], str] = {}


def numpy_lists() -> dict[str, list[Requirement]]:
    """Return the NumPy requirements of every list that has one, by place."""
    pyprojects, texts = LISTS.requirement_files(REPO)
    found: dict[str, list[Requirement]] = {}

    def add(place: str, text: str) -> None:
        if LISTS.requirement_name(text) == "numpy":
            found.setdefault(place, []).append(Requirement(text.split(" #")[0]))

    for path in pyprojects:
        with path.open("rb") as handle:
            data = LISTS.tomllib.load(handle)
        for where, text in LISTS.pyproject_lists(data):
            add(f"{path.relative_to(REPO).as_posix()}: {where}", text)
    for path in texts:
        for line in path.read_text(encoding="utf-8").splitlines():
            add(path.relative_to(REPO).as_posix(), line)
    return found


def active(requirements: list[Requirement], python: str) -> list[Requirement]:
    """Return the requirements whose marker is true on *python*."""
    environment = {"python_version": python, "python_full_version": f"{python}.0"}
    return [r for r in requirements if r.marker is None or r.marker.evaluate(environment)]


def test_the_lists_are_found():
    places = set(numpy_lists())
    assert {
        "pyproject.toml: build-system.requires",
        "pyproject.toml: project.dependencies",
        "pyproject.toml: project.optional-dependencies.build",
        "libs/annoy/pyproject.toml: project.dependencies",
        "requirements/build.txt",
        "requirements/default.txt",
    } <= places


@pytest.mark.parametrize("python", PYTHONS)
def test_no_list_holds_numpy_back(python):
    held = {
        place: [str(r) for r in active(requirements, python)]
        for place, requirements in numpy_lists().items()
        if (place, python) not in LIMITS
        and any(s.operator in UPPER for r in active(requirements, python) for s in r.specifier)
    }
    assert not held, f"Python {python} cannot install the newest NumPy"


@pytest.mark.parametrize("python", PYTHONS)
def test_one_line_applies_and_names_the_lowest_numpy(python):
    for place, requirements in numpy_lists().items():
        lines = active(requirements, python)
        assert len(lines) <= 1, (place, python, [str(r) for r in lines])
        for line in lines:
            assert any(s.operator == ">=" for s in line.specifier), (place, python, str(line))


def test_only_the_wheel_job_of_3_13t_may_take_an_older_numpy():
    """
    NumPy 2.5 has no wheel for free-threaded 3.13, so this one job takes the
    newest ready wheel. In every other job pip has to take the newest release.
    """
    text = WHEELS.read_text(encoding="utf-8")
    code = [line.strip() for line in text.splitlines() if not line.lstrip().startswith("#")]
    settings = [line for line in code if re.match(r"PIP_[A-Z_]*(BINARY|CONSTRAINT)\b", line)]
    assert settings == ["PIP_PREFER_BINARY: ${{ matrix.python[0] == 'cp313t' && '1' || '0' }}"]
    assert "CIBW_ENVIRONMENT_PASS_LINUX: PIP_PREFER_BINARY" in code
