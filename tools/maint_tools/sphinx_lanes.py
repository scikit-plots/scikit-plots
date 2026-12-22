#!/usr/bin/env python3
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Test the Sphinx extensions with the oldest, the newest and some Sphinx between.

pip picks a Sphinx by the Python version: 9.0 on Python 3.11, 9.1 on 3.12, 9.2
on 3.13. One job therefore sees one Sphinx, and says nothing about the others
that the package allows. ``sphinx_lanes.json`` names the versions, the
suites and every suite left out with its reason.

Usage::

    python tools/maint_tools/sphinx_lanes.py check
    python tools/maint_tools/sphinx_lanes.py matrix
    python tools/maint_tools/sphinx_lanes.py requirements --lane oldest > lane.txt
    python tools/maint_tools/sphinx_lanes.py run --lane oldest [--python PYTHON]
    python tools/maint_tools/sphinx_lanes.py published [--python PYTHON]

Notes
-----
**User note** -- When a lane fails, repair the extension, not the documentation:
the text of the pages is the same for every version. An API that moved is
imported from both places, in the file that uses it. When ``published`` fails,
a newer Sphinx exists that the newest lane's Python cannot install: raise that
lane's ``python``.

**Developer note** -- The suites run in a stand-in tree
(``submodule_check.py standin``), so no build of scikit-plots is needed.
``submodule_check.py lanes`` is the same idea for NumPy, where a lane is a Python
with its one oldest NumPy. Here one Python has several versions.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANES = Path("tools/maint_tools/sphinx_lanes.json")
EXTENSIONS = Path("scikitplot/_externals/_sphinx_ext")
PACKAGE = Path("libs/sphinx-ext/pyproject.toml")
PYPI = "https://pypi.org/pypi/sphinx/json"
CONTRACT = "sphinx-lanes.v1"


class LaneError(Exception):
    """The lane file does not fit the repository; the message says where."""


def load(root):
    """
    Return the lanes after checking them against the repository.

    Raises
    ------
    LaneError
        For a suite that is neither run nor left out with a reason, for one
        that does not exist, or when no lane tests the declared floor.
    """
    try:
        data = json.loads((Path(root) / LANES).read_text(encoding="utf-8"))
        lanes, suites, left_out = data["lanes"], data["suites"], data["left_out"]
    except (OSError, ValueError, KeyError) as exc:
        raise LaneError(f"{LANES}: {type(exc).__name__}: {exc}") from exc
    if data.get("contract") != CONTRACT:
        raise LaneError(f"{LANES}: contract must be {CONTRACT!r}")
    folder = Path(root) / EXTENSIONS
    real = {path.parent.name for path in folder.glob("*/tests") if any(path.rglob("test_*.py"))}
    real |= {"tests"} if any((folder / "tests").glob("test_*.py")) else set()
    run_here = {suite.split("/")[0] for suite in suites}  # a suite may be one file of a folder
    missing = {suite for suite in suites if not (folder / suite).exists()}
    wrong = sorted((real ^ (run_here | set(left_out))) | (run_here & set(left_out)) | missing)
    if wrong:
        raise LaneError(f"{LANES}: name each folder once, in 'suites' or 'left_out': {', '.join(wrong)}")
    if not all(left_out.values()) or not all(row.get("why") for row in lanes.values()):
        raise LaneError(f"{LANES}: everything left out and every lane needs its reason")
    declared = re.search(r'"sphinx>=(\d+\.\d+)', (Path(root) / PACKAGE).read_text(encoding="utf-8"), re.IGNORECASE)
    floor = declared[1] if declared else ""
    if not floor or not any(f"{row['sphinx']}.".startswith(f"{floor}.") for row in lanes.values()):
        raise LaneError(f"{LANES}: no lane tests Sphinx {floor or '?'}, the oldest that {PACKAGE} allows")
    if sum(not row["sphinx"] for row in lanes.values()) != 1:
        raise LaneError(f"{LANES}: exactly one lane has an empty 'sphinx' and takes the newest")
    return data


def requirements(data, lane):
    """Return the lines of a requirements file for a lane."""
    version = data["lanes"][lane]["sphinx"]
    return [f"sphinx=={version}" if version else "sphinx", *data["requires"]]


def installed(python):
    """Return the version of Sphinx that an interpreter has."""
    done = subprocess.run(
        [python, "-c", "import sphinx; print(sphinx.__version__)"], capture_output=True, text=True, check=False
    )
    if done.returncode:
        raise LaneError(f"{python} has no Sphinx: {done.stderr.strip()[-200:]}")
    return done.stdout.strip()


def newest_release():
    """Return the newest final version of Sphinx on PyPI."""
    try:
        with urllib.request.urlopen(PYPI, timeout=30) as answer:  # noqa: S310  # a fixed https address
            return json.load(answer)["info"]["version"]
    except (OSError, ValueError, KeyError) as exc:
        raise LaneError(f"{PYPI}: {type(exc).__name__}: {exc}") from exc


def run(root, data, lane, python):
    """Run the suites with an interpreter; return pytest's exit status."""
    version = data["lanes"][lane]["sphinx"]
    found = installed(python)
    if version and found != version:
        raise LaneError(f"lane {lane} needs Sphinx {version}, {python} has {found}")
    print(f"lane {lane}: Sphinx {found}", flush=True)
    with tempfile.TemporaryDirectory() as scratch:
        tree = Path(scratch) / "tree"
        subprocess.run(
            [sys.executable, "-B", str(Path(root) / "tools/maint_tools/submodule_check.py"), "standin", "_externals",
             str(tree), "--with-auto", "--checkout"],
            cwd=root, check=True, stdout=subprocess.DEVNULL,
        )
        return subprocess.run(
            [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--import-mode=importlib", "-c", "/dev/null",
             "--rootdir", str(tree), *(str(EXTENSIONS / name) for name in data["suites"])],
            cwd=tree, check=False,
        ).returncode


def main(argv=None):
    """Run the command line; return 0 (ok), 1 (tests failed) or 2 (the lanes are wrong)."""
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("command", choices=("check", "matrix", "requirements", "run", "published"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--lane")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)
    try:
        data = load(args.root)
        if args.command in ("requirements", "run") and args.lane not in data["lanes"]:
            raise LaneError(f"--lane is one of {', '.join(data['lanes'])}")
        if args.command == "matrix":
            rows = [{"lane": name, "python": row["python"], "sphinx": row["sphinx"] or "newest"}
                    for name, row in data["lanes"].items()]
            print(json.dumps({"include": rows}))
        elif args.command == "requirements":
            print("\n".join(requirements(data, args.lane)))
        elif args.command == "published":
            found, newest = installed(args.python), newest_release()
            if found != newest:
                raise LaneError(f"PyPI has Sphinx {newest}, the newest lane tests {found}: raise its 'python' in {LANES}")
            print(f"the newest lane tests the newest Sphinx, {found}")
        elif args.command == "run":
            return 1 if run(args.root, data, args.lane, args.python) else 0
        else:
            print(f"sphinx lanes: PASS ({len(data['lanes'])} versions, {len(data['suites'])} suites)")
    except LaneError as exc:
        print(f"sphinx_lanes: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
