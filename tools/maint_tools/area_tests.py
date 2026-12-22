#!/usr/bin/env python3
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Run the tests of every maintenance area, shared out over a few jobs.

Every folder ``maintenances/**/_maintenance/tests`` runs in a pytest process
of its own, as if it had a job of its own: the root ``pytest.ini`` is not
read, no bytecode is written, and one folder's failure does not stop the
next. A folder with a ``requirements.txt`` gets an environment of its own.

Usage::

    python tools/maint_tools/area_tests.py plan --parts 3 [--json]
    python tools/maint_tools/area_tests.py run --part 1/3
    python tools/maint_tools/area_tests.py run --folder maintenances/corpus/_maintenance/tests

Notes
-----
**Developer note** -- The slowest folder is placed first, each next one where
the least work is. The seconds in :data:`SLOW` are measured on GitHub's
runners and only balance the jobs: a wrong or missing number makes a job
longer, never a folder untested. Every run prints the real ones.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
#: Seconds of the folders that take longer than :data:`USUAL` (2026-12-22).
SLOW = {
    "maintenances/_repo/_maintenance/tests": 236,
    "maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_maintenance/tests": 92,
    "maintenances/cleanprompt/_maintenance/tests": 40,
    "maintenances/_build_utils/_maintenance/tests": 38,
    "maintenances/datasets/_maintenance/tests": 38,
    "maintenances/decile/_maintenance/tests": 24,
    "maintenances/visualkeras/_maintenance/tests": 22,
}
USUAL = 5
PYTEST = "pytest>=7.1.2"


def folders(root):
    """Return every test folder of a maintenance area, sorted; archives left out."""
    return sorted(
        path.relative_to(root).as_posix()
        for path in (Path(root) / "maintenances").glob("**/_maintenance/tests")
        if path.is_dir() and "history" not in path.parts
    )


def share(names, parts):
    """
    Return ``parts`` lists that together hold every name once.

    Raises
    ------
    ValueError
        If ``parts`` is not positive.
    """
    if parts < 1:
        raise ValueError(f"parts must be 1 or more, got {parts}")
    out = [[] for _ in range(parts)]
    load = [0] * parts
    for name in sorted(names, key=lambda item: (-SLOW.get(item, USUAL), item)):
        least = load.index(min(load))
        out[least].append(name)
        load[least] += SLOW.get(name, USUAL)
    return out


def interpreter(root, name, scratch):
    """Return the Python for a folder: this one, or a new one with its requirements."""
    needs = Path(root) / name / "requirements.txt"
    if not needs.is_file():
        return sys.executable
    home = Path(scratch) / name.replace("/", "_")
    venv.create(home, with_pip=True)
    python = str(home / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    subprocess.run([python, "-m", "pip", "install", "--quiet", PYTEST, "-r", str(needs)], check=True)
    return python


def run(root, names):
    """Run the folders one after the other; return ``{folder: (status, seconds)}``."""
    results = {}
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    with tempfile.TemporaryDirectory() as scratch:
        for name in names:
            print(f"::group::{name}", flush=True)
            start = time.monotonic()
            try:
                status = subprocess.run(
                    [interpreter(root, name, scratch), "-m", "pytest", "-q", "-p", "no:cacheprovider",
                     "-c", os.devnull, "--rootdir", ".", name],
                    cwd=root, env=env, check=False,
                ).returncode
            except subprocess.CalledProcessError as exc:
                print(f"the requirements could not be installed: {exc}")
                status = exc.returncode or 1
            results[name] = (status, round(time.monotonic() - start))
            print("::endgroup::", flush=True)
            if status:
                print(f"::error title=Maintenance tests failed::{name} (exit {status})", flush=True)
    return results


def table(results):
    """Return the results for the summary page of a job."""
    lines = ["| Folder | Result | Seconds |", "|---|---|---:|"]
    lines += [f"| `{name}` | {'ok' if not status else f'**failed** ({status})'} | {seconds} |"
              for name, (status, seconds) in results.items()]
    return "\n".join(lines) + "\n"


def _part(text):
    number, _, parts = text.partition("/")
    if not (number.isdigit() and parts.isdigit() and 1 <= int(number) <= int(parts)):
        raise argparse.ArgumentTypeError(f"write it as 1/3, got {text!r}")
    return int(number), int(parts)


def main(argv=None):
    """Run the command line; return 0 (ok), 1 (a folder failed) or 2 (nothing to run)."""
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="show which job runs which folder")
    plan.add_argument("--parts", type=int, default=3)
    plan.add_argument("--json", action="store_true")
    start = commands.add_parser("run", help="run one part, or the folders named")
    what = start.add_mutually_exclusive_group(required=True)
    what.add_argument("--part", type=_part)
    what.add_argument("--folder", action="append")
    args = parser.parse_args(argv)
    known = folders(args.root)
    if args.command == "plan":
        rows = share(known, args.parts)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for number, row in enumerate(rows, 1):
                print(f"{number}/{args.parts}: about {sum(SLOW.get(n, USUAL) for n in row)} s")
                print("".join(f"  {name}\n" for name in row), end="")
        return 0
    names = [name.rstrip("/") for name in args.folder] if args.folder else share(known, args.part[1])[args.part[0] - 1]
    unknown = sorted(set(names) - set(known))
    if not known or unknown:
        print(f"area_tests: no such test folder: {', '.join(unknown) or 'maintenances/**/_maintenance/tests'}", file=sys.stderr)
        return 2
    results = run(args.root, names)
    text = table(results)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as file:
            file.write(text)
    return 1 if any(status for status, _seconds in results.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
