#!/usr/bin/env python3
# .github/scripts/floors_from_uv_lock.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Give each requirement a lower bound taken from a uv lock of the same inputs.

Why this exists
---------------
On Python 3.8 and 3.9, pip's resolver (used by Pipenv) backtracks through
every unbounded documentation package (``sphinx-gallery``, ``myst-nb``,
``myst-parser``, ...) down to releases from 2019-2020 that ship only a
``setup.py`` that no longer builds, and the lock fails with "metadata
generation failed". uv resolves the same requirements for the same Python.
Adding ``>=<uv's version>`` to each direct requirement keeps pip at or above
a known-consistent solution, so it never descends into those releases.

These are lower bounds, never ``==`` pins: pip may still choose newer
releases, and the requirement keeps its own specifiers and marker. Which
Python versions get them is set in ``docker/environments.json``
(``pipenv_uv_floors``).

Usage
-----
::

    python floors_from_uv_lock.py IN.txt uv.lock OUT.txt

Exit status 0 on success, 1 on a usage error or an unreadable input.

Notes
-----
User note
    A requirement that the lock does not contain (its marker is false on
    every platform uv resolved for) or that uses a direct reference
    (``name @ url``) or an exact ``==``/``===`` specifier is written
    unchanged.

Developer note
    When the lock holds several versions of one package (uv splits the
    resolution by marker), the lowest is used, so the bound never excludes a
    version that one of uv's solutions needs. Comments and blank lines are
    dropped, as ``flatten_reqs.py`` output has none. Standard library only;
    ``tomllib`` is used when present (Python 3.11+), otherwise a reader for
    the ``name``/``version`` lines of ``[[package]]`` tables.
"""

from __future__ import annotations

import re
import sys
from typing import Sequence

RE_REQ = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?")
RE_EXACT = re.compile(r"(?<![<>!~=])===?")


def canonical_name(name: str) -> str:
    """Return the PEP 503 normalized form of a distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _version_key(version: str) -> tuple:
    """Sort key for release versions; non-numeric parts sort after numbers."""
    return tuple(
        (0, int(piece)) if piece.isdigit() else (1, piece)
        for piece in re.split(r"[.+-]", version)
    )


def lock_versions(text: str) -> dict[str, str]:
    """
    Return the lowest locked version of each package in a ``uv.lock``.

    Parameters
    ----------
    text : str
        Contents of a ``uv.lock`` file.

    Returns
    -------
    dict of str to str
        Canonical package name to version. Packages without a version (the
        lock's own virtual project) are left out.
    """
    entries: list[tuple[str, str]] = []
    try:
        import tomllib  # noqa: PLC0415

        entries.extend(
            (package["name"], str(package["version"]))
            for package in tomllib.loads(text).get("package", [])
            if "name" in package and "version" in package
        )
    except ModuleNotFoundError:  # Python < 3.11
        name: str | None = None
        for line in text.splitlines():
            if line.startswith("["):
                name = None if line.strip() != "[[package]]" else ""
                continue
            match = re.match(r'^(name|version) = "([^"]*)"$', line)
            if match is None or name is None:
                continue
            if match.group(1) == "name":
                name = match.group(2)
            elif name:
                entries.append((name, match.group(2)))
    versions: dict[str, str] = {}
    for name, version in entries:
        key = canonical_name(name)
        if key not in versions or _version_key(version) < _version_key(versions[key]):
            versions[key] = version
    return versions


def add_floor(line: str, versions: dict[str, str]) -> str:
    """
    Return *line* with ``>=<locked version>`` added to its specifiers.

    Parameters
    ----------
    line : str
        One requirement line, optionally with extras, specifiers and a
        marker after ``;``.
    versions : dict of str to str
        From :func:`lock_versions`.

    Returns
    -------
    str
        The line with the floor added, or unchanged (see the module notes).
        Idempotent: a floor already present is not added twice.
    """
    requirement, sep, marker = line.partition(";")
    match = RE_REQ.match(requirement)
    if match is None or "@" in requirement or RE_EXACT.search(requirement):
        return line
    version = versions.get(canonical_name(match.group(1)))
    if version is None:
        return line
    floor = f">={version}"
    head, spec = requirement[: match.end()], requirement[match.end() :].strip()
    if floor in [s.strip() for s in spec.split(",")]:
        return line
    spec = f"{spec},{floor}" if spec else floor
    return f"{head.strip()}{spec}" + (f"{sep}{marker}" if sep else "")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return the exit status."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:  # noqa: PLR2004
        usage = "Usage: floors_from_uv_lock.py IN.txt uv.lock OUT.txt"
        print(usage, file=sys.stderr)  # noqa: T201
        return 1
    source, lock, target = args
    try:
        with open(lock, encoding="utf-8") as fh:
            versions = lock_versions(fh.read())
        with open(source, encoding="utf-8") as fh:
            lines = [
                ln.strip()
                for ln in fh
                if ln.strip() and not ln.lstrip().startswith("#")
            ]
    except OSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    result = [add_floor(line, versions) for line in lines]
    changed = sum(a != b for a, b in zip(lines, result))
    with open(target, "w", encoding="utf-8") as fh:
        fh.write("\n".join(result) + "\n")
    summary = f"{changed} of {len(result)} requirement(s) given a uv floor -> {target}"
    print(summary)  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
