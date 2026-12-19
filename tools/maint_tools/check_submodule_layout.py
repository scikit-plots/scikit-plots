#!/usr/bin/env python3
"""
Check every ``scikitplot`` submodule against the layout rule (Rule 178).

Why this exists
---------------
A newcomer, a reviewer or a tool should find the same things in the same
places in every submodule: the package marker, a README to start from, and a
test file for each source file, named after it. Most submodules already do;
some do not. This tool lists what breaks the rule, keeps today's breaks on a
list that only shrinks, and fails on a new one.

The rule, for a submodule folder ``scikitplot/<name>/``:

``init``
    ``<name>/__init__.py`` exists (it is how the folder is a submodule).
``readme``
    ``<name>/README.md`` (or ``.rst``, ``.txt``) exists.
``tests``
    ``<name>/tests/__init__.py`` exists.
``tests-init``
    ``<name>/tests/test___init__.py`` exists.
``tests-file:<file>.py``
    For each ``<file>.py`` directly in ``<name>/``,
    ``<name>/tests/test_<file>.py`` exists.

The root package ``scikitplot`` itself is checked for ``tests`` and the test
files of its own top-level modules (its README is the repository's). A
*container* (``_externals``, ``externals``, ...) only groups submodules: its
children are checked instead. A *vendored* tree (it has a
``vendor.lock.json``) keeps upstream's layout and is not checked.

Usage
-----
::

    python -B tools/maint_tools/check_submodule_layout.py check [--json]
    python -B tools/maint_tools/check_submodule_layout.py write [--allow-new]
    python -B tools/maint_tools/check_submodule_layout.py list [NAME]

``check`` exits 1 when a submodule breaks the rule in a way the policy does
not list (fix it in the same change) or no longer breaks it in a way the
policy lists (run ``write``: the list only shrinks). ``write`` regenerates
the policy's ``breaks``; adding an entry needs ``--allow-new`` (a decision
recorded in the commit). ``list`` prints what is missing, per submodule.
Exit 2: an unusable policy or tree.

Notes
-----
**User notes.** Fix a listed break (add the README, the test file, ...),
then run ``write``: its entry goes. A new submodule or a new source file
comes with its README and tests, so it is never listed.

**Developer notes.** Standard library only; no import of ``scikitplot``;
Python 3.8 and newer. The policy (:data:`POLICY`) holds the configuration,
so a new container or README name is a policy edit, not a code change:
``containers`` (paths below ``scikitplot/``), ``readme_names``,
``file_exempt`` (source names that need no test file of their own, such as
``conftest.py``) and the generated ``breaks``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
POLICY = HERE / "submodule_layout_policy.json"
PACKAGE = "scikitplot"
FORMAT = 1
_KEYS = {"format", "about", "containers", "readme_names", "file_exempt", "breaks"}


class LayoutError(ValueError):
    """The policy or the tree cannot be checked."""


def repo_root(start: Path | None = None) -> Path:
    """
    Return the checkout root: the nearest parent holding ``scikitplot/`` and ``tools/``.

    Parameters
    ----------
    start : pathlib.Path, optional
        Where to start looking; this file's folder by default.

    Returns
    -------
    pathlib.Path

    Raises
    ------
    LayoutError
        If no parent qualifies.
    """
    here = (start or HERE).resolve()
    for candidate in (here, *here.parents):
        if (candidate / PACKAGE).is_dir() and (candidate / "tools").is_dir():
            return candidate
    raise LayoutError(f"no checkout above {here}")


def load_policy(path: Path) -> dict:
    """
    Read and validate the policy.

    Parameters
    ----------
    path : pathlib.Path
        The policy file.

    Returns
    -------
    dict
        The policy, ``breaks`` as ``{submodule: sorted list of break ids}``.

    Raises
    ------
    LayoutError
        On a missing file, bad JSON, an unknown or missing key, or a value of
        the wrong shape.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LayoutError(f"cannot read {path}: {exc}") from None
    if not isinstance(data, dict) or set(data) != _KEYS:
        raise LayoutError(f"{path}: keys must be exactly {sorted(_KEYS)}")
    if data["format"] != FORMAT:
        raise LayoutError(f"{path}: format must be {FORMAT}")
    for key in ("containers", "readme_names", "file_exempt"):
        value = data[key]
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise LayoutError(f"{path}: {key} must be a list of non-empty strings")
        if len(set(value)) != len(value):
            raise LayoutError(f"{path}: {key} has duplicates")
    if not data["readme_names"]:
        raise LayoutError(f"{path}: readme_names must not be empty")
    breaks = data["breaks"]
    if not isinstance(breaks, dict) or not all(
        isinstance(k, str) and isinstance(v, list) and v and all(isinstance(b, str) for b in v)
        for k, v in breaks.items()
    ):
        raise LayoutError(f"{path}: breaks must map submodules to non-empty lists of ids")
    return data


def submodules(root: Path, containers: Iterable[str]) -> list[tuple[str, str]]:
    """
    Return every submodule below ``scikitplot/`` with its kind.

    Parameters
    ----------
    root : pathlib.Path
        Checkout root.
    containers : iterable of str
        Paths below ``scikitplot/`` (``/``-separated) that only group
        submodules.

    Returns
    -------
    list of (str, str)
        ``(path, kind)``, sorted by path; ``path`` is below ``scikitplot/``
        (``""`` for the root package), ``kind`` is ``"own"``, ``"container"``
        or ``"vendored"``.
    """
    base = root / PACKAGE
    containers = set(containers)
    found: list[tuple[str, str]] = [("", "own")]

    def walk(folder: Path) -> None:
        for child in sorted(folder.iterdir()):
            if not child.is_dir() or child.name in ("tests", "__pycache__"):
                continue
            if not (child / "__init__.py").is_file():
                continue
            rel = child.relative_to(base).as_posix()
            if rel in containers:
                found.append((rel, "container"))
                walk(child)
            elif (child / "vendor.lock.json").is_file():
                found.append((rel, "vendored"))
            else:
                found.append((rel, "own"))

    walk(base)
    return sorted(found)


def breaks_of(root: Path, rel: str, policy: dict) -> list[str]:
    """
    Return how one submodule breaks the rule.

    Parameters
    ----------
    root : pathlib.Path
        Checkout root.
    rel : str
        The submodule's path below ``scikitplot/`` (``""`` for the root).
    policy : dict
        From :func:`load_policy`.

    Returns
    -------
    list of str
        Sorted break ids (see the module docstring); empty when it follows
        the rule.
    """
    folder = root / PACKAGE / rel if rel else root / PACKAGE
    found = []
    if not (folder / "__init__.py").is_file():
        found.append("init")
    if rel and not any((folder / name).is_file() for name in policy["readme_names"]):
        found.append("readme")
    tests = folder / "tests"
    if not (tests / "__init__.py").is_file():
        found.append("tests")
        return sorted(found)
    if not (tests / "test___init__.py").is_file():
        found.append("tests-init")
    exempt = set(policy["file_exempt"])
    for source in sorted(folder.glob("*.py")):
        if source.name == "__init__.py" or source.name in exempt:
            continue
        if not (tests / f"test_{source.name}").is_file():
            found.append(f"tests-file:{source.name}")
    return sorted(found)


def current(root: Path, policy: dict) -> dict[str, list[str]]:
    """
    Return every submodule's breaks, keyed like the policy's ``breaks``.

    Parameters
    ----------
    root : pathlib.Path
        Checkout root.
    policy : dict
        From :func:`load_policy`.

    Returns
    -------
    dict of str to list of str
        Only submodules that break the rule; the root package's key is
        ``"scikitplot"``, the others ``"scikitplot/<path>"``.
    """
    out = {}
    for rel, kind in submodules(root, policy["containers"]):
        if kind != "own":
            continue
        found = breaks_of(root, rel, policy)
        if found:
            out[f"{PACKAGE}/{rel}" if rel else PACKAGE] = found
    return out


def compare(listed: dict[str, list[str]], found: dict[str, list[str]]) -> dict[str, list[str]]:
    """
    Return the breaks not listed (``new``) and the listed ones now fixed (``stale``).

    Parameters
    ----------
    listed, found : dict of str to list of str
        The policy's ``breaks`` and :func:`current`.

    Returns
    -------
    dict
        ``{"new": [...], "stale": [...]}``, each a sorted list of
        ``"<submodule>: <break>"``.
    """
    def pairs(table):
        return {f"{name}: {item}" for name, items in table.items() for item in items}

    have, want = pairs(found), pairs(listed)
    return {"new": sorted(have - want), "stale": sorted(want - have)}


def write(path: Path, policy: dict, found: dict[str, list[str]], *, allow_new: bool) -> list[str]:
    """
    Rewrite the policy's ``breaks`` from ``found``; entries only go, unless allowed.

    Parameters
    ----------
    path : pathlib.Path
        The policy file.
    policy : dict
        From :func:`load_policy`; every other key is kept.
    found : dict of str to list of str
        From :func:`current`.
    allow_new : bool
        Allow entries to be added.

    Returns
    -------
    list of str
        The breaks that would be added; when it is not empty and
        ``allow_new`` is false, nothing is written.
    """
    grew = compare(policy["breaks"], found)["new"]
    if grew and not allow_new:
        return grew
    data = {key: policy[key] for key in ("format", "about", "containers", "readme_names", "file_exempt")}
    data["breaks"] = {name: found[name] for name in sorted(found)}
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return grew


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--policy", type=Path, default=POLICY, help="the policy file")
    parser.add_argument("--root", type=Path, default=None, help="the checkout root")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="fail on a new or a stale break")
    check.add_argument("--json", action="store_true", help="print a JSON report")
    writer = sub.add_parser("write", help="regenerate the policy's breaks")
    writer.add_argument("--allow-new", action="store_true", help="allow entries to be added")
    lister = sub.add_parser("list", help="print each submodule's breaks")
    lister.add_argument("name", nargs="?", default=None, help="one submodule, e.g. scikitplot/annoy")
    lister.add_argument("--json", action="store_true", help="print JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    """
    Run the command line.

    Parameters
    ----------
    argv : list of str, optional
        Arguments; :data:`sys.argv` ``[1:]`` by default.

    Returns
    -------
    int
        ``0`` clean, ``1`` a new or stale break (``check``) or growth refused
        (``write``), ``2`` an unusable policy or tree.
    """
    args = _parser().parse_args(argv)
    try:
        root = args.root.resolve() if args.root else repo_root()
        policy = load_policy(args.policy)
        found = current(root, policy)
    except LayoutError as exc:
        sys.stderr.write(f"check_submodule_layout: {exc}\n")
        return 2
    if args.command == "list":
        table = {k: v for k, v in found.items() if args.name in (None, k)}
        if args.json:
            sys.stdout.write(json.dumps(table, indent=2) + "\n")
        else:
            for name, items in table.items():
                sys.stdout.write(f"{name}: {', '.join(items)}\n")
        return 0
    if args.command == "write":
        grew = write(args.policy, policy, found, allow_new=args.allow_new)
        if grew and not args.allow_new:
            sys.stderr.write("would add (fix them, or pass --allow-new):\n  " + "\n  ".join(grew) + "\n")
            return 1
        sys.stdout.write(f"wrote {args.policy}\n")
        return 0
    diff = compare(policy["breaks"], found)
    total = sum(len(v) for v in found.values())
    report = {"ok": not (diff["new"] or diff["stale"]), "breaks": total, **diff}
    if args.json:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    else:
        for item in diff["new"]:
            sys.stdout.write(f"new    {item}  (fix it; the rule is Rule 178)\n")
        for item in diff["stale"]:
            sys.stdout.write(f"stale  {item}  (fixed: run `write`)\n")
        state = "PASS" if report["ok"] else "FAIL"
        sys.stdout.write(f"submodule layout: {state} ({total} listed breaks left)\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
