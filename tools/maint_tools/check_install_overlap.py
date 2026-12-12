#!/usr/bin/env python3
r"""
Find files the Meson build installs twice to the same place in the wheel.

Why this exists
---------------
The root ``meson.build`` installs the whole ``scikitplot`` tree with one
``install_subdir('scikitplot', install_dir: py.get_install_dir())``. A
``meson.build`` further down that installs part of the same tree again
(``install_subdir('_static', install_dir: py.get_install_dir() /
'scikitplot/...')``) gives every one of those files two install rules with
one destination. meson-python then writes each file to the wheel twice and
prints ``Duplicate name: '...'``; a Windows wheel build of December 2026
printed 49 of them, one per file of
``scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_static``. A wheel
(a zip) with two members of one name is unpacked differently by different
tools, and the second copy only adds size.

What it reads
-------------
No build and no Meson: the ``meson.build`` files are read as text. Comments
are dropped (``#`` outside a string), then:

* the root ``install_subdir('scikitplot', ...)`` and its
  ``exclude_directories`` / ``exclude_files`` give the tree installed as a
  whole;
* ``subdir('NAME')`` calls are followed from the root, so only the files the
  build actually reads are checked (a ``meson.build`` no ``subdir()`` reaches
  is reported as ``inactive``, not checked);
* in each active file, ``install_subdir(``, ``install_data(`` and
  ``py.install_sources(`` calls are read for their string sources and their
  destination (``install_dir: py.get_install_dir() / 'X'`` or
  ``py.get_install_dir()``; ``subdir: 'X'`` for ``install_sources``).

A rule whose destination cannot be read in these forms is reported as
``unchecked`` with its file and line; it does not fail the check.

Rules
-----
``overlap``
    An install rule (outside the root one) whose files land where the root
    ``install_subdir('scikitplot')`` already puts the same source files.
    Fails the check.

Commands
--------
``check``
    Report overlaps (exit 1 when there is one), unchecked rules and inactive
    files. ``--json`` prints the report as JSON.

Examples
--------
::

    python -B tools/maint_tools/check_install_overlap.py check
    python -B tools/maint_tools/check_install_overlap.py check --json

Notes
-----
Standard library only, and the package is never imported. The parser
covers the call forms this repository uses; it is not a Meson interpreter.
A rule that installs a *generated* file (``custom_target``) or uses
variables for its sources is outside what it can see, and is not reported.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

#: Report format version.
FORMAT = 1

#: The package tree the root ``meson.build`` installs as a whole.
PACKAGE = "scikitplot"

_STRING = re.compile(r"'((?:[^'\\]|\\.)*)'")
_SUBDIR = re.compile(r"(?<![\w.])subdir\(\s*'([^']+)'\s*\)")
_CALLS = ("install_subdir", "install_data", "py.install_sources")


class UsageError(ValueError):
    """A request this tool refuses."""


def strip_comments(text: str) -> str:
    """
    Remove ``#`` comments outside single-quoted strings, keeping line breaks.

    Parameters
    ----------
    text : str
        A ``meson.build`` file.

    Returns
    -------
    str
        The text with every comment replaced by nothing; line numbers are
        unchanged.
    """
    out = []
    for line in text.splitlines(keepends=True):
        quoted = False
        cut = len(line)
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and quoted:
                i += 2
                continue
            if ch == "'":
                quoted = not quoted
            elif ch == "#" and not quoted:
                cut = i
                break
            i += 1
        kept = line[:cut]
        if cut < len(line) and line.endswith("\n"):
            kept += "\n"
        out.append(kept)
    return "".join(out)


def calls(text: str, name: str) -> Iterator[Tuple[int, str]]:
    """
    Yield ``(line, arguments)`` for each call of ``name`` in ``text``.

    Parameters
    ----------
    text : str
        Comment-free ``meson.build`` text.
    name : str
        Function name, such as ``install_subdir`` or ``py.install_sources``.

    Yields
    ------
    tuple of (int, str)
        The 1-based line of the call and the text between its parentheses
        (strings respected, nested brackets balanced).
    """
    pattern = re.compile(r"(?<![\w.])" + re.escape(name) + r"\s*\(")
    for match in pattern.finditer(text):
        depth, i, quoted = 1, match.end(), False
        while i < len(text) and depth:
            ch = text[i]
            if ch == "\\" and quoted:
                i += 2
                continue
            if ch == "'":
                quoted = not quoted
            elif not quoted:
                if ch in "([":
                    depth += 1
                elif ch in ")]":
                    depth -= 1
            i += 1
        if depth:
            continue  # unbalanced: not a call this parser can read
        yield text.count("\n", 0, match.start()) + 1, text[match.end() : i - 1]


def _keyword(args: str, key: str) -> Optional[str]:
    """Return the text of keyword ``key`` in ``args`` (up to the next top-level comma)."""
    match = re.search(r"(?<![\w.])" + re.escape(key) + r"\s*:", args)
    if match is None:
        return None
    depth, i, quoted = 0, match.end(), False
    while i < len(args):
        ch = args[i]
        if ch == "'":
            quoted = not quoted
        elif not quoted:
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            elif ch == "," and depth == 0:
                break
        i += 1
    return args[match.end() : i].strip()


def _positional(args: str) -> str:
    """Return the arguments before the first keyword."""
    match = re.search(r"(?<![\w.'])[A-Za-z_]\w*\s*:", args)
    return args if match is None else args[: match.start()]


def _strings(text: Optional[str]) -> List[str]:
    """Return the single-quoted string literals in ``text``."""
    return [] if not text else [m.group(1) for m in _STRING.finditer(text)]


def install_dir(value: Optional[str]) -> Optional[str]:
    """
    Read an ``install_dir`` value relative to site-packages.

    Parameters
    ----------
    value : str or None
        The keyword's text, such as ``py.get_install_dir() / 'scikitplot/x'``.

    Returns
    -------
    str or None
        ``''`` for site-packages itself, the relative folder, or None when
        the value is not one of the forms read here.
    """
    if value is None:
        return None
    value = " ".join(value.split())
    if value == "py.get_install_dir()":
        return ""
    match = re.fullmatch(r"py\.get_install_dir\(\)\s*/\s*'([^']+)'", value)
    return match.group(1).strip("/") if match else None


def active_builds(root: Path) -> Tuple[List[Path], List[Path]]:
    """
    Return the ``meson.build`` files the build reads, and the ones it does not.

    Parameters
    ----------
    root : Path
        Checkout root (holds the root ``meson.build``).

    Returns
    -------
    tuple of (list of Path, list of Path)
        Active files (reached by ``subdir()`` from the root, root included)
        and inactive ``meson.build`` files under :data:`PACKAGE`.
    """
    top = root / "meson.build"
    if not top.is_file():
        raise UsageError(f"no meson.build in {root}")
    seen: List[Path] = []
    stack = [top]
    while stack:
        build = stack.pop()
        if build in seen:
            continue
        seen.append(build)
        text = strip_comments(build.read_text(encoding="utf-8"))
        for name in _SUBDIR.findall(text):
            child = (build.parent / name / "meson.build").resolve()
            if child.is_file() and root.resolve() in child.parents:
                stack.append(child)
    active = sorted(p.resolve() for p in seen)
    every = sorted(p.resolve() for p in (root / PACKAGE).rglob("meson.build"))
    return active, [p for p in every if p not in active]


def _tree(root: Path, text: str) -> Optional[Dict[str, object]]:
    """Read the root ``install_subdir('scikitplot', ...)`` call."""
    for _line, args in calls(text, "install_subdir"):
        if _strings(_positional(args))[:1] != [PACKAGE]:
            continue
        if install_dir(_keyword(args, "install_dir")) != "":
            continue
        return {
            "exclude_directories": _strings(_keyword(args, "exclude_directories")),
            "exclude_files": _strings(_keyword(args, "exclude_files")),
        }
    return None


def _in_tree(rel: str, tree: Dict[str, object]) -> bool:
    """Whether ``rel`` (under the package) is installed by the root rule."""
    parts = rel.split("/")
    if parts[0] != PACKAGE:
        return False
    inner = "/".join(parts[1:])
    for excluded in tree["exclude_directories"]:  # type: ignore[union-attr]
        if inner == excluded or inner.startswith(excluded.rstrip("/") + "/"):
            return False
    return inner not in tree["exclude_files"]  # type: ignore[operator]


def _rules(root: Path, build: Path) -> Iterator[Dict[str, object]]:
    """Yield the install rules of one active ``meson.build``."""
    text = strip_comments(build.read_text(encoding="utf-8"))
    here = build.parent
    rel_file = build.relative_to(root.resolve()).as_posix()
    for name in _CALLS:
        for line, args in calls(text, name):
            sources = _strings(_positional(args))
            if name == "py.install_sources":
                sub = _keyword(args, "subdir")
                dest = _strings(sub)[0].strip("/") if sub and _strings(sub) else None
                if sub is None:
                    dest = ""
            else:
                dest = install_dir(_keyword(args, "install_dir"))
            yield {
                "file": rel_file,
                "line": line,
                "call": name,
                "sources": sources,
                "destination": dest,
                "here": here,
            }


def _files(rule: Dict[str, object]) -> Iterator[Tuple[Path, str]]:
    """Yield ``(source file, destination relative to site-packages)`` of a rule."""
    here: Path = rule["here"]  # type: ignore[assignment]
    dest: str = rule["destination"]  # type: ignore[assignment]
    for source in rule["sources"]:  # type: ignore[union-attr]
        path = (here / source).resolve()
        if rule["call"] == "install_subdir":
            if not path.is_dir():
                continue
            base = (dest + "/" if dest else "") + path.name
            for child in sorted(p for p in path.rglob("*") if p.is_file()):
                yield child, base + "/" + child.relative_to(path).as_posix()
        elif path.is_file():
            yield path, (dest + "/" if dest else "") + path.name


def check(root: Path) -> Dict[str, object]:
    """
    Report install rules that put a file where the package tree already does.

    Parameters
    ----------
    root : Path
        Checkout root.

    Returns
    -------
    dict
        ``format``; ``tree`` (the root rule's exclusions, or None when there
        is no whole-tree rule); ``overlaps`` (``file``, ``line``, ``call``,
        ``count`` and the first ``examples``); ``unchecked`` (rules whose
        destination was not read); ``inactive`` (``meson.build`` files no
        ``subdir()`` reaches); ``ok``.
    """
    root = root.resolve()
    active, inactive = active_builds(root)
    tree = _tree(root, strip_comments((root / "meson.build").read_text(encoding="utf-8")))
    overlaps: List[Dict[str, object]] = []
    unchecked: List[Dict[str, object]] = []
    for build in active:
        if build == root / "meson.build":
            continue
        for rule in _rules(root, build):
            if rule["destination"] is None:
                unchecked.append({k: rule[k] for k in ("file", "line", "call")})
                continue
            if tree is None:
                continue
            hits = []
            for source, dest in _files(rule):
                rel = source.relative_to(root).as_posix() if root in source.parents else None
                if rel is not None and rel == dest and _in_tree(rel, tree):
                    hits.append(dest)
            if hits:
                overlaps.append(
                    {
                        "file": rule["file"],
                        "line": rule["line"],
                        "call": rule["call"],
                        "count": len(hits),
                        "examples": hits[:3],
                    }
                )
    return {
        "format": FORMAT,
        "tree": tree,
        "overlaps": overlaps,
        "unchecked": unchecked,
        "inactive": [p.relative_to(root).as_posix() for p in inactive],
        "ok": not overlaps,
    }


def _repo_root(start: Path) -> Path:
    """Return the checkout root above ``start`` (holds ``meson.build`` and ``scikitplot``)."""
    for candidate in (start, *start.parents):
        if (candidate / "meson.build").is_file() and (candidate / PACKAGE).is_dir():
            return candidate
    raise UsageError(f"no scikit-plots checkout above {start}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_install_overlap.py",
        description="Find files the Meson build installs twice to one place.",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    chk = sub.add_parser("check", help="report overlapping install rules (exit 1 on one)")
    chk.add_argument("--repo", default=None, help="checkout root (default: found above this file)")
    chk.add_argument("--json", action="store_true", help="print the report as JSON")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; return the exit status (0 ok, 1 overlap, 2 refused)."""
    args = _parser().parse_args(argv)
    try:
        start = Path(args.repo).resolve() if args.repo else Path(__file__).resolve().parent
        report = check(_repo_root(start))
    except UsageError as exc:
        sys.stderr.write(f"check_install_overlap.py: {exc}\n")
        return 2
    if args.json:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        return 0 if report["ok"] else 1
    if report["tree"] is None:
        sys.stdout.write(f"no install_subdir('{PACKAGE}') at the root: nothing to overlap\n")
    for item in report["overlaps"]:
        sys.stdout.write(
            f"overlap   {item['file']}:{item['line']} {item['call']}: {item['count']} file(s) "
            f"already installed by install_subdir('{PACKAGE}'), e.g. {item['examples'][0]}\n"
        )
    for item in report["unchecked"]:
        sys.stdout.write(f"unchecked {item['file']}:{item['line']} {item['call']}: destination not read\n")
    for path in report["inactive"]:
        sys.stdout.write(f"inactive  {path}: no subdir() reaches it\n")
    sys.stdout.write(f"check_install_overlap: {'PASS' if report['ok'] else 'FAIL'}\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
