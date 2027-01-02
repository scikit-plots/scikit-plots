# maintenances/_repo/_maintenance/tools/records_load.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Measure the records under ``maintenances/``: size, growth, and what a chat must read.

Usage::

    python -B maintenances/_repo/_maintenance/tools/records_load.py [AREA ...]
        [--base REF] [--head REF] [--top N] [--repo ROOT] [--json]

Notes
-----
**User notes.** One row for each area, the one with the most to read first:

* ``read``: the text that the area's skill sends a new chat to, in KB: every
  file of the repository that the first "Read first" or "Start ..." section of
  the skill names. This is the memory that the records cost in each chat.
* ``live``: the records without archives, in KB.
* ``kept``: ``history``, ``evidence`` and ``_backup``, in KB. Nobody has to read
  them; they cost space only.
* ``grown``: the change of ``live`` since ``--base``, in KB.

With AREA the files of its reading list follow, and with every area the largest
files of all lists and the archives with the most bytes. KB is 1,000 bytes.
Nothing is judged and nothing is written: what to shorten is decided by a
person who knows the area.

**Developer notes.** Standard library only, Python 3.8 and newer; no import of
``scikitplot``. Sizes are those of the committed files (``git ls-tree -l``), so
the same commit gives the same numbers on every system, no file is opened
except the skills, and a file that is not committed is not counted. A skill
names its area with ``scikitplot-mirror``. Exit status: 0, or 2 for an unknown
area or reference.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

#: Folders whose files nobody has to read.
ARCHIVES = ("history", "evidence", "_backup")
#: What makes a folder an area.
MARKERS = ("_maintenance", "todo", "MAINTAINING.md", "MAINTENANCE.json")
#: Where the skills are that name an area.
SKILLS = "plugins/scikitplot-dev/skills"
#: The name of the files that lie in no area.
SHARED = "(shared)"

_MIRROR = re.compile(r'^\s+scikitplot-mirror:\s*"?([^"\n]+?)"?\s*$', re.MULTILINE)
_READ = re.compile(r"^## +(?:Read|Start)\b[^\n]*\n(.*?)(?=^## |\Z)", re.MULTILINE | re.DOTALL)
_NAMED = re.compile(r"\[[^\]]*\]\(([^)#\s]+)[^)]*\)|`([^`\s]+)`")


class UsageError(ValueError):
    """The request cannot be answered; the message says what to change."""


def _git(root: Path, *args: str) -> str:
    """Return the output of ``git`` in ``root``; raise UsageError with its reason."""
    done = subprocess.run(  # noqa: S603 - git with fixed options, no shell
        ["git", *args], cwd=str(root), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False
    )
    if done.returncode:
        raise UsageError(done.stderr.decode("utf-8", errors="replace").strip() or "git failed")
    return done.stdout.decode("utf-8", errors="replace")


def sizes(root: Path, ref: str) -> Dict[str, int]:
    """Return ``{path: bytes}`` of every file of the commit ``ref``."""
    try:
        commit = _git(root, "rev-parse", "--verify", "--quiet", "--end-of-options", ref + "^{commit}").strip()
    except UsageError as exc:
        raise UsageError(f"no such commit: {ref} ({exc})") from None
    found = {}
    for line in _git(root, "ls-tree", "-r", "-l", "-z", commit).split("\0"):
        if line:
            facts, path = line.split("\t", 1)
            size = facts.split()[3]
            if size != "-":  # a submodule has no size
                found[path] = int(size)
    return found


def area_names(paths: Sequence[str]) -> List[str]:
    """Return the areas under ``maintenances/``: the folders that hold one of :data:`MARKERS`."""
    found = set()
    for path in paths:
        parts = path.split("/")
        if parts[0] != "maintenances" or set(parts) & set(ARCHIVES):
            continue
        place = next((i for i, part in enumerate(parts) if part in MARKERS), 0)
        if place > 1:
            found.add("/".join(parts[1:place]))
    return sorted(found)


def area_of(path: str, names: Sequence[str]) -> str:
    """Return the innermost area of ``names`` that holds ``path``, else :data:`SHARED`."""
    inside = [name for name in names if path.startswith(f"maintenances/{name}/")]
    return max(inside, key=len) if inside else SHARED


def reading_list(text: str, folder: str, known: Dict[str, int]) -> List[str]:
    """
    Return the files that a skill tells a new chat to read.

    Parameters
    ----------
    text : str
        The skill's ``SKILL.md``.
    folder : str
        Its folder, from which its links are resolved.
    known : dict
        The files of the repository. A name that is not one, a folder, and a
        program (``.py``) are left out.

    Returns
    -------
    list of str
        Paths from the root, in the order of the text, each one once.
    """
    section = _READ.search(text)
    if section is None:
        return []
    found: List[str] = []
    for link, code in _NAMED.findall(section.group(1)):
        for path in (posixpath.normpath(posixpath.join(folder, link or code)), posixpath.normpath(link or code)):
            if path in known and not path.endswith(".py"):
                if path not in found:
                    found.append(path)
                break
    return found


def measure(root: Path, head: str = "HEAD", base: Optional[str] = None) -> Dict[str, Any]:
    """
    Measure the records of one commit.

    Parameters
    ----------
    root : pathlib.Path
        Checkout root.
    head : str, default "HEAD"
        The commit to measure.
    base : str or None, default None
        An older commit, for the growth.

    Returns
    -------
    dict
        ``areas``: a list with ``area``, ``read``, ``live``, ``kept`` and
        ``grown`` in bytes (``grown`` is None without ``base``, ``read`` is None
        without a reading list), ``files`` (``[path, bytes]`` of the reading
        list) and ``skill``. Sorted by ``read``, the largest first, then by name.

    Raises
    ------
    UsageError
        For a commit that git does not know.
    """
    now = sizes(root, head)
    before = sizes(root, base) if base else {}
    names = area_names([*now, *before])
    rows = {
        name: {"area": name, "skill": None, "read": None, "live": 0, "kept": 0,
               "grown": 0 if base else None, "files": []}
        for name in [*names, SHARED]
    }  # fmt: skip
    for tree, sign in ((now, 1), (before, -1)):
        for path, size in tree.items():
            if not path.startswith("maintenances/"):
                continue
            row = rows[area_of(path, names)]
            archived = bool(set(path.split("/")) & set(ARCHIVES))
            if sign == 1:
                row["kept" if archived else "live"] += size
            if base and not archived:
                row["grown"] += sign * size
    for path in sorted(now):
        if not (path.startswith(SKILLS + "/") and path.endswith("/SKILL.md")):
            continue
        text = _git(root, "show", f"{head}:{path}")
        mirror = _MIRROR.search(text)
        if mirror and mirror.group(1) in rows:
            row = rows[mirror.group(1)]
            files = reading_list(text, posixpath.dirname(path), now)
            row.update(skill=path, files=[[name, now[name]] for name in files])
            row["read"] = sum(now[name] for name in files) if files else None
    ordered = sorted(rows.values(), key=lambda row: (-(row["read"] or 0), row["area"]))
    return {"format": 1, "head": head, "base": base, "areas": ordered}


def _kb(size: Optional[int], sign: str = "") -> str:
    """Return ``size`` in KB for a table; ``-`` when it is not known."""
    return "-" if size is None else f"{size / 1000:{sign}.0f}"


def render(result: Dict[str, Any], top: int = 10, detail: bool = False) -> str:
    """Return the tables of ``result``; ``detail`` lists the files of each area."""
    lines = [f"{'area':48}{'read':>7}{'live':>7}{'kept':>7}{'grown':>7}   (KB)"]
    for row in result["areas"]:
        lines.append(
            f"{row['area']:48}{_kb(row['read']):>7}{_kb(row['live']):>7}{_kb(row['kept']):>7}{_kb(row['grown'], '+'):>7}"
        )
        if detail:
            lines += [f"{_kb(size):>55}  {path}" for path, size in row["files"]]
    if not detail:
        users: Dict[str, List[Any]] = {}
        for row in result["areas"]:
            for path, size in row["files"]:
                users.setdefault(path, [size, 0])[1] += 1
        largest = sorted(users.items(), key=lambda item: (-item[1][0] * item[1][1], item[0]))[:top]
        if largest:
            lines += ["", "what costs the chats most: size x skills that name it"]
            lines += [f"{_kb(size):>7} x {count:<3} {path}" for path, (size, count) in largest]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; return the exit status."""
    parser = argparse.ArgumentParser(
        prog="records_load.py", description="Measure the records: size, growth, and what a chat must read."
    )
    parser.add_argument("areas", nargs="*", metavar="AREA", help="folder path under maintenances/ (default: all)")
    parser.add_argument("--base", default=None, help="an older commit: show how much the live records have grown")
    parser.add_argument("--head", default="HEAD", help="the commit to measure (default: HEAD)")
    parser.add_argument("--top", type=int, default=10, help="how many of the most costly files (default: 10)")
    parser.add_argument("--repo", default=None, help="checkout root (default: found above this file)")
    parser.add_argument("--json", action="store_true", help="print the result as JSON, sizes in bytes")
    args = parser.parse_args(argv)
    root = Path(args.repo) if args.repo else Path(__file__).resolve().parents[4]
    try:
        if args.top < 0:
            raise UsageError("--top must be 0 or more")
        result = measure(root, args.head, args.base)
        wanted = {name.strip("/") for name in args.areas}
        unknown = wanted - {row["area"] for row in result["areas"]}
        if unknown:
            raise UsageError(f"no area of maintenances/: {', '.join(sorted(unknown))}")
    except (UsageError, OSError) as exc:
        sys.stderr.write(f"records_load.py: {exc}\n")
        return 2
    if wanted:
        result["areas"] = [row for row in result["areas"] if row["area"] in wanted]
    sys.stdout.write(
        json.dumps(result, indent=2) + "\n" if args.json else render(result, args.top, detail=bool(wanted))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
