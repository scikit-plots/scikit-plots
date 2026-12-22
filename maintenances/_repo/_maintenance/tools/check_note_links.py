# maintenances/_repo/_maintenance/tools/check_note_links.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Check that a pull request does to notes and protected files what it says it does.

Usage::

    python -B maintenances/_repo/_maintenance/tools/check_note_links.py \\
        (--body-file FILE | --event FILE) (--changes FILE | --git-diff REV) \\
        [--root DIR] [--json]

Notes
-----
**User notes.** A pull request that fixes a note under ``upcoming_changes/``
says so in its description, one line per note::

    Closes note: upcoming_changes/tools/ci/example.md
    Narrows note: upcoming_changes/scikitplot/corpus/other.md

``Closes note`` requires the pull request to delete the note; ``Narrows
note`` requires it to edit the note and keep it. A pull request that deletes
a note without a ``Closes note`` line for it fails too, so every closure can
be traced to the pull request that made it. A bullet (``-`` or ``*``) and
backticks around the path are allowed; the keyword is case-insensitive.

Files that must not go by accident need a line as well (Rule 181): everything
under ``.github/``, and any set of more than 50 files. The line names the file,
or a folder with a slash at its end::

    Removes: .github/workflows/old_check.yml
    Removes: scikitplot/old_module/

**Developer notes.** Deterministic and read-only: standard library only, no
import of ``scikitplot``. The description is data, never executed: CI passes
the event file (``--event "$GITHUB_EVENT_PATH"``), not the text in a shell
command. The changes come from ``git diff --name-status -z REV HEAD``; in a
``pull_request`` checkout ``HEAD`` is the merge commit and ``HEAD^1`` the
base it was merged into, so ``--git-diff HEAD^1`` with ``fetch-depth: 2`` is
exactly the pull request's change. A rename counts as the old path leaving
and the new one arriving; a note that is only renamed is neither closed nor
narrowed. Exit 0 when every check passes, 1 on a problem, 2 on bad input.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

#: A ledger note: a Markdown file under ``upcoming_changes/`` that is not
#: the folder's README or template.
_NOTE = re.compile(r"^upcoming_changes/(?:[^/\s`]+/)*[^/\s`]+\.md$")
_NOT_NOTES = frozenset({"README.md", "TEMPLATE.md"})
#: One link line; the path is checked separately so a bad one is reported.
_LINK = re.compile(
    r"^[ \t]*(?:[-*][ \t]+)?(closes|narrows)[ \t]+note:[ \t]*(.*?)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

#: One line that names a file or a folder the pull request removes on purpose.
_REMOVES = re.compile(r"(?im)^[ \t]*(?:[-*][ \t]+)?removes:[ \t]*(.*?)[ \t]*$")
#: Without these nothing is tested: a pull request without them runs no check.
_PROTECTED = ".github/"
#: More removed files than this are named too.
_MANY = 50


def unnamed_removals(body: str, changes: dict[str, str]) -> list[str]:
    """
    Return a problem for protected or many removed files the description does not name.

    Parameters
    ----------
    body : str
        The pull request description.
    changes : dict of str to str
        :func:`parse_changes`.
    """
    named = [match.strip("`").strip() for match in _REMOVES.findall(body.replace("\r\n", "\n"))]
    left = [
        path for path, status in changes.items()
        if status == "D" and not any(path == name or (name.endswith("/") and path.startswith(name)) for name in named)
    ]
    problems = [
        f"{path} is removed: add 'Removes: {path}' to the description if that is meant"
        for path in left if path.startswith(_PROTECTED)
    ]
    if len(left) > _MANY:
        problems.append(
            f"{len(left)} files are removed: name their folders in the description, one 'Removes: <folder>/' each"
        )
    return problems


def is_note(path: str) -> bool:
    """Return whether ``path`` names a ledger note (not README or TEMPLATE)."""
    return bool(_NOTE.match(path)) and path.rsplit("/", 1)[-1] not in _NOT_NOTES


def parse_links(body: str) -> tuple[dict[str, str], list[str]]:
    """
    Return the notes a description closes or narrows.

    Parameters
    ----------
    body : str
        The pull request description.

    Returns
    -------
    links : dict of str to str
        Note path to ``"closes"`` or ``"narrows"``, sorted by path.
    problems : list of str
        A line whose path is not a ledger note, or a note both closed and
        narrowed.
    """
    links: dict[str, str] = {}
    problems: list[str] = []
    for match in _LINK.finditer(body.replace("\r\n", "\n")):
        verb, path = match.group(1).lower(), match.group(2).strip("`").strip()
        if not is_note(path):
            problems.append(
                f"'{verb.capitalize()} note:' names {path!r}, which is not a "
                "note under upcoming_changes/ (one path per line)"
            )
            continue
        if links.get(path, verb) != verb:
            problems.append(f"{path} is both closed and narrowed; choose one")
        links[path] = verb
    return dict(sorted(links.items())), problems


def parse_changes(text: str) -> dict[str, str]:
    """
    Return each changed path's status from ``git diff --name-status -z``.

    Parameters
    ----------
    text : str
        NUL-separated output: a status, then one path (two for ``R`` and
        ``C``). Newline-separated, tab-delimited text (``--name-status``
        without ``-z``) is accepted too.

    Returns
    -------
    dict of str to str
        Path to ``"A"``, ``"M"`` or ``"D"``. A rename gives ``"D"`` for the
        old path and ``"A"`` for the new one; a copy ``"A"``; a type change
        ``"M"``.

    Raises
    ------
    ValueError
        On a status git does not write, or a missing path.
    """
    fields = text.split("\0") if "\0" in text else re.split(r"[\t\n]", text)
    fields = [one for one in fields if one != ""]
    changes: dict[str, str] = {}
    index = 0
    while index < len(fields):
        status = fields[index]
        kind = status[:1]
        width = 2 if kind in "RC" else 1
        paths = fields[index + 1 : index + 1 + width]
        score = status[1:]  # rename and copy similarity, e.g. R100
        valid = kind in tuple("ACDMRT") and (score == "" or score.isdigit())
        if not valid or len(paths) != width:
            raise ValueError(f"unreadable change entry {fields[index:index + 3]!r}")
        if kind == "R":
            changes[paths[0]], changes[paths[1]] = "D", "A"
        else:
            changes[paths[-1]] = {"C": "A", "T": "M"}.get(kind, kind)
        index += 1 + width
    return dict(sorted(changes.items()))


def check(links: dict[str, str], changes: dict[str, str], root: Path) -> list[str]:
    """
    Return every mismatch between the declared links and the change.

    Parameters
    ----------
    links : dict of str to str
        :func:`parse_links`.
    changes : dict of str to str
        :func:`parse_changes`.
    root : Path
        The checkout after the change (the merge commit in CI).

    Returns
    -------
    list of str
        Sorted problems; empty when the description and the change agree.
    """
    problems = []
    for path, verb in links.items():
        status = changes.get(path)
        if verb == "closes" and status != "D":
            found = "does not touch it" if status is None else "keeps it"
            problems.append(f"Closes note: {path}: the pull request {found}; delete it")
        elif verb == "narrows" and (status != "M" or not (root / path).is_file()):
            if status is None and not (root / path).is_file():
                problems.append(f"Narrows note: {path}: no such note")
            else:
                problems.append(
                    f"Narrows note: {path}: the pull request must edit the note "
                    "and keep it"
                )
    for path, status in changes.items():
        if status == "D" and is_note(path) and links.get(path) != "closes":
            problems.append(
                f"{path} is deleted: add 'Closes note: {path}' to the description"
            )
    return sorted(problems)


def git_changes(root: Path, rev: str) -> str:
    """Return ``git diff --name-status -z REV HEAD`` in ``root``."""
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("--git-diff needs git; pass --changes FILE instead")
    done = subprocess.run(  # noqa: S603 - fixed arguments, no shell
        [git, "-C", str(root), "diff", "--name-status", "-z", "--no-renames", rev, "HEAD"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if done.returncode:
        raise RuntimeError(f"git diff {rev} HEAD failed: {done.stderr.strip()}")
    return done.stdout


def event_body(path: Path) -> str:
    """Return ``pull_request.body`` of a GitHub event file (``""`` if empty)."""
    event = json.loads(path.read_text(encoding="utf-8"))
    pull = event.get("pull_request") if isinstance(event, dict) else None
    if not isinstance(pull, dict):
        raise ValueError(f"{path}: not a pull_request event")
    body = pull.get("body")
    return body if isinstance(body, str) else ""


def main(argv: list[str] | None = None) -> int:
    """Print the problems; exit 1 when there is any, 2 on bad input."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    body = parser.add_mutually_exclusive_group(required=True)
    body.add_argument("--body-file", type=Path, metavar="FILE")
    body.add_argument("--event", type=Path, metavar="FILE", help="GitHub event JSON")
    change = parser.add_mutually_exclusive_group(required=True)
    change.add_argument("--changes", type=Path, metavar="FILE",
                        help="git diff --name-status [-z] output")
    change.add_argument("--git-diff", metavar="REV", help="diff REV against HEAD")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        text = (
            event_body(args.event)
            if args.event is not None
            else args.body_file.read_text(encoding="utf-8")
        )
        raw = (
            args.changes.read_text(encoding="utf-8")
            if args.changes is not None
            else git_changes(args.root, args.git_diff)
        )
        changes = parse_changes(raw)
    except (OSError, ValueError, RuntimeError) as error:
        sys.stderr.write(f"check_note_links: {error}\n")
        return 2
    links, problems = parse_links(text)
    problems = sorted(problems + check(links, changes, args.root) + unnamed_removals(text, changes))
    if args.json:
        sys.stdout.write(
            json.dumps({"links": links, "problems": problems}, indent=2, sort_keys=True)
            + "\n"
        )
    else:
        for verb, notes in (("closes", "closed"), ("narrows", "narrowed")):
            named = [p for p, v in links.items() if v == verb]
            sys.stdout.write(f"{notes}: {', '.join(named) or '(none)'}\n")
        sys.stdout.writelines(f"problem: {p}\n" for p in problems)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
