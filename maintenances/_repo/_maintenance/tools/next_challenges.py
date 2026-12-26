# maintenances/_repo/_maintenance/tools/next_challenges.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Choose the next challenges so that many contributors can work at once without conflicts.

Usage::

    python -B maintenances/_repo/_maintenance/tools/next_challenges.py \\
        [--count 10] [--slot K] [--area PATH] [--open-prs FILE | --github] [--json]
    python -B maintenances/_repo/_maintenance/tools/next_challenges.py --check

Notes
-----
**User notes.** When ten or twenty people (or chats) each ask "what next?"
at the same time, they must not pick the same ledger note, nor two notes
that edit the same files. This tool answers for all of them at once:

1. It reads every open ledger note under ``upcoming_changes/``, as
   ``orient.py`` does, and the paths each note says it touches (its
   ``Affected paths and ownership`` section; the note's ``area`` when the
   section names none). A name may be short: ``_static/x.js`` is looked up in
   the note's ``area``, then in each folder above it. A file name found
   nowhere makes the whole ``area`` count, so no file is lost in silence.
2. It reads the open pull requests (``--open-prs FILE``, a JSON list of
   ``{"number", "title", "body", "files"}``, or ``--github`` to fetch them
   with ``gh``). A note an open pull request names (its path, or its file
   stem when no other note has that stem) is *claimed*; a note whose paths overlap the files an open pull request
   changes is *busy*. Neither is offered. Only a pull request that a member
   opened counts here (:func:`opened_by_member`); the others are listed
   under ``not_by_members``. ``many_chats.py`` is stricter, because it also
   hands out the work on the pull request itself: it goes by GitHub's word
   alone, and asks whether the author may push and whose fork the branch is in.
3. A note whose front matter has a ``decision`` waits for the maintainer: the
   line asks, in one short sentence, what has to be decided first. It is
   listed with its question and given to nobody.
4. It ranks the rest by a fixed order and takes notes greedily, skipping any
   whose paths overlap a note already taken. The order (:func:`rank`): the
   ``kind``, what can hurt users first; what repairs before what adds;
   ``planned`` before ``open``; a note that names its files before one that
   names a whole folder; fewer paths first; then the note's path. The result:
   up to ``--count`` *slots*, pairwise disjoint, none touching open work.

Everyone running it on the same checkout and the same open pull requests
gets the same slots in the same order, and the same ``fingerprint`` to
prove it. Contributor *K* takes slot *K* (``--slot K``). ``--area scikitplot/corpus``
offers only notes of that submodule: those filed in its folder of the ledger,
or whose area or paths lie in it (:func:`belongs`). A note about the whole
package is not one of them.

**A broken front matter.** ``--check`` lists every note whose front matter
cannot be read as ``upcoming_changes/TEMPLATE.md`` says, each with its file
and line, and exits 1 (:func:`note_problems`). ``check_records.py`` runs the
same check, so such a note is seen in the pull request that brings it.

**Claiming.** Open a draft pull request at once with a ``Claims:`` line
naming the note's path (``Claims: upcoming_changes/<area>/<note>.md``). A body
with a ``Claims:`` block (or the ``Closes note:`` / ``Narrows note:`` lines
``check_note_links.py`` checks) claims only what those lines list, so
follow-ups and references elsewhere in the body take nothing; a body
without any of them claims every note it mentions (the older rule). GitHub is the lock: the next run sees the claim and moves on.
Name the branch as given (``chal/<area>/<note>``). Name the release-note
fragment only after the pull request has its number. Several people
deriving "the next number" at the same time would get the same one.

**Shared files.** Some files are edited by almost every change: generated
listings and skill mirrors. They are left out of the overlap test and
listed under ``shared``. Regenerate them after rebasing instead of merging
them by hand.

**Developer notes.** Standard library only. It never imports
``scikitplot``, and nothing is written. The ranking and overlap test are
pure functions of their inputs (:func:`plan`), so the output is
deterministic and idempotent. Paths overlap when one is a path-segment
prefix of the other (``a/b`` overlaps ``a/b/c.py``, not ``a/bc``).
Greedy selection is O(n·k) for n notes and k slots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Sequence

#: Ledger statuses that can be started now. ``in-progress`` is someone's;
#: ``blocked`` waits on named evidence.
STARTABLE = ("planned", "open")

#: The order kinds are offered in: what can hurt users first.
KIND_ORDER = (
    "security",
    "bug",
    "reliability",
    "compatibility",
    "packaging",
    "build",
    "api",
    "docs-contract",
    "maintenance",
    "enhancement",
    "other",
)

#: What GitHub calls the author of a pull request (``author_association``) who is a member.
#: ``many_chats.py`` has the same words.
MEMBERS = ("OWNER", "MEMBER", "COLLABORATOR")

#: Release-note types that bring something new; everything else repairs or
#: improves what is there, and comes first within a kind.
ADDING_TYPES = ("major-feature", "feature")

#: The longest ``decision``: one short sentence that a person answers at once.
DECISION_MAX = 160

#: Files almost every change regenerates; overlap here is resolved by
#: regenerating after a rebase, so it does not make two notes conflict.
SHARED = (
    "docs/source/apis_reference.py",
    "scikitplot/_build_utils/generate_apis_reference/apis_reference.py.in",
    "plugins/scikitplot/skills/",
    "docs/source/whats_new/upcoming_changes/",
)

_FRONT = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)
_FIELD = re.compile(r'^(\w+):\s*"?(.*?)"?\s*$', re.MULTILINE)
_SECTION = re.compile(
    r"^## Affected paths and ownership\s*\n(.*?)(?=^## |\Z)", re.MULTILINE | re.DOTALL
)
_TICKED = re.compile(r"`([^`\s]+)`")
#: A backticked word that starts here is a path as it stands, unless only the
#: note's area has it; any other is looked up from the area (:func:`_find`).
_TOP = re.compile(
    r"^(?:scikitplot|libs|docs|galleries|tools|plugins|upcoming_changes|build"
    r"|requirements|\.github|\.circleci)(?:/|$)"
)
#: A file ending. A word with one, or with a slash, is a file name even when
#: nothing has it (a new file, a pattern); any other word is code.
_ENDING = re.compile(r"[^/.]\.[a-z][a-z0-9]{0,7}$")
_SKIP_NOTES = frozenset({"README.md", "TEMPLATE.md"})


def _clean(path: str) -> str:
    return path.strip().rstrip("/").rstrip(".,;:")


def overlaps(a: str, b: str) -> bool:
    """Return whether one path is a path-segment prefix of the other."""
    a, b = _clean(a), _clean(b)
    return a == b or b.startswith(a + "/") or a.startswith(b + "/")


def _shared(path: str) -> bool:
    """Return whether *path* is a shared file or lies in a shared folder."""
    return any(f"{path}/".startswith(f"{_clean(s)}/") for s in SHARED)


def _find(root: Path, area: str, name: str) -> str | None:
    """
    Return the repository path a short *name* stands for, or ``None``.

    The first of *area*, the folder above it, and so on up to the top that
    has *name*. A name that leads out of the repository is not found.
    """
    start = PurePosixPath(area)
    for folder in (start, *start.parents):
        path = posixpath.normpath(folder / name)
        if path.split("/")[0] not in ("", ".", "..") and os.path.exists(root / path):
            return path
    return None


def _footprint(root: Path, area: str, words: Iterable[str]) -> list[str]:
    """Return the paths the backticked *words* of a note stand for, sorted."""
    paths: set[str] = set()
    for word in words:
        name = _clean(word)
        if not name or name.split("/")[0] == "maintenances":
            continue
        top = _TOP.match(word) is not None
        path = name if top and os.path.exists(root / name) else _find(root, area, name)
        if path is None and top:
            # ``scikitplot/version`` is a module; anything else is a new file, named from the top.
            path = f"{name}.py" if os.path.exists(root / f"{name}.py") else name
        if path is not None:
            if not _shared(path):
                paths.add(path)
        elif area and ("/" in word or _ENDING.search(name)):
            paths.add(area)
    return sorted(paths)


def _text(path: Path) -> str:
    """Return a note as text. A byte that is no UTF-8 becomes a mark; :func:`note_problems` names it."""
    return path.read_bytes().decode("utf-8", "replace").replace("\r\n", "\n")


def read_note(root: Path, path: Path) -> dict[str, Any] | None:
    """
    Return one ledger note's fields and footprint, or ``None`` if it has no front matter.

    The footprint is the backticked paths of its ``Affected paths and
    ownership`` section, without the maintenance owners (``maintenances/``)
    and shared files; when none are left, the note's ``area``. A short name
    counts as the path :func:`_find` gives; a file name it does not find
    counts as the whole ``area``. ``wide`` is how many of these paths are
    folders, and ``decision`` what the maintainer has to decide first (empty:
    nothing).
    """
    text = _text(path)
    front = _FRONT.match(text)
    if front is None:
        return None
    fields = dict(_FIELD.findall(front.group(1)))
    section = _SECTION.search(text)
    found = _TICKED.findall(section.group(1)) if section else []
    area = _clean(fields.get("area", ""))
    footprint = _footprint(root, area, found) or ([area] if area else [])
    return {
        "path": path.relative_to(root).as_posix(),
        "title": fields.get("title", ""),
        "status": fields.get("status", ""),
        "kind": fields.get("kind", "other"),
        "type": fields.get("towncrier_type", ""),
        "area": area,
        "footprint": footprint,
        "wide": sum((root / one).is_dir() for one in footprint),
        "decision": fields.get("decision", ""),
    }


def read_notes(root: Path) -> list[dict[str, Any]]:
    """Return every ledger note, sorted by path."""
    notes = []
    for path in sorted((root / "upcoming_changes").rglob("*.md")):
        if path.name in _SKIP_NOTES:
            continue
        note = read_note(root, path)
        if note is not None:
            notes.append(note)
    return notes


def template_choices(root: Path) -> dict[str, tuple[str, ...]]:
    """
    Return the words ``TEMPLATE.md`` allows for each field that names them.

    A field names its words between ``<`` and ``>``, separated by ``|``. Text
    with a space in it (``<short descriptive title>``) is a hint, not a word.
    """
    text = (root / "upcoming_changes/TEMPLATE.md").read_text(encoding="utf-8")
    front = _FRONT.match(text)
    choices = {}
    for name, value in _FIELD.findall(front.group(1) if front else ""):
        words = tuple(value.strip("<>").split("|"))
        if len(words) > 1 and not any(set(" /.") & set(word) for word in words):
            choices[name] = words
    return choices


#: The statuses a note can have (``upcoming_changes/README.md``).
STATUSES = ("open", "planned", "in-progress", "blocked", "promoted")


def note_problems(root: Path) -> list[str]:
    """
    Return what is wrong in the front matter of each note, as ``path:line: what``.

    Parameters
    ----------
    root : Path
        The checkout root.

    Returns
    -------
    list of str
        Sorted by note. Empty when every note can be read: it has front matter
        with a title, an area, a status of :data:`STATUSES`, the words that
        ``TEMPLATE.md`` allows, and a ``decision`` that is empty or one
        question of up to :data:`DECISION_MAX` characters.

    Notes
    -----
    **Developer notes.** :func:`read_notes` leaves a note without front matter
    out, and :func:`rank` puts a kind it does not know last. Both would hide a
    note in silence, so the mistake is refused where it is made.
    """
    choices = {**template_choices(root), "status": STATUSES}
    problems = []
    for path in sorted((root / "upcoming_changes").rglob("*.md")):
        if path.name in _SKIP_NOTES:
            continue
        rel = path.relative_to(root).as_posix()
        try:
            path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            line = exc.object[: exc.start].count(b"\n") + 1
            problems.append(f"{rel}:{line}: byte 0x{exc.object[exc.start]:02x} is not UTF-8 text")
        front = _FRONT.match(_text(path))
        if front is None:
            problems.append(f"{rel}:1: no front matter between two lines '---'")
            continue
        found: dict[str, tuple[int, str]] = {}
        for number, line in enumerate(front.group(1).split("\n"), 2):
            field = _FIELD.match(line)
            if field is None:
                problems.append(f"{rel}:{number}: not a line 'name: \"value\"': {line!r}")
            elif field.group(1) in found:
                problems.append(f"{rel}:{number}: a second {field.group(1)!r}")
            else:
                found[field.group(1)] = (number, field.group(2))
        for name in ("title", "area", *choices):
            number, value = found.get(name, (1, ""))
            if not value:
                problems.append(f"{rel}:{number}: {name!r} is missing or empty")
            elif name in choices and value not in choices[name]:
                problems.append(f"{rel}:{number}: {name} {value!r} is none of {', '.join(choices[name])}")
        number, decision = found.get("decision", (1, ""))
        if decision and (len(decision) > DECISION_MAX or not decision.endswith("?")):
            problems.append(f"{rel}:{number}: a decision is one question of up to {DECISION_MAX} characters")
    return problems


def deferred_notes(root: Path) -> set[str]:
    """Return the note paths the start template defers."""
    template = root / ".claude/new-chat-template.md"
    if not template.is_file():
        return set()
    text = template.read_text(encoding="utf-8")
    block = text.split("Notes I am deferring", 1)
    if len(block) < 2:
        return set()
    lines = block[1].split("\n- ", 1)[0]
    return set(re.findall(r"`(upcoming_changes/[^`]+\.md)`", lines))


def fetch_open_prs(repo: str) -> list[dict[str, Any]]:
    """
    Return the repository's open pull requests with their changed files, through ``gh``.

    Raises
    ------
    RuntimeError
        If ``gh`` is not installed or a call fails.
    """
    gh = shutil.which("gh")
    if gh is None:
        raise RuntimeError("--github needs the gh command; pass --open-prs FILE instead")

    def call(endpoint: str) -> Any:
        done = subprocess.run(  # noqa: S603 - fixed arguments, no shell
            [gh, "api", "--paginate", "--slurp", endpoint],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if done.returncode:
            raise RuntimeError(f"gh api {endpoint} failed: {done.stderr.strip()}")
        pages = json.loads(done.stdout)
        return [item for page in pages for item in page]

    prs = []
    for pr in call(f"repos/{repo}/pulls?state=open&per_page=100"):
        member = opened_by_member(pr, repo)
        # One that holds nothing needs no files: no question, and no answer that can fail.
        files = call(f"repos/{repo}/pulls/{pr['number']}/files?per_page=100") if member else []
        prs.append(
            {
                "number": pr["number"],
                "title": pr.get("title") or "",
                "body": pr.get("body") or "",
                "files": sorted(f["filename"] for f in files),
                "member": member,
            }
        )
    return sorted(prs, key=lambda pr: pr["number"])


#: ``Claims: upcoming_changes/a.md, upcoming_changes/b.md`` or ``Claims:`` then
#: ``- path`` lines; ``Closes note:`` and ``Narrows note:`` (``check_note_links.py``)
#: declare work on a note too.
_CLAIMS_HEAD = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*\*)?(?:claims?|closes\s+note|narrows\s+note)(?:\*\*)?\s*:\s*(?:\*\*)?(.*)$",
    re.IGNORECASE,
)
_NOTE_PATH = re.compile(r"upcoming_changes/[\w./-]+?\.md")


def declared_claims(body: str) -> frozenset[str] | None:
    """
    Return the note paths a pull request body claims explicitly, or ``None``.

    Parameters
    ----------
    body : str
        The pull request body.

    Returns
    -------
    frozenset of str or None
        The paths on ``Claims:``, ``Closes note:`` and ``Narrows note:`` lines
        and on the ``-`` lines right below a ``Claims:`` line; ``None`` when
        the body has none of them, so the caller keeps the older rule (any
        mention of a note claims it).

    Notes
    -----
    **User notes.** Two or more sessions mention notes for many reasons: a
    follow-up found on the way, a note the change narrows, a reference. Only
    a ``Claims:`` block takes a note; everything else in the body is prose.
    ``Claims: none`` claims nothing (a pull request that works no note).
    """
    lines = (body or "").splitlines()
    found: set[str] | None = None
    i = 0
    while i < len(lines):
        head = _CLAIMS_HEAD.match(lines[i])
        if head is None:
            i += 1
            continue
        found = set() if found is None else found
        found.update(_NOTE_PATH.findall(head.group(1)))
        i += 1
        while i < len(lines) and lines[i].lstrip().startswith(("-", "*")):
            found.update(_NOTE_PATH.findall(lines[i]))
            i += 1
    return None if found is None else frozenset(found)


def opened_by_member(pull: dict[str, Any], repo: str) -> bool:
    """
    Return whether a member opened *pull*, an entry of GitHub's list of pull requests.

    Parameters
    ----------
    pull : dict
        The entry as GitHub gives it.
    repo : str
        ``OWNER/NAME`` of the repository.

    Returns
    -------
    bool
        True when GitHub calls the author one of :data:`MEMBERS`, or when the
        branch is in *repo* itself. A robot is no member, wherever its branch is.

    Notes
    -----
    **Developer notes.** GitHub's word depends on who asks: to somebody who may
    not see a membership it says ``CONTRIBUTOR``. Where the branch is, it tells
    everybody, and only who may push there, or belongs to the organization, can
    open a pull request from it. So two people get the same plan. Only for the
    fork of a member does the word alone decide.
    """
    source = (pull.get("head") or {}).get("repo") or {}  # no repository: the fork is gone
    here = (source.get("full_name") or "").lower() == repo.lower()
    robot = (pull.get("user") or {}).get("type") == "Bot"
    return not robot and (here or pull.get("author_association") in MEMBERS)


def from_member(pr: dict[str, Any]) -> bool:
    """
    Return whether this entry of the open pull requests holds notes: its ``member``.

    An entry without ``member`` counts: whoever wrote the list has chosen it.
    :func:`fetch_open_prs` always says it.
    """
    return bool(pr.get("member", True))


def belongs(note: dict[str, Any], area: str) -> bool:
    """
    Return whether *note* is one of *area*, a path such as ``scikitplot/corpus``.

    It is when it is filed in that folder of the ledger, or when its area or
    one of its paths lies in *area*. A note about something larger, such as the
    whole package, is not.
    """
    area = _clean(area)
    inside = [note["path"][len("upcoming_changes/"):], note["area"], *note["footprint"]]
    return any(one == area or one.startswith(area + "/") for one in inside)


def rank(note: dict[str, Any]) -> tuple[int, bool, int, int, int, str]:
    """Return the place of *note* in the order everybody uses (smaller is earlier)."""
    kind = KIND_ORDER.index(note["kind"]) if note["kind"] in KIND_ORDER else len(KIND_ORDER)
    return (
        kind,
        note["type"] in ADDING_TYPES,
        STARTABLE.index(note["status"]),
        note["wide"],
        len(note["footprint"]),
        note["path"],
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def plan(
    notes: Sequence[dict[str, Any]],
    open_prs: Sequence[dict[str, Any]] | None,
    *,
    count: int = 10,
    area: str | None = None,
    deferred: Iterable[str] = (),
) -> dict[str, Any]:
    """
    Choose up to *count* notes that can be worked on at once, from the inputs alone.

    Parameters
    ----------
    notes : sequence of dict
        As :func:`read_notes` returns.
    open_prs : sequence of dict or None
        ``number``, ``title``, ``body``, ``files`` and, when it is known,
        ``member`` per open pull request (:func:`from_member`).
        ``None`` means the list was not given, so claims and busy paths
        are unknown; an empty sequence means there are no open pull
        requests. The report's ``open_prs_given`` keeps the difference.
    count : int, optional
        Most slots. Default: 10.
    area : str or None, optional
        Offer only notes that belong to this path (:func:`belongs`).
    deferred : iterable of str
        Note paths not to offer.

    Returns
    -------
    dict
        ``slots`` (the chosen notes, in order, numbered from 1), ``claimed``
        (note path to the pull requests naming it), ``busy`` (note path to
        the pull requests whose files it overlaps), ``decisions`` (note path
        to what the maintainer has to decide first), ``waiting`` (startable
        notes left out because they overlap a slot), ``shared``,
        ``open_prs`` (the numbers considered), ``not_by_members`` (the
        numbers of the others: they hold nothing), ``open_prs_given``
        (whether *open_prs* was given, even if empty) and ``fingerprint``, a digest
        of everything the choice depends on. A missing list and an empty
        one choose the same slots, so they share the fingerprint.

    Raises
    ------
    ValueError
        If *count* is not a positive integer.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError(f"count must be a positive integer, not {count!r}")
    open_prs_given = open_prs is not None
    not_by_members = [pr["number"] for pr in open_prs or () if not from_member(pr)]
    open_prs = [pr for pr in open_prs or () if from_member(pr)]
    deferred = set(deferred)
    claimed: dict[str, list[int]] = {}
    busy: dict[str, list[int]] = {}
    decisions: dict[str, str] = {}
    candidates = []
    stems: dict[str, int] = {}
    for note in notes:
        stems[Path(note["path"]).stem] = stems.get(Path(note["path"]).stem, 0) + 1
    # A pull request with a ``Claims:`` block claims exactly the notes listed
    # there; one without keeps the older rule (any mention claims).
    declared = {pr["number"]: declared_claims(pr["body"]) for pr in open_prs}
    for note in notes:
        if note["status"] not in STARTABLE or note["path"] in deferred:
            continue
        if area is not None and not belongs(note, area):
            continue
        stem = Path(note["path"]).stem
        names = [
            pr["number"]
            for pr in open_prs
            if note["path"] in pr["files"]
            or (
                note["path"] in declared[pr["number"]]
                if declared[pr["number"]] is not None
                else note["path"] in (pr["body"] + pr["title"])
                or (
                    stems[stem] == 1  # a stem two notes share names neither
                    and re.search(rf"(?<![\w/-]){re.escape(stem)}(?![\w-])", pr["body"] + pr["title"])
                )
            )
        ]
        if names:
            claimed[note["path"]] = names
            continue
        touching = [
            pr["number"]
            for pr in open_prs
            if any(
                overlaps(f, p) for f in pr["files"] if not _shared(f) for p in note["footprint"]
            )
        ]
        if touching:
            busy[note["path"]] = touching
            continue
        if note["decision"]:
            decisions[note["path"]] = note["decision"]
            continue
        candidates.append(note)

    slots: list[dict[str, Any]] = []
    waiting: dict[str, str] = {}
    for note in sorted(candidates, key=rank):
        clash = next(
            (
                slot["path"]
                for slot in slots
                if any(overlaps(a, b) for a in note["footprint"] for b in slot["footprint"])
            ),
            None,
        )
        if clash is not None:
            waiting[note["path"]] = clash
            continue
        if len(slots) < count:
            area_slug = _slug(note["area"].split("/", 1)[-1] or "repo")
            slots.append(
                {
                    **note,
                    "slot": len(slots) + 1,
                    "branch": f"chal/{area_slug}/{Path(note['path']).stem}",
                }
            )
        else:
            waiting[note["path"]] = "(no slot left)"
    digest = hashlib.sha256(
        json.dumps(
            {
                "notes": [
                    [n["path"], n["status"], n["kind"], n["type"], n["footprint"], n["wide"], n["decision"]]
                    for n in notes
                ],
                "prs": [[p["number"], sorted(p["files"])] for p in open_prs],
                "count": count,
                "area": area,
                "deferred": sorted(deferred),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "fingerprint": digest,
        "open_prs": [pr["number"] for pr in open_prs],
        "not_by_members": not_by_members,
        "open_prs_given": open_prs_given,
        "slots": slots,
        "claimed": dict(sorted(claimed.items())),
        "busy": dict(sorted(busy.items())),
        "decisions": dict(sorted(decisions.items())),
        "waiting": dict(sorted(waiting.items())),
        "shared": list(SHARED),
    }


def render(report: dict[str, Any], slot: int | None = None) -> str:
    """Render a :func:`plan` report as Markdown; one slot only when *slot* is given."""
    slots = report["slots"]
    if slot is not None:
        slots = [s for s in slots if s["slot"] == slot]
    out = [
        f"# Next challenges (fingerprint {report['fingerprint']})",
        "",
        f"Open pull requests considered: {', '.join(f'#{n}' for n in report['open_prs']) or 'none'}.",
        "",
    ]
    if report["not_by_members"]:
        out += [f"Not opened by a member, so they hold no note: {', '.join(f'#{n}' for n in report['not_by_members'])}."
                " (GitHub names the member behind a fork only to those who may see the membership.)", ""]
    if not report["open_prs_given"]:
        out += ["**No open pull requests given**: claims and busy paths are unknown;"
                " pass --github or --open-prs FILE.", ""]
    for s in slots:
        out += [
            f"## Slot {s['slot']}: {s['title']}",
            f"- note: `{s['path']}` ({s['kind']}, {s['status']})",
            f"- touches: {', '.join(f'`{p}`' for p in s['footprint']) or '(unknown)'}",
            f"- branch: `{s['branch']}`",
            f"- claim: open a draft pull request now whose body has the line `Claims: {s['path']}`."
            " It holds the note when a member opened it. You are none? Ask a member there before you begin.",
            "",
        ]
    if slot is None:
        out += [
            f"Claimed by open pull requests: {len(report['claimed'])};"
            f" busy (paths in open pull requests): {len(report['busy'])};"
            f" waiting on a slot's paths: {len(report['waiting'])}.",
            "",
        ]
        if report["decisions"]:
            out += ["## Waiting for a decision of the maintainer", ""]
            out += [f"- `{path}`: {asked}" for path, asked in report["decisions"].items()]
            out += [""]
        out += [
            "Shared files (regenerate after rebase, never merge by hand): "
            + ", ".join(f"`{s}`" for s in report["shared"]),
        ]
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Print the slots; exit 2 on bad input, 1 when ``--slot`` names no slot."""
    parser = argparse.ArgumentParser(
        prog="next_challenges.py",
        description="Choose the next ledger notes that many people can work on at once.",
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--slot", type=int, default=None)
    parser.add_argument("--area", default=None, help="only notes of this folder, such as scikitplot/corpus")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--open-prs", type=Path, metavar="FILE")
    source.add_argument("--github", action="store_true")
    parser.add_argument("--repo", default="scikit-plots/scikit-plots")
    parser.add_argument("--check", action="store_true",
                        help="only list the notes whose front matter is broken; exit 1 when there is any")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.check:
            problems = note_problems(args.root)
            print(json.dumps(problems, indent=1) if args.json else "\n".join(problems or ["notes: PASS"]))  # noqa: T201
            return 1 if problems else 0
        if args.open_prs is not None:
            open_prs = json.loads(args.open_prs.read_text(encoding="utf-8"))
        elif args.github:
            open_prs = fetch_open_prs(args.repo)
        else:
            open_prs = None
        report = plan(
            read_notes(args.root),
            open_prs,
            count=args.count,
            area=args.area,
            deferred=deferred_notes(args.root),
        )
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"next_challenges: {exc}", file=sys.stderr)  # noqa: T201
        return 2
    if args.json:
        print(json.dumps(report, indent=1, sort_keys=True))  # noqa: T201
    else:
        print(render(report, args.slot), end="")  # noqa: T201
    if args.slot is not None and not any(s["slot"] == args.slot for s in report["slots"]):
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
