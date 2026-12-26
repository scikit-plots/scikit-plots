# maintenances/_repo/_maintenance/tools/orient.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Print where the work stands, read from the checkout's own records.

Usage::

    python -B maintenances/_repo/_maintenance/tools/orient.py [--pr N] [--json]
        [--open-prs FILE | --github [--repo OWNER/NAME]]

Notes
-----
**User notes.** The first command of a new chat, whoever or whatever runs
it. It lists, from the files in this checkout and nothing else:

* the open ledger: every note under ``upcoming_changes/`` that still needs
  work (``status`` ``open``, ``planned``, ``in-progress`` or ``blocked``, the
  ledger README's lifecycle; ``promoted`` is done), with its status when it
  is not ``open``, marked ``deferred`` when the start template defers it;
* the release-note fragments already filed for the pull request;
* per maintenance area, how many findings ``REVIEW.json`` holds and the next
  free id of each id series, and the first lines of ``RESUME.md``'s
  ``Next action`` section where that file exists. An area that keeps its
  findings in notes and ledgers declares the series in ``MAINTENANCE.json``
  (``"finding_id_series": ["CX-"]``); those ids are counted wherever a
  Markdown record under ``maintenances/`` or ``upcoming_changes/`` names
  them (:func:`record_ids`).

The pull request number and the deferred notes come from the ``FILL IN``
block of ``.claude/new-chat-template.md``, so they are written in one place;
``--pr`` overrides the number for one run. When neither gives a number (the
line is missing, or reads ``auto``), the next one is derived: one more than
the highest pull request number found in the release-note fragment names
and in the ``(#N)`` of the checkout's merge commit subjects
(:func:`next_pr`). The report says where the number came from
(``pr_source``). A fixed number is checked (:func:`pr_checks`): one that is
already merged is a problem, one below the derived number a warning.

The checkout knows merged pull requests only. ``--github`` (or
``--open-prs FILE``, offline) adds what is live: the derived number becomes
one more than the highest number the repository has used, issues and
closed pull requests included (:func:`highest_number`); the open pull
requests are listed; and each startable note is marked ``claimed #N`` or
``busy #N`` by the rules of ``next_challenges.py`` (:func:`state`). Without
either flag the output is unchanged; a bad file or a failing ``gh`` exits 2.

**Developer notes.** Read-only and deterministic: every list is sorted and
nothing is written, so running it twice gives the same output. It uses the
standard library only and never imports ``scikitplot``, so it runs on a tree
whose compiled extensions are not built. A malformed record is reported in
``problems`` rather than raised, because the point is to see the whole state
at once; the exit code is 1 when there is any problem. ``warnings`` are
facts to check that may be legitimate and never change the exit code.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

#: The start template whose FILL IN block names the PR and the deferred notes.
TEMPLATE = Path(".claude/new-chat-template.md")

#: The reading list a new chat starts from.
INIT = Path(".claude/init")

#: The documents that tell a new chat where to read; every path they name
#: must exist (:func:`dead_paths`).
READ_ORDER = (
    INIT,
    TEMPLATE,
    Path("AGENTS.md"),
    Path("maintenances/MAINTAINING.md"),
    Path("maintenances/_repo/_maintenance/FRESH_CHAT_HANDOFF.md"),
)

#: A word that starts at one of the checkout's top-level folders.
_TOP = re.compile(
    r"^(?:\.claude|maintenances|plugins|docs|upcoming_changes|scikitplot|tools"
    r"|libs|galleries)/"
)

#: A file at the checkout root, named bare (``AGENTS.md``).
_ROOT_FILE = re.compile(r"^[A-Z][A-Z_]*\.md$")

#: The FILL IN line; the value is checked separately so a malformed one is
#: reported instead of silently read as missing.
_PR_LINE = re.compile(
    r"^- Pull request number for new fragments:\s*`([^`\n]*)`", re.MULTILINE
)
#: A valid pull request value: a number, or ``auto``.
_PR_VALUE = re.compile(r"^(?:[1-9]\d*|auto)$")
#: The ``(#N)`` a squash merge adds to a commit subject.
_MERGED = re.compile(r"\(#(\d+)\)\s*$")
#: Commit subjects read from the checkout for :func:`next_pr`.
_LOG_DEPTH = 200
_PATH = re.compile(r"`(upcoming_changes/[^`]+\.md)`")
_STATUS = re.compile(r"^status:\s*([A-Za-z_-]+)\s*$", re.MULTILINE)
#: Ledger statuses that still need work (upcoming_changes/README.md). A
#: ``blocked`` note waits on named evidence; hiding it would hide that wait.
_ACTIVE = ("open", "planned", "in-progress", "blocked")
_TITLE = re.compile(r"^title:\s*\"?(.*?)\"?\s*$", re.MULTILINE)
_DECISION = re.compile(r"^decision:[ \t]*\"?(.*?)\"?[ \t]*$", re.MULTILINE)
_ID = re.compile(r"^(?P<prefix>.*?)(?P<number>\d+)$")
_SKIP_NOTES = frozenset({"README.md", "TEMPLATE.md"})
#: An id series an area declares in ``MAINTENANCE.json``
#: (``finding_id_series``): capitals and digits, dash-separated, ending in a
#: dash, such as ``CX-`` or ``LOG-FMT-``.
_SERIES = re.compile(r"^[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-$")
#: The manifest key holding an area's id series written outside REVIEW.json.
SERIES_KEY = "finding_id_series"


def repository_root(start: Path) -> Path:
    """
    Return the checkout root above ``start``.

    Parameters
    ----------
    start : Path
        Any path inside the checkout.

    Returns
    -------
    Path
        The first parent holding both ``upcoming_changes`` and
        ``maintenances``.

    Raises
    ------
    SystemExit
        If no such directory exists above ``start``.
    """
    for candidate in (start, *start.parents):
        if (candidate / "upcoming_changes").is_dir() and (
            candidate / "maintenances"
        ).is_dir():
            return candidate
    msg = f"no checkout root above {start}"
    raise SystemExit(msg)


def template_settings(
    root: Path, problems: list[str] | None = None
) -> tuple[str | None, list[str]]:
    """
    Return the pull request number and deferred notes from the start template.

    Parameters
    ----------
    root : Path
        The checkout root.
    problems : list of str, optional
        Receives a message when the pull request line holds neither a number
        nor ``auto``.

    Returns
    -------
    pr : str or None
        The number in the FILL IN block, or ``None`` when absent, ``auto``
        or malformed.
    deferred : list of str
        Note paths listed under "Notes I am deferring", sorted.
    """
    path = root / TEMPLATE
    if not path.is_file():
        return None, []
    text = path.read_text(encoding="utf-8")
    block = text.split("## 1.", 1)[0]
    match = _PR_LINE.search(block)
    deferred = []
    if "Notes I am deferring" in block:
        part = block.split("Notes I am deferring", 1)[1].split("\n- ", 1)[0]
        deferred = sorted(set(_PATH.findall(part)))
    number = match.group(1).strip() if match else None
    if number is not None and not _PR_VALUE.match(number):
        if problems is not None:
            problems.append(
                f"{TEMPLATE}: pull request line reads `{number}`; "
                "write a number or `auto`"
            )
        number = None
    return (None if number == "auto" else number), deferred


def merged_numbers(root: Path) -> list[int]:
    """
    Return the pull request numbers in the checkout's recent commit subjects.

    Parameters
    ----------
    root : Path
        The checkout root.

    Returns
    -------
    list of int
        The ``N`` of every subject ending in ``(#N)`` among the last
        ``_LOG_DEPTH`` commits of ``HEAD``; empty when the checkout is not a
        git repository or git is not installed (a zip of the tree).
    """
    git = shutil.which("git")
    if git is None or not (root / ".git").exists():
        return []
    try:
        out = subprocess.run(  # noqa: S603 - fixed arguments, no shell
            [git, "-C", str(root), "log", f"-{_LOG_DEPTH}", "--format=%s", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(m.group(1)) for m in map(_MERGED.search, out.splitlines()) if m]


def next_pr(root: Path, merged: list[int] | None = None) -> str | None:
    """
    Return the next pull request number: one more than the highest known.

    Parameters
    ----------
    root : Path
        The checkout root.
    merged : list of int, optional
        :func:`merged_numbers`, when the caller already has them (git is
        then not run a second time).

    Returns
    -------
    str or None
        ``max + 1`` over the release-note fragment numbers and
        :func:`merged_numbers`; ``None`` when neither has any.

    Notes
    -----
    **Developer notes.** A guess, made explicit: a pull request opened
    elsewhere since the checkout (by another chat, or with no fragment) is
    not seen, so ``state`` reports the number as derived. Fragment numbers
    count because a zip of the tree has no git history.
    """
    base = root / "docs/source/whats_new/upcoming_changes"
    known = [
        int(path.name.split(".", 1)[0])
        for path in sorted(base.glob("*/*.rst"))
        if path.name.split(".", 1)[0].isdigit()
    ]
    known += merged_numbers(root) if merged is None else merged
    return str(max(known) + 1) if known else None


def pr_checks(
    pr: str, derived: str | None, merged: list[int], open_numbers: tuple = ()
) -> tuple[list, list]:
    """
    Check a fixed pull request number against what the checkout knows.

    Parameters
    ----------
    pr : str
        The number from the template or ``--pr``.
    derived : str or None
        :func:`next_pr`.
    merged : list of int
        :func:`merged_numbers`.
    open_numbers : tuple of int, optional
        Open pull requests (``--open-prs`` or ``--github``); a ``pr`` among
        them is known to be live and never warned about.

    Returns
    -------
    problems : list of str
        Certain errors: ``pr`` is not a number, or a commit subject on
        ``HEAD`` ends in ``(#pr)``, so that pull request is merged.
    warnings : list of str
        A higher number than ``pr`` is known (``derived`` minus one): stale
        unless ``pr`` is a pull request still open beside newer merged ones.
        ``pr``'s own fragments never trigger it.

    Notes
    -----
    **User notes.** The template line is meant to read ``auto``; a fixed
    number is not updated after a merge and goes stale silently (it read 938
    while the next pull request was 1145).

    **Developer notes.** Only a merged ``(#pr)`` is certain, so only that is
    a problem (exit 1). A number below the derived one is legitimate when two
    pull requests are open at once and the later one merged first; it is
    reported, not failed. A shallow clone sees few commits, so the warning
    is what catches most stale numbers.
    """
    if not _PR_VALUE.match(pr) or pr == "auto":
        return [f"pull request number `{pr}` is not a number"], []
    if int(pr) in merged:
        return [
            f"pull request {pr} is already merged (a commit subject ends in "
            f"(#{pr})): set the template line to `auto` or pass --pr"
        ], []
    highest = int(derived) - 1 if derived is not None else None
    if highest is not None and int(pr) < highest and int(pr) not in open_numbers:
        return [], [
            f"pull request {pr} is below the highest known number {highest} "
            f"(next derived: {derived}): stale unless it is still open; "
            "prefer `auto` in the template"
        ]
    return [], []


def open_notes(root: Path, deferred: list[str]) -> list[dict]:
    """
    Return every note under ``upcoming_changes/`` that still needs work, by path.

    Parameters
    ----------
    root : Path
        The checkout root.
    deferred : list of str
        Paths to mark as deferred.

    Returns
    -------
    list of dict
        ``path``, ``title``, ``status``, ``deferred`` and ``decision`` (what
        the maintainer has to decide first, or empty) for each note whose
        front matter has a status in ``_ACTIVE``.
    """
    notes = []
    for path in sorted((root / "upcoming_changes").rglob("*.md")):
        if path.name in _SKIP_NOTES:
            continue
        head = path.read_text(encoding="utf-8", errors="replace").split("\n---", 1)[0]
        status = _STATUS.search(head)
        if not status or status.group(1) not in _ACTIVE:
            continue
        rel = path.relative_to(root).as_posix()
        title = _TITLE.search(head)
        decision = _DECISION.search(head)
        notes.append(
            {
                "path": rel,
                "title": title.group(1) if title else "",
                "status": status.group(1),
                "deferred": rel in deferred,
                "decision": decision.group(1) if decision else "",
            }
        )
    return notes


def fragments(root: Path, pr: str | None) -> list[str]:
    """Return the release-note fragments filed for ``pr``, sorted."""
    if pr is None:
        return []
    base = root / "docs/source/whats_new/upcoming_changes"
    return sorted(
        path.relative_to(base).as_posix() for path in base.glob(f"*/{pr}.*.rst")
    )


def other_fragment_numbers(root: Path, pr: str | None) -> dict[str, int]:
    """
    Return how many fragments each other pull request number has.

    Parameters
    ----------
    root : Path
        The checkout root.
    pr : str or None
        The pull request this chat works on.

    Returns
    -------
    dict of str to int
        Number to fragment count, sorted, ``pr`` itself left out.

    Notes
    -----
    **Developer notes.** A pull request's fragments are named after its
    number, which is known only once it is opened; a renumbered PR leaves
    every fragment under the old number. ``state`` reports that as a problem
    when ``pr`` has none, instead of printing an empty list that looks fine.
    """
    base = root / "docs/source/whats_new/upcoming_changes"
    counts: dict[str, int] = {}
    for path in sorted(base.glob("*/*.rst")):
        number = path.name.split(".", 1)[0]
        if number.isdigit() and number != pr:
            counts[number] = counts.get(number, 0) + 1
    return dict(sorted(counts.items()))


def next_ids(ids: list[str]) -> dict[str, str]:
    """
    Return the next free id of each id series.

    Parameters
    ----------
    ids : list of str
        Finding ids such as ``CP-119`` or ``LOG-FMT-001``.

    Returns
    -------
    dict of str to str
        Series prefix to its next id, zero-padded as the series is.

    Examples
    --------
    >>> next_ids(["CP-9", "CP-119", "LOG-FMT-001"])
    {'CP-': 'CP-120', 'LOG-FMT-': 'LOG-FMT-002'}
    """
    best: dict[str, tuple[int, int]] = {}
    for one in ids:
        match = _ID.match(one)
        if not match:
            continue
        number = int(match.group("number"))
        width = len(match.group("number"))
        prefix = match.group("prefix")
        old = best.get(prefix, (-1, 0))
        best[prefix] = (max(old[0], number), max(old[1], width))
    return {
        prefix: f"{prefix}{number + 1:0{width}d}"
        for prefix, (number, width) in sorted(best.items())
    }


def declared_series(folder: Path, root: Path, problems: list[str]) -> list[str]:
    """
    Return the id series an area declares in its ``MAINTENANCE.json``.

    Parameters
    ----------
    folder : Path
        The area folder, ``maintenances/<area>``.
    root : Path
        The checkout root, for messages.
    problems : list of str
        Receives a message for an unreadable manifest or a malformed
        declaration.

    Returns
    -------
    list of str
        The sorted prefixes of :data:`SERIES_KEY`; empty when the area has no
        manifest or declares none.

    Notes
    -----
    **User notes.** An area whose findings live in its ledger rather than in
    ``REVIEW.json`` declares the series once, for example
    ``"finding_id_series": ["CX-"]``; :func:`record_ids` then finds them.

    **Developer notes.** Declared, never guessed: scanning for any
    ``WORD-NN`` would count ``UTF-8``, ``SHA-256`` and round labels as ids.
    """
    manifest = folder / "MAINTENANCE.json"
    if not manifest.is_file():
        return []
    try:
        document = json.loads(manifest.read_text(encoding="utf-8"))
    except ValueError as error:
        problems.append(f"{manifest.relative_to(root).as_posix()}: {error}")
        return []
    if not isinstance(document, dict) or SERIES_KEY not in document:
        return []
    value = document[SERIES_KEY]
    if not (isinstance(value, list) and value) or not all(
        isinstance(one, str) and _SERIES.match(one) for one in value
    ):
        problems.append(
            f"{manifest.relative_to(root).as_posix()}: {SERIES_KEY} must be a "
            "non-empty list of prefixes such as 'CX-'"
        )
        return []
    return sorted(set(value))


def record_texts(root: Path) -> list[str]:
    """
    Return the text of every Markdown record that may name a finding id.

    Parameters
    ----------
    root : Path
        The checkout root.

    Returns
    -------
    list of str
        Every ``*.md`` under ``maintenances/`` and ``upcoming_changes/``, read
        once, in path order.
    """
    paths = sorted(
        {*sorted((root / "maintenances").rglob("*.md")), *sorted((root / "upcoming_changes").rglob("*.md"))}
    )
    return [path.read_text(encoding="utf-8", errors="replace") for path in paths]


def record_ids(texts: list[str], prefix: str) -> list[str]:
    """
    Return every id of one series written in the records.

    Parameters
    ----------
    texts : list of str
        :func:`record_texts`.
    prefix : str
        A declared series, such as ``CX-``.

    Returns
    -------
    list of str
        Distinct ids, sorted, with their padding as written.

    Examples
    --------
    >>> record_ids(["CX-05 and CX-46 to CX-53; XCX-99, CX-7b"], "CX-")
    ['CX-05', 'CX-46', 'CX-53']
    """
    token = re.compile(
        r"(?<![A-Za-z0-9_-])" + re.escape(prefix) + r"(\d+)(?![A-Za-z0-9_])"
    )
    found = {
        prefix + digits
        for text in texts
        if prefix in text
        for digits in token.findall(text)
    }
    return sorted(found)


def _id_key(one: str) -> tuple:
    """Return ``(prefix, number)`` of an id, or the id itself when unnumbered."""
    match = _ID.match(one)
    return (match.group("prefix"), int(match.group("number"))) if match else (one,)


def areas(root: Path, problems: list[str]) -> list[dict]:
    """
    Return each maintenance area's findings, next ids and next action.

    Parameters
    ----------
    root : Path
        The checkout root.
    problems : list of str
        Receives unreadable records and series declared twice.

    Returns
    -------
    list of dict
        Per area with a ``REVIEW.json`` or a ``MAINTENANCE.json``: ``area``,
        ``findings`` (entries in ``REVIEW.json``), ``ledger_ids`` (ids of its
        declared series found only in the Markdown records), ``next_ids``
        (over both, the maximum of each series) and ``next_action``.
    """
    out = []
    folders = sorted(
        {
            path.parent
            for name in ("REVIEW.json", "MAINTENANCE.json")
            for path in (root / "maintenances").glob(f"*/{name}")
        }
    )
    owners: dict[str, str] = {}
    texts: list[str] | None = None
    for folder in folders:
        area = folder.name
        ids: list[str] = []
        review = folder / "REVIEW.json"
        if review.is_file():
            try:
                document = json.loads(review.read_text(encoding="utf-8"))
            except ValueError as error:
                problems.append(f"{review.relative_to(root)}: {error}")
                continue
            findings = document.get("findings", []) if isinstance(document, dict) else []
            ids = [f.get("id", "") for f in findings if isinstance(f, dict)]
        extra: set[str] = set()
        for prefix in declared_series(folder, root, problems):
            if prefix in owners:
                problems.append(
                    f"id series {prefix} is declared by both {owners[prefix]} "
                    f"and {area}"
                )
                continue
            owners[prefix] = area
            if texts is None:
                texts = record_texts(root)
            extra.update(record_ids(texts, prefix))
        # The same finding may be written with other padding (X-4, X-04):
        # count and compare by series and number, not by spelling.
        known = {_id_key(one) for one in ids}
        extra_keys = {_id_key(one) for one in extra} - known
        resume = folder / "_maintenance" / "RESUME.md"
        action = ""
        if resume.is_file():
            text = resume.read_text(encoding="utf-8")
            if "\n## Next action" in text:
                section = text.split("\n## Next action", 1)[1].split("\n## ", 1)[0]
                lines = [line for line in section.strip().splitlines() if line]
                action = " ".join(lines[:2])
        out.append(
            {
                "area": area,
                "findings": len(ids),
                "ledger_ids": len(extra_keys),
                "next_ids": next_ids(ids + sorted(extra)),
                "next_action": action,
            }
        )
    return out


def dead_paths(root: Path) -> list[str]:
    """
    Return every repository path a read-order document names that does not exist.

    Parameters
    ----------
    root : Path
        The checkout root.

    Returns
    -------
    list of str
        Sorted ``"<document>: <path>"`` entries; empty when every path
        resolves. A missing document is reported as itself.

    Notes
    -----
    **User notes.** The documents a new chat follows to find its way
    (:data:`READ_ORDER`) must never send it to a file that moved. A path is
    any word inside backticks that starts at a top-level folder
    (:data:`_TOP`), whether alone or inside a command line, plus in
    ``.claude/init`` a bare root file such as ``AGENTS.md``. Words with
    ``<placeholders>``, ``*`` or ``{`` are patterns, not paths, and are
    skipped.

    **Developer notes.** Only the read-order documents are checked, not every
    record: ``maintenances/README.md`` names retired locations on purpose,
    and history quotes old paths verbatim. ``check_records.py`` already
    checks Markdown links; this catches backticked paths, which it does not.
    """
    out = []
    for document in READ_ORDER:
        path = root / document
        if not path.is_file():
            out.append(f"{document.as_posix()}: (the document itself)")
            continue
        words = set()
        for token in re.findall(r"`([^`\n]+)`", path.read_text(encoding="utf-8")):
            for word in token.split():
                if set("<*{") & set(word):
                    continue
                if _TOP.match(word) or (document == INIT and _ROOT_FILE.match(word)):
                    words.add(word.rstrip(".,;:"))
        out.extend(
            f"{document.as_posix()}: {word}"
            for word in sorted(words)
            if not (root / word).exists()
        )
    return out


def _next_challenges():
    """Load the sibling ``next_challenges.py``: one claim rule for both tools."""
    path = Path(__file__).resolve().with_name("next_challenges.py")
    spec = importlib.util.spec_from_file_location("_orient_next_challenges", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_open_prs(path: Path) -> list[dict]:
    """
    Read and check an ``--open-prs`` file.

    Parameters
    ----------
    path : Path
        A JSON list of ``{"number", "title", "body", "files"}`` and, when it
        is known, ``member`` (true or false): the format
        ``next_challenges.py --open-prs`` reads.

    Returns
    -------
    list of dict
        One entry per pull request; ``title`` and ``body`` default to ``""``
        and ``files`` to ``[]``. ``member`` is there only when the file has it.

    Raises
    ------
    ValueError
        If the file cannot be read or an entry is malformed; the message
        names the file and the first bad entry.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"--open-prs {path}: {error}") from None
    if not isinstance(data, list):
        raise ValueError(f"--open-prs {path}: expected a JSON list")
    prs = []
    for index, item in enumerate(data):
        number = item.get("number") if isinstance(item, dict) else None
        fields = (item.get("title", ""), item.get("body", "")) if number else ()
        who = {"member": item["member"]} if number and "member" in item else {}
        files = item.get("files", []) if number else None
        if not (
            type(number) is int
            and number > 0
            and all(isinstance(one, str) for one in fields)
            and all(isinstance(one, bool) for one in who.values())
            and isinstance(files, list)
            and all(isinstance(one, str) for one in files)
        ):
            raise ValueError(
                f"--open-prs {path}: entry {index} needs a positive integer "
                "number, string title and body, a list of file paths, and true or "
                "false for member when it is there"
            )
        prs.append({"number": number, "title": fields[0], "body": fields[1],
                    "files": files, **who})
    return prs


def highest_number(repo: str) -> int | None:
    """
    Return the highest issue or pull request number ``repo`` has used, via ``gh``.

    Parameters
    ----------
    repo : str
        ``OWNER/NAME``.

    Returns
    -------
    int or None
        ``None`` for a repository with no issues or pull requests.

    Raises
    ------
    RuntimeError
        If ``gh`` is missing or the call fails.

    Notes
    -----
    **Developer notes.** Issues and pull requests share one number
    sequence, and closed or unmerged ones use numbers too, so only the
    newest created item gives the next number. One request, no
    ``--paginate`` (that would walk every issue).
    """
    gh = shutil.which("gh")
    if gh is None:
        raise RuntimeError("--github needs the gh command; pass --open-prs FILE instead")
    endpoint = f"repos/{repo}/issues?state=all&sort=created&direction=desc&per_page=1"
    done = subprocess.run(  # noqa: S603 - fixed arguments, no shell
        [gh, "api", endpoint], capture_output=True, text=True, timeout=120, check=False
    )
    if done.returncode:
        raise RuntimeError(f"gh api {endpoint} failed: {done.stderr.strip()}")
    items = json.loads(done.stdout)
    return int(items[0]["number"]) if items else None


def state(
    root: Path,
    pr: str | None = None,
    open_prs: list[dict] | None = None,
    highest: int | None = None,
) -> dict:
    """
    Return the whole state as one mapping.

    Parameters
    ----------
    root : Path
        The checkout root.
    pr : str, optional
        Pull request number; defaults to the start template's.
    open_prs : list of dict, optional
        Open pull requests (:func:`read_open_prs`). ``None`` (the default)
        keeps the report offline and unchanged.
    highest : int, optional
        :func:`highest_number`, the highest number the repository has used.

    Returns
    -------
    dict
        ``pr``, ``pr_source`` (``"--pr"``, ``"template"`` or ``"derived"``),
        ``open_notes``, ``fragments``, ``areas``, ``problems`` and
        ``warnings`` (facts to check that do not fail the run; see
        :func:`pr_checks`). With ``open_prs``, also ``open_prs`` (their
        numbers) and, per note, ``claimed_by`` and ``busy_with``.

    Notes
    -----
    **User notes.** Without open pull requests the derived number only
    sees merged ones, so it can repeat the number of one still open.

    **Developer notes.** Claims and overlaps come from
    ``next_challenges.plan``, so both tools agree. It marks startable notes
    only (``planned``, ``open``), never a deferred one.
    """
    problems: list[str] = []
    warnings: list[str] = []
    template_pr, deferred = template_settings(root, problems)
    merged = merged_numbers(root)
    derived = next_pr(root, merged)
    numbers = sorted({one["number"] for one in open_prs or []})
    if open_prs is not None:
        known = numbers + ([highest] if highest is not None else [])
        known += [int(derived) - 1] if derived is not None else []
        derived = str(max(known) + 1) if known else None
    if pr == "auto":
        # Asked for explicitly: derive even when the template has a number.
        source, pr = "derived", derived
    else:
        source = "--pr" if pr else "template" if template_pr else "derived"
        pr = pr or template_pr or derived
    if pr is None:
        problems.append(f"no pull request number: fill in {TEMPLATE} or pass --pr")
    elif source != "derived":
        found, warned = pr_checks(pr, derived, merged, tuple(numbers))
        problems.extend(found)
        warnings.extend(warned)
    missing = [p for p in deferred if not (root / p).is_file()]
    problems.extend(f"deferred note not found: {p}" for p in missing)
    problems.extend(f"dead path in {entry}" for entry in dead_paths(root))
    filed = fragments(root, pr)
    others = other_fragment_numbers(root, pr)
    if source != "derived" and pr is not None and not filed and others:
        found = ", ".join(f"{number} ({count})" for number, count in others.items())
        problems.append(
            f"no fragments are filed under {pr}, but some are under {found}: "
            "rename them, or fix the number in the template"
        )
    notes = open_notes(root, deferred)
    report = {
        "pr": pr,
        "pr_source": source,
        "open_notes": notes,
        "fragments": filed,
        "areas": areas(root, problems),
        "problems": problems,
        "warnings": warnings,
    }
    if open_prs is not None:
        challenges = _next_challenges()
        planned = challenges.plan(
            challenges.read_notes(root), open_prs, count=1, deferred=deferred
        )
        for note in notes:
            note["claimed_by"] = planned["claimed"].get(note["path"], [])
            note["busy_with"] = planned["busy"].get(note["path"], [])
        report["open_prs"] = numbers
    return report


def render(report: dict) -> str:
    """Return the report as plain text."""
    source = report.get("pr_source", "template")
    shown = f"{report['pr']} (derived: next after the highest known)"
    lines = [
        f"pull request: {shown if source == 'derived' else report['pr']}",
    ]
    if "open_prs" in report:
        listed = ", ".join(f"#{n}" for n in report["open_prs"]) or "(none)"
        lines.append(f"open pull requests: {listed}")
    lines += ["", "open ledger:"]
    for note in report["open_notes"]:
        marks = ([] if note["status"] == "open" else [note["status"]]) + (
            ["deferred"] if note["deferred"] else []
        ) + (["waits for a decision"] if note.get("decision") else [])
        for key, word in (("claimed_by", "claimed"), ("busy_with", "busy")):
            if note.get(key):
                marks.append(f"{word} " + ", ".join(f"#{n}" for n in note[key]))
        mark = f" ({', '.join(marks)})" if marks else ""
        lines.append(f"  {note['path']}{mark}")
    lines += ["", f"fragments for {report['pr']}:"]
    lines += [f"  {one}" for one in report["fragments"]] or ["  (none)"]
    lines += ["", "areas with findings:"]
    for area in report["areas"]:
        if not (area["findings"] or area["next_ids"] or area["next_action"]):
            continue
        ids = ", ".join(area["next_ids"].values()) or "(no ids)"
        counted = f"{area['findings']} findings"
        if area.get("ledger_ids"):
            counted += f" + {area['ledger_ids']} ids in notes and ledgers"
        lines.append(f"  {area['area']}: {counted}; next {ids}")
        if area["next_action"]:
            lines.append(f"    next action: {area['next_action'][:200]}")
    for key in ("warnings", "problems"):
        if report.get(key):
            lines += ["", f"{key}:"] + [f"  {p}" for p in report[key]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Print the state; exit 1 when any record could not be read, 2 on bad input."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--pr",
        help="pull request number, or 'auto' to derive the next one"
        " (default: the template's)",
    )
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="checkout")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--open-prs", type=Path, metavar="FILE",
        help="JSON list of open pull requests (next_challenges.py format)",
    )
    source.add_argument(
        "--github", action="store_true",
        help="read open pull requests and the highest used number with gh",
    )
    parser.add_argument("--repo", default="scikit-plots/scikit-plots")
    args = parser.parse_args(argv)
    if args.pr is not None and not _PR_VALUE.match(args.pr):
        parser.error(f"--pr must be a number or 'auto', not {args.pr!r}")
    open_prs, highest = None, None
    try:
        if args.open_prs is not None:
            open_prs = read_open_prs(args.open_prs)
        elif args.github:
            highest = highest_number(args.repo)
            open_prs = _next_challenges().fetch_open_prs(args.repo)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        sys.stderr.write(f"orient: {error}\n")
        return 2
    report = state(repository_root(args.root.resolve()), args.pr, open_prs, highest)
    if args.json:
        sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    else:
        sys.stdout.write(render(report))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
