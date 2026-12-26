#!/usr/bin/env python3
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Write the prompt that turns one ledger note into one pull request.

Usage (from the root of a scikit-plots checkout)::

    P=plugins/scikitplot-dev/skills/scikitplot-note-to-pr/scripts/pr_prompt.py
    python -B $P --github                  # the next free note
    python -B $P --github --slot 3 corpus  # the third free one of a submodule
    python -B $P rtf-reader                # exactly this note
    python -B $P --review corpus           # no note: look for new faults
    python -B $P --github --decisions      # what the maintainer has to decide
    python -B $P --questions FILE...       # the questions for code just written
    python -B $P --all DIR --zip FILE      # every prompt, and one table
    python -B $P --check                   # are the three texts in order?

Notes
-----
**User notes.** The text of a prompt is not in this program. It is in three
files of ``references/``, which anybody can change without code:

``template.md``
    The prompt in parts, from top to bottom. A part, or one line of it, can
    have a condition (``<!-- when: way=repair; area=scikitplot/corpus -->``):
    ``;`` means and, ``,`` means or, ``!=`` means not. A field looks like
    ``{title}``.
``questions.md``
    The questions, in groups. Each group says what in the code calls for it.
``policy.json``
    The ways of working and when each applies, the sizes, and the limits.

A mistake in one of them stops the program, with the file and the line.

The same commit, the same open pull requests and the same three texts give
the same bytes: there is no time and no random order in a prompt. Python 3.8
counts lines inside f-strings differently and cannot read newer syntax, so a
place can differ there. What the program cannot know (no ``gh``, no history),
the prompt says.

Exit codes: 0 done, 1 nothing is free (or the named note is not; the reason is
printed), 2 wrong input.

**Developer notes.** Standard library only, Python 3.8. It reads the checkout,
``git`` and, with ``--github``, the open pull requests through ``gh``; it
writes nothing but ``--all DIR`` and ``--zip FILE``, both outside of the
checkout. Which note is free comes from ``next_challenges.py``, so everybody
gets the same order from both programs.

A prompt holds text of the checkout only. Of a pull request it prints the
number and never a word: a stranger can write there.

:func:`vocabulary` lists what a condition can ask, :data:`FIELDS` what a field
can bring. Code is read as a syntax tree and never imported.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import collections
import concurrent.futures
import difflib
import fnmatch
import functools
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.parse
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, FrozenSet, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parent / "references"
#: Where the program is in a checkout; prompts name it.
SELF = "plugins/scikitplot-dev/skills/scikitplot-note-to-pr/scripts/pr_prompt.py"
CHALLENGES = "maintenances/_repo/_maintenance/tools/next_challenges.py"
LANES = "tools/maint_tools/numpy_floor_lanes.json"
GATES = "plugins/scikitplot-dev/skills/scikitplot-pr-review-flow/references/gates-by-path.md"
AREA_OF = "plugins/scikitplot-dev/skills/scikitplot-pr-walkthrough/scripts/pr_paths.py"
SECURITY = "tools/maint_tools/security_review.py"
STANDIN = "tools/maint_tools/submodule_check.py"
FRAGMENTS = "docs/source/whats_new/upcoming_changes"
#: The file that says a folder was written by ``--all``, and which files are ours.
MARKER = ".pr_prompt.json"
#: The same for a zip.
ZIP_COMMENT = b"written by pr_prompt.py"
NOT_KNOWN = "not known"
#: What a note can be. ``free`` without ``--github`` means: as far as this
#: checkout knows.
STATES = ("free", "claimed", "busy", "decision", "blocked", "in-progress", "promoted", "deferred")


class TextError(ValueError):
    """A mistake in a text or a setting, with its file and line."""

    def __init__(self, place: str, line: int, what: str) -> None:
        super().__init__(f"{place}:{line}: {what}")


class NotFree(Exception):
    """Nothing can be started: the message says why."""


# ---------------------------------------------------------------------------
# Conditions: `way=repair, add; area!=scikitplot/corpus`


class Condition(NamedTuple):
    """One ``key=value, value`` of a ``when:`` line."""

    key: str
    unless: bool
    values: Tuple[str, ...]


#: Keys whose values are paths. ``area`` is true for a path and everything
#: below it; ``touches`` also when the note names a folder around the path.
PATH_KEYS = ("area", "touches")
_CONDITION = re.compile(r"^([a-z]+)\s*(!?=)\s*(.+)$")
_WHEN = re.compile(r"<!--\s*when:\s*(.*?)\s*-->")
_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)
_FIELD = re.compile(r"\{(\w+)\}")
#: The number of a pull request in the first line of a merged commit.
_NUMBER = re.compile(r"\(#(\d+)\)\s*$|^Merge pull request #(\d+)\b")


def parse_when(text: str, place: str, line: int, known: Dict[str, Optional[FrozenSet[str]]]) -> Tuple[Condition, ...]:
    """
    Return the conditions of a ``when:`` text; all of them have to be true.

    Raises
    ------
    TextError
        For a key or a value that nothing can ever have. Such a part would
        never appear, and nobody would notice.
    """
    found = []
    for piece in text.split(";"):
        match = _CONDITION.match(piece.strip())
        if match is None:
            raise TextError(place, line, f"not a condition 'key=value': {piece.strip()!r}")
        key, sign, rest = match.groups()
        if key not in known:
            raise TextError(place, line, f"unknown condition {key!r}; known: {', '.join(sorted(known))}")
        values = tuple(value.strip().rstrip("/") for value in rest.split(","))
        for value in values:
            allowed = known[key]
            if not value or (allowed is not None and value not in allowed):
                hint = f"; known: {', '.join(sorted(allowed))}" if allowed is not None else ""
                raise TextError(place, line, f"unknown value {value!r} of {key!r}{hint}")
        found.append(Condition(key, sign == "!=", values))
    return tuple(found)


def _inside(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder + "/")


def holds(conditions: Iterable[Condition], state: Dict[str, FrozenSet[str]]) -> bool:
    """Return whether every condition is true for *state*."""
    for key, unless, values in conditions:
        have = state[key]
        if key == "area":
            true = any(_inside(one, value) for one in have for value in values)
        elif key == "touches":
            true = any(_inside(one, value) or _inside(value, one) for one in have for value in values)
        else:
            true = not have.isdisjoint(values)
        if true == unless:
            return False
    return True


# ---------------------------------------------------------------------------
# The three texts


class Line(NamedTuple):
    """One line of a part, with the conditions that it has of its own."""

    number: int
    text: str
    when: Tuple[Condition, ...]


class Part(NamedTuple):
    """One part of the template."""

    name: str
    when: Tuple[Condition, ...]
    lines: Tuple[Line, ...]


class Group(NamedTuple):
    """One group of questions, and what in the code calls for it."""

    name: str
    title: str
    find: Dict[str, Tuple[str, ...]]
    questions: str


class Texts(NamedTuple):
    """The three texts, read and checked."""

    #: The file of the template, to name it in an error.
    place: str
    parts: Tuple[Part, ...]
    groups: Tuple[Group, ...]
    policy: Dict[str, Any]
    #: The way, the first word of the title, the heart, and when it applies.
    ways: Tuple[Tuple[str, str, str, Tuple[Condition, ...]], ...]


#: What a group of ``questions.md`` can look for (:func:`read_module`).
FIND = ("calls", "imports", "bases", "params", "names", "defines", "optional", "files")
_HEAD = re.compile(r"^## (part|group): *(\S+)\s*$")


def _sections(text: str, place: str, word: str) -> List[Tuple[str, int, List[Tuple[int, str]]]]:
    """Return ``(name, line, lines)`` for each ``## <word>: NAME``; text before the first is for the editor."""
    found: List[Tuple[str, int, List[Tuple[int, str]]]] = []
    for number, line in enumerate(text.split("\n"), 1):
        head = _HEAD.match(line)
        if head is not None:
            if head.group(1) != word:
                raise TextError(place, number, f"a {head.group(1)!r} in a file of {word}s")
            if head.group(2) in {name for name, _, _ in found}:
                raise TextError(place, number, f"a second {word} {head.group(2)!r}")
            found.append((head.group(2), number, []))
        elif line.startswith(f"## {word}"):
            raise TextError(place, number, f"write '## {word}: name'")
        elif found:
            found[-1][2].append((number, line))
    if not found:
        raise TextError(place, 1, f"no '## {word}: name'")
    return found


def parse_template(text: str, place: str, known: Dict[str, Optional[FrozenSet[str]]]) -> Tuple[Part, ...]:
    """Return the parts of the template in their order."""
    parts = []
    for name, _, lines in _sections(text, place, "part"):
        when: Tuple[Condition, ...] = ()
        kept: List[Line] = []
        for number, line in lines:
            own: Tuple[Condition, ...] = ()
            comment = _COMMENT.search(line)
            if comment is not None:
                asked = _WHEN.search(line)
                if asked is None or line[asked.end():].strip():
                    raise TextError(place, number, "a comment is '<!-- when: ... -->' at the end of a line")
                own = parse_when(asked.group(1), place, number, known)
                line = line[: asked.start()].rstrip()
                if not line:
                    if any(one.text for one in kept) or when:
                        raise TextError(place, number, "a condition on a line of its own belongs right below '## part:'")
                    when = own
                    continue
            elif "<!--" in line or "-->" in line:
                raise TextError(place, number, "a comment has to begin and end on one line")
            kept.append(Line(number, line.rstrip(), own))
        if not any(line.text for line in kept):
            raise TextError(place, lines[0][0] if lines else 1, f"part {name!r} is empty")
        parts.append(Part(name, when, tuple(kept)))
    return tuple(parts)


def parse_questions(text: str, place: str) -> Tuple[Group, ...]:
    """Return the groups of questions in their order."""
    groups = []
    for name, start, lines in _sections(text, place, "group"):
        title = ""
        find: Dict[str, Tuple[str, ...]] = {}
        body: List[str] = []
        for number, line in lines:
            key, colon, rest = line.partition(":")
            if not title and line.strip():
                title = line.strip()
            elif colon and key.startswith("find "):
                kind = key[len("find "):].strip()
                values = tuple(value.strip() for value in rest.split(",") if value.strip())
                if kind not in FIND or not values:
                    raise TextError(place, number, f"write 'find KIND: pattern, pattern'; kinds: {', '.join(FIND)}")
                find[kind] = find.get(kind, ()) + values
            else:
                body.append(line.rstrip())
        questions = "\n".join(body).strip()
        if not title or title.startswith(("-", "find ")) or not find or not questions.startswith("- "):
            raise TextError(place, start, f"group {name!r} needs a title, a 'find' line and questions that begin with '- '")
        groups.append(Group(name, title, find, questions))
    return tuple(groups)


#: The settings and the type of each.
_POLICY = {
    "format": int, "about": str, "repository": str, "attribution": str, "made_by": str, "repaired_by": str, "ways": list, "sizes": list,
    "limits": dict, "records": list, "import_names": dict, "repositories": dict,
}
#: What ``.claude/contributor-profile.md`` offers.
_ATTRIBUTIONS = ("model-only", "full", "none")
_LIMITS = (
    "places", "files", "names", "notes", "pages", "headings", "changes", "public_names", "with_code_kb",
)


def parse_policy(text: str, place: str) -> Dict[str, Any]:
    """Return the settings; the conditions of the ways are read later (:func:`load_texts`)."""
    def line_of(word: str) -> int:
        return text[: max(text.find(f'"{word}"'), 0)].count("\n") + 1

    def no_twins(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        seen: Dict[str, Any] = {}
        for key, value in pairs:
            if key in seen:
                raise TextError(place, line_of(key), f"a second {key!r}")
            seen[key] = value
        return seen

    try:
        policy = json.loads(text, object_pairs_hook=no_twins)
    except json.JSONDecodeError as exc:
        raise TextError(place, exc.lineno, f"not JSON: {exc.msg}") from exc
    if not isinstance(policy, dict):
        raise TextError(place, 1, "not an object")
    for key, kind in _POLICY.items():
        if not isinstance(policy.get(key), kind):
            raise TextError(place, line_of(key), f"{key!r} is missing, or not a {kind.__name__}")
    for key in policy:
        if key not in _POLICY:
            raise TextError(place, line_of(key), f"unknown setting {key!r}")
    if policy["format"] != 1:
        raise TextError(place, line_of("format"), f"format {policy['format']!r} is newer than this program")
    if policy["attribution"] not in _ATTRIBUTIONS:
        raise TextError(place, line_of("attribution"), f"'attribution' has to be one of: {', '.join(_ATTRIBUTIONS)}")
    for key in _LIMITS:
        value = policy["limits"].get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise TextError(place, line_of(key), f"the limit {key!r} has to be a number above 0")
    for name, keys in (("ways", ("way", "when", "title", "heart")), ("sizes", ("size", "files", "lines", "result"))):
        for entry in policy[name]:
            if not isinstance(entry, dict) or set(entry) != set(keys):
                raise TextError(place, line_of(name), f"each of {name!r} has exactly: {', '.join(keys)}")
    return policy


def load_texts(root: Path, folder: Path, *, areas: Iterable[str]) -> Texts:
    """
    Read and check the three texts.

    Parameters
    ----------
    root : Path
        The checkout: a path in a condition has to exist there.
    folder : Path
        Where the three files are.
    areas : iterable of str
        Areas of open notes. They count as paths too: a submodule that does not
        exist yet can have a part of its own.

    Raises
    ------
    TextError
        For the first mistake, with its file and line.
    """
    def read(name: str) -> Tuple[str, str]:
        path = folder / name
        text = path.read_text(encoding="utf-8")
        try:
            place = path.relative_to(root).as_posix()
        except ValueError:
            place = path.as_posix()
        for number, line in enumerate(text.split("\n"), 1):
            if not line.isascii():
                raise TextError(place, number, "new text is ASCII only")
        return text, place

    text, place = read("policy.json")
    policy = parse_policy(text, place)
    ways = [entry["way"] for entry in policy["ways"]]
    raw, questions_place = read("questions.md")
    groups = parse_questions(raw, questions_place)
    known = vocabulary(root, ways, [group.name for group in groups], policy)
    areas = set(areas)

    def check_paths(conditions: Iterable[Condition], where: str, number: int) -> None:
        for one in conditions:
            for value in one.values if one.key in PATH_KEYS else ():
                if not (root / value).exists() and not any(_inside(area, value) for area in areas):
                    raise TextError(where, number, f"no such path: {value!r}")

    parsed = []
    for entry in policy["ways"]:
        number = text[: text.find(json.dumps(entry["when"]))].count("\n") + 1
        when = parse_when(entry["when"], place, number, known) if entry["when"] else ()
        check_paths(when, place, number)
        parsed.append((entry["way"], entry["title"], entry["heart"], when))
    if not parsed or parsed[-1][3]:
        raise TextError(place, text[: text.find('"ways"')].count("\n") + 1, "the last way needs an empty 'when': it takes the rest")
    raw, place = read("template.md")
    parts = parse_template(raw, place, known)
    for part in parts:
        check_paths(part.when, place, part.lines[0].number)
        for line in part.lines:
            check_paths(line.when, place, line.number)
            for name in _FIELD.findall(line.text):
                if name not in FIELDS:
                    raise TextError(place, line.number, f"unknown field {{{name}}}; --fields lists them all")
    return Texts(place, parts, groups, policy, tuple(parsed))


def vocabulary(root: Path, ways: Iterable[str], groups: Iterable[str], policy: Dict[str, Any]) -> Dict[str, Optional[FrozenSet[str]]]:
    """Return the keys a condition can have, each with its values (``None``: a path)."""
    choices = _load(root, CHALLENGES).template_choices(root)
    yes_no = frozenset({"yes", "no"})
    return {
        "mode": frozenset({"note", "review"}),
        "way": frozenset(ways) | {"review"},
        "kind": frozenset(choices["kind"]) | {"none"},
        "type": frozenset(choices["towncrier_type"]) | {"none"},
        "release": frozenset(choices["release_note"]) | {"none"},
        "status": frozenset(_load(root, CHALLENGES).STATUSES) | {"none"},
        "state": frozenset(STATES),
        "area": None,
        "touches": None,
        "attribution": frozenset(_ATTRIBUTIONS),
        "uses": frozenset(groups) | {"nothing"},
        "files": frozenset({"none", "one", "few", "many"}),
        "spoken": yes_no,
        "wide": yes_no,
        "exists": yes_no,
        "whole": yes_no,
        "decision": yes_no,
        "code": yes_no,
        "copy": yes_no,
        "github": yes_no,
        "main": frozenset({"newest", "ahead", "other", "unknown"}),
        "onmain": yes_no | {"unknown"},
        "anyway": yes_no,
        "takeover": yes_no,
        "deselected": yes_no,
        "lane": frozenset({"standin", "build", "new", "none"}),
        "tests": yes_no,
        "partial": yes_no,
        "optional": yes_no,
        "skill": yes_no,
        "records": yes_no,
        "neighbours": yes_no,
        "other": frozenset(policy["repositories"]) | {"none"},
    }


# ---------------------------------------------------------------------------
# The checkout


@functools.lru_cache(maxsize=None)
def _load(root: Path, path: str) -> Any:
    """Return a program or a table of the checkout as a module, by its path."""
    spec = importlib.util.spec_from_file_location("_pr_prompt_" + Path(path).stem, root / path)
    if spec is None or spec.loader is None or not (root / path).is_file():
        raise ValueError(f"{path} is missing: this is not a whole checkout of scikit-plots")
    module = importlib.util.module_from_spec(spec)
    # ``dataclasses`` looks a class up in ``sys.modules`` while it is made.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _bytes(command: Sequence[str], given: bytes = b"", timeout: int = 120) -> Optional[bytes]:
    """Return what *command* prints when it reads *given*, or ``None`` when it is missing or fails."""
    try:
        done = subprocess.run(  # noqa: S603 - fixed arguments, no shell
            list(command), input=given, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _run(command: Sequence[str]) -> Optional[str]:
    """Return what *command* prints as text, or ``None`` when it is missing or fails."""
    said = _bytes(command)
    return None if said is None else said.decode("utf-8", "replace")


class Module(NamedTuple):
    """What the syntax tree of one Python file says."""

    doc: str
    #: Name of each function and class (also of a method): its first line.
    symbols: Dict[str, int]
    #: Name of each value at the top of the file: its first line.
    values: Dict[str, int]
    #: ``__all__``; ``None`` when there is none or only running it can tell.
    public: Optional[Tuple[str, ...]]
    has_public: bool
    #: Dotted names of everything imported from ``scikitplot``.
    imports: FrozenSet[str]
    #: ``(kind, name, line)``, see :data:`FIND`.
    events: Tuple[Tuple[str, str, int], ...]
    #: Why the file could not be read; empty when it could.
    error: str


_NO_MODULE = Module("", {}, {}, None, False, frozenset(), (), "")
#: A name that sounds like a key, and beside it a value that nobody writes by hand. A file
#: with one goes to nobody: this is stricter than ``security_review.py``, which stops a change.
#: Every repeat has an end, so the time grows with the length of a text and not with its square.
_KEY = re.compile(
    r"(?i)(?:password|passwd|secret|token|api_?key|access_?key|credential)[\w-]{0,80}['\"]?[ \t]{0,20}[:=][ \t]{0,20}['\"]?"
    r"(?=[a-z_+/=-]{0,99}[0-9])(?:[a-z0-9_+/=-]{400}|[a-z0-9_+/=-]{16,399}(?![\w.(\[-]))"
)
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{2,40}")
_MODES = frozenset("rwaxbtU+")


def _dotted(node: ast.AST, aliases: Dict[str, str]) -> str:
    """Return a name as it is imported: ``np.load`` is ``numpy.load``, a method of a value is ``?.load``."""
    parts: List[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    parts.append(aliases.get(node.id, node.id) if isinstance(node, ast.Name) else "?")
    return ".".join(reversed(parts))


def _modes(call: ast.Call, name: str) -> Tuple[str, ...]:
    """Return ``r``, ``w`` or both for a call of ``open``; nothing for any other."""
    if name.rpartition(".")[2] != "open":
        return ()
    position = 1 if name in ("open", "io.open", "codecs.open") else 0
    given = [word.value for word in call.keywords if word.arg == "mode"] or call.args[position: position + 1]
    if not given:
        return ("r",)
    if not isinstance(given[0], ast.Constant):
        return ("r", "w") if position else ("r",)
    mode = given[0].value
    if isinstance(mode, str) and mode and set(mode) <= _MODES:
        return ("w",) if set(mode) & set("wax+") else ("r",)
    return ("r",)


def _constant_names(node: Optional[ast.AST]) -> Optional[Tuple[str, ...]]:
    """Return the names of a list written out in the code, else ``None``."""
    if isinstance(node, (ast.List, ast.Tuple)):
        names = []
        for item in node.elts:
            if not (isinstance(item, ast.Constant) and isinstance(item.value, str)):
                return None
            names.append(item.value)
        return tuple(names)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _constant_names(node.left), _constant_names(node.right)
        return None if left is None or right is None else left + right
    return None


def read_module(text: str, path: str, extras: FrozenSet[str] = frozenset()) -> Module:
    """
    Return what the code of one file says, without running it.

    Parameters
    ----------
    text : str
        The code.
    path : str
        Its path in the checkout; relative imports are followed from there.
    extras : frozenset of str
        Import names of optional packages. An import of one, or an import in
        a ``try`` that catches ``ImportError``, is an ``optional`` event.
    """
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError) as exc:
        line = getattr(exc, "lineno", None)
        said = f"line {line}: {exc.msg}" if isinstance(exc, SyntaxError) and line else type(exc).__name__
        return _NO_MODULE._replace(error=f"{path}: Python {sys.version_info[0]}.{sys.version_info[1]} cannot read it ({said})")
    package = path.split("/")[:-1]
    aliases: Dict[str, str] = {}
    events: Set[Tuple[str, str, int]] = set()
    ours: Set[str] = set()
    guarded: Set[int] = set()
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Try) and any(
            handler.type is None or re.search(r"'(?:ImportError|ModuleNotFoundError)'", ast.dump(handler.type))
            for handler in node.handlers
        ):
            guarded.update(id(one) for child in node.body for one in ast.walk(child))
    for node in nodes:
        found: List[str] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
                found.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = package[: len(package) - node.level + 1]
                base = ".".join(up + ([base] if base else []))
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{base}.{alias.name}"
                found.append(f"{base}.{alias.name}")
        for name in found:
            top = name.split(".")[0]
            if top == "scikitplot":
                ours.add(name)
                continue
            events.add(("imports", name, node.lineno))
            if top in extras or id(node) in guarded:
                events.add(("optional", top, node.lineno))
    symbols: Dict[str, int] = {}
    values: Dict[str, int] = {}
    public: Optional[Tuple[str, ...]] = None
    has_public = False
    for owner in [tree, *(node for node in tree.body if isinstance(node, ast.ClassDef))]:
        for node in owner.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbols.setdefault(node.name, node.lineno)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if not isinstance(target, ast.Name):
                        continue
                    values.setdefault(target.id, node.lineno)
                    if target.id == "__all__" and owner is tree:
                        listed = _constant_names(node.value)
                        # A second statement that changes the list: only a run can tell.
                        public = listed if not has_public else None
                        has_public = True
    for node in nodes:
        if isinstance(node, ast.Call):
            name = _dotted(node.func, aliases)
            modes = _modes(node, name)
            events.update(("calls", f"{name}:{mode}", node.lineno) for mode in modes)
            events.add(("calls", name, node.lineno))
            if name.rpartition(".")[2] in ("import_module", "find_spec", "import_optional_dependency"):
                events.add(("optional", name, node.lineno))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            events.add(("defines", node.name, node.lineno))
        elif isinstance(node, ast.ClassDef):
            events.update(("bases", _dotted(base, aliases), node.lineno) for base in node.bases)
        elif isinstance(node, ast.arg):
            events.add(("params", node.arg.lower(), node.lineno))
            events.add(("names", node.arg.lower(), node.lineno))
        elif isinstance(node, ast.Attribute):
            events.add(("names", node.attr.lower(), node.lineno))
        elif isinstance(node, ast.Name):
            events.add(("names", node.id.lower(), node.lineno))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _WORD.fullmatch(node.value):
            events.add(("names", node.value.lower(), node.lineno))
    ordered = tuple(sorted(events, key=lambda event: (event[2], event[0], event[1])))
    return Module(ast.get_docstring(tree) or "", symbols, values, public, has_public, frozenset(ours), ordered, "")


def _mentioned(text: str) -> Set[str]:
    """
    Return the names below ``scikitplot`` that a page writes, each as ``scikitplot.x.y``.

    Also ``sp.x`` where the page has ``import scikitplot as sp``, and each
    name of ``from scikitplot import x, y``.
    """
    names = set(re.findall(r"\bscikitplot(?:\.[A-Za-z_]\w*)+", text))
    for short in set(re.findall(r"\bimport scikitplot as (\w+)", text)):
        names.update(f"scikitplot{rest}" for rest in re.findall(rf"(?<![\w.]){short}((?:\.[A-Za-z_]\w*)+)", text))
    for listed in re.findall(r"\bfrom scikitplot import (\([^)]*\)|[^\n;#\"\\]*)", text):
        names.update(f"scikitplot.{one.split()[0]}" for one in listed.strip("()").split(",") if re.match(r"\s*[A-Za-z_]\w*", one))
    return names


class Checkout:
    """The files of a checkout: what is there, how long, and what the code says."""

    def __init__(self, root: Path, policy: Dict[str, Any]) -> None:
        self.root = root
        top = _run(["git", "-C", str(root), "rev-parse", "--show-toplevel"])
        # A copy without ``.git`` can lie inside another repository, which knows nothing of these files.
        ours = top is not None and Path(top.rstrip("\n")).resolve() == root.resolve()
        listed = _run(["git", "-C", str(root), "ls-files", "-z"]) if ours else None
        #: Whether ``git`` could say which files belong to the repository.
        self.has_git = listed is not None
        if listed is not None:
            names = [name for name in listed.split("\0") if name]
        else:
            names = []
            for folder, folders, files in os.walk(root):
                folders[:] = [name for name in folders if not name.startswith((".git", "__pycache__"))]
                here = Path(folder).relative_to(root).as_posix()
                names += [name if here == "." else f"{here}/{name}" for name in files]
        self.files: List[str] = sorted(name for name in set(names) if (root / name).is_file())
        self.packages = Packages(self.text("pyproject.toml") if (root / "pyproject.toml").is_file() else "", policy)
        self._modules: Dict[str, Module] = {}
        self._lines: Dict[str, int] = {}

    def exists(self, path: str) -> bool:
        """Return whether *path* is a file or folder here."""
        return bool(path) and (self.root / path).exists()

    def below(self, path: str) -> List[str]:
        """Return *path* itself when it is a file, else every file in that folder."""
        path = path.rstrip("/")
        start = bisect.bisect_left(self.files, path)
        if start < len(self.files) and self.files[start] == path:
            return [path]
        start = bisect.bisect_left(self.files, path + "/")
        end = bisect.bisect_left(self.files, path + "0", start)  # "0" is the character after "/"
        return self.files[start:end]

    def add(self, paths: Iterable[str]) -> None:
        """Take in files and folders that are new: ``git ls-files`` does not have them, unless it ignores them."""
        if self.has_git:
            said = _run(["git", "-C", str(self.root), "ls-files", "-z", "--others", "--exclude-standard", "--", *paths])
            for name in (said or "").split("\0"):
                if name and name not in self.files:
                    bisect.insort(self.files, name)

    def text(self, path: str) -> str:
        """Return a file as text; a byte that is no text becomes a mark."""
        return (self.root / path).read_bytes().decode("utf-8", "replace").replace("\r\n", "\n")

    def lines(self, path: str) -> int:
        """Return how many lines a file has."""
        if path not in self._lines:
            data = (self.root / path).read_bytes()
            self._lines[path] = data.count(b"\n") + (bool(data) and not data.endswith(b"\n"))
        return self._lines[path]

    def module(self, path: str) -> Module:
        """Return what the code of *path* says (empty for a file that is no Python)."""
        if path not in self._modules:
            is_python = path.endswith((".py", ".pyi"))
            self._modules[path] = read_module(self.text(path), path, self.packages.optional) if is_python else _NO_MODULE
        return self._modules[path]

    @functools.cached_property
    def mentions(self) -> Dict[str, List[str]]:
        """Every dotted name ``scikitplot.x.y`` with the pages and examples that write it, in one pass."""
        found: Dict[str, List[str]] = collections.defaultdict(list)
        for path in [*self.below("docs/source"), *self.below("galleries")]:
            code = path.startswith("docs/") and path.endswith(".py") and path != "docs/source/conf.py"
            if path.endswith((".py", ".rst", ".md", ".ipynb")) and not code and not path.startswith("docs/source/whats_new/"):
                for name in _mentioned(self.text(path)):
                    found[name].append(path)
        return dict(found)

    @functools.cached_property
    def _import_words(self) -> Dict[str, List[str]]:
        """Every word of an import statement in ``scikitplot/`` with the files that have it, in one pass."""
        found: Dict[str, List[str]] = collections.defaultdict(list)
        statement = re.compile(r"^[ \t]*(?:from|import)\b(?:[^\n(]*\([^)]*\)|[^\n]*)", re.MULTILINE)
        for path in self.below("scikitplot"):
            if path.endswith(".py"):
                for word in set(re.findall(r"\w+", " ".join(statement.findall(self.text(path))))):
                    found[word].append(path)
        return dict(found)

    def importing(self, word: str) -> List[str]:
        """Return the files with *word* in an import statement; :meth:`module` says if it is the one meant."""
        return self._import_words.get(word, [])


class Packages:
    """The packages that ``pyproject.toml`` names, read line by line (``tomllib`` needs Python 3.11)."""

    _TABLE = re.compile(r"^\[([^\[\]]+)\]\s*$")
    _LIST = re.compile(r"^([A-Za-z0-9_-]+)\s*=\s*\[")
    _ITEM = re.compile(r"""^\s*(?:"([^"]*)"|'([^']*)')""")
    _NAME = re.compile(r"^[A-Za-z0-9._-]+")

    def __init__(self, text: str, policy: Dict[str, Any]) -> None:
        self.python = ""
        self.groups: Dict[str, List[str]] = {}
        table = group = ""
        for line in text.split("\n"):
            head = self._TABLE.match(line)
            if head is not None:
                table, group = head.group(1), ""
                continue
            opened = self._LIST.match(line)
            if opened is not None:
                name = opened.group(1)
                group = ""
                if table == "project.optional-dependencies" or (table == "project" and name == "dependencies"):
                    group = name if table != "project" else "(required)"
                    self.groups[group] = []
                    line = line[opened.end():]
            if group:
                item = self._ITEM.match(line)
                if item is not None:
                    self.groups[group].append(item.group(1) or item.group(2) or "")
                if line.strip().startswith("]"):
                    group = ""
            elif table == "project" and line.startswith("requires-python"):
                self.python = line.partition("=")[2].strip().strip("\"'")
        named = policy["import_names"]
        required = {self._import(one, named) for one in self.groups.get("(required)", ())}
        #: Import names of packages that only an extra brings.
        self.optional: FrozenSet[str] = frozenset(
            self._import(one, named) for name, items in self.groups.items() if name != "(required)" for one in items
        ) - required - {"scikit_plots", "scikitplot"}

    def _import(self, requirement: str, named: Dict[str, str]) -> str:
        found = self._NAME.match(requirement)
        name = found.group(0).lower() if found is not None else ""
        return named.get(name, name.replace("-", "_").replace(".", "_"))


# ---------------------------------------------------------------------------
# Words


def _count(number: int, one: str, many: str = "") -> str:
    return f"{number} {one if number == 1 else many or one + 's'}"


def _listed(items: Sequence[str], most: int, *, ticks: bool = True) -> str:
    """Return the first *most* of *items* in one line, and how many more there are."""
    shown = [f"`{item}`" if ticks else item for item in items[:most]]
    more = len(items) - len(shown)
    return ", ".join(shown) + (f", and {more} more" if more else "")


def _fence(text: str, kind: str = "text") -> str:
    """Return *text* between two fences longer than any inside, so nothing in it can end the block."""
    longest = max((len(run) for run in re.findall(r"^\s*([`~]+)", text, re.MULTILINE)), default=0)
    fence = "~" * max(4, longest + 1)
    return f"{fence}{kind}\n{text.rstrip()}\n{fence}"


def _sentence(text: str) -> str:
    """Return the first sentence of a docstring in one line; a title with a line under it is no sentence."""
    text = re.sub(r"^.*\n[=\-~#*]{4,}[ \t]*\n", "", text.strip() + "\n", count=1).strip()
    first = " ".join(text.split("\n\n")[0].split())
    match = re.match(r"(.+?[.!?])(?:\s|$)", first)
    return (match.group(1) if match else first).rstrip(".")


def _numbers(numbers: Iterable[int]) -> str:
    return ", ".join(f"#{number}" for number in numbers)


# ---------------------------------------------------------------------------
# What a prompt is about


class Subject(NamedTuple):
    """A note, or with ``--review`` a part of the package without a note."""

    note: Optional[Dict[str, Any]]
    area: str
    paths: Tuple[str, ...]
    #: The folder (or the file) that the facts are about.
    home: str
    state: str
    #: The pull requests behind *state*.
    numbers: Tuple[int, ...]


#: Every field of the template, and what it holds. ``*``: only for a note.
FIELDS = {
    "area": "the area of the note, such as scikitplot/corpus",
    "area_name": "its short name, such as corpus",
    "attribution": "what a commit says about its writer (policy.json)",
    "branch": "* the branch name that everybody would choose",
    "changes": "the last merged pull requests of these files",
    "checks": "the commands of gates-by-path.md for these paths",
    "code": "the files themselves (--with-code)",
    "commit": "the commit that this prompt was made from",
    "decision": "* what the maintainer has to decide first",
    "deselected": "its tests that fail without a build also when nothing is changed, and why",
    "files": "the files or folders that the note names",
    "fragment": "* the path of the release note",
    "heart": "* the heart of this way of working, one sentence",
    "kind": "* bug, api, ...",
    "largest": "the largest files of the submodule",
    "made_by": "the line of a pull request that says who made it (policy.json)",
    "names": "* names of the note that stand in the code, with file and line",
    "needs": "the packages that the tests need",
    "note": "* the path of the note",
    "note_text": "* its full text, in a block",
    "notes": "other open notes with the same files, or filed in the same folder; with --review a list of all of the part",
    "numbers": "* the pull requests that hold the note",
    "optional": "the packages of the extra of this submodule",
    "pages": "pages, examples and usage skill that name the submodule",
    "partial": "the partial package that ships it",
    "public": "its public names",
    "python": "the Python versions that we promise",
    "questions": "the questions that fit the files that the note names or speaks of, with the places",
    "questions_all": "the same for the named folders too (long)",
    "questions_folders": "what the code of the named folders does, in one line",
    "records": "its maintenance records",
    "repaired_by": "what a chat does that repairs the work of another one (policy.json)",
    "repository": "the address of the repository",
    "repository_name": "its owner and name, as gh wants them",
    "rules": "the files of .claude/rules/ for these paths",
    "section": "* the section of the release note",
    "self": "the path of this program",
    "size": "its files and lines",
    "sizes": "the table of sizes",
    "skill": "its developer skill, with the headings",
    "slug": "* the name of the note without folder and ending",
    "spec": "a new file for deliberate mistakes",
    "spoken": "* files of these folders that the note only speaks of, such as `topic.js`",
    "standin": "the command that tests it without a build",
    "stated": "* open, planned, ...",
    "submodule": "what it says about itself",
    "tests": "where its tests are, and which name the names of the note",
    "title": "* the title of the note",
    "title_word": "* the first word of the pull request's title: fix, feat, ...",
    "type": "* the type of the release note",
    "users": "who imports it",
    "way": "* the way of working",
    "why_not": "why it cannot be tested without a build, or on an old Python",
    "with_names": "the packages a mutation spec has to list",
}


class Desk:
    """Everything that the prompts of one run share: the checkout, the texts, the open pull requests."""

    def __init__(self, root: Path, *, folder: Path, github: bool = False, open_prs: Optional[Path] = None) -> None:
        self.root = root
        self.challenges = _load(root, CHALLENGES)
        #: Notes whose first lines cannot be trusted, each with its mistakes (``path:line: what``).
        self.broken: Dict[str, List[str]] = {}
        for problem in self.challenges.note_problems(root):
            self.broken.setdefault(problem.partition(":")[0], []).append(problem)
        every = self.challenges.read_notes(root)
        self.texts = load_texts(root, folder, areas=[note["area"] for note in every])
        self.policy = self.texts.policy
        self.limits = self.policy["limits"]
        self.checkout = Checkout(root, self.policy)
        self.deferred = self.challenges.deferred_notes(root)
        #: What could not be found out; printed beside the prompt.
        self.warnings: List[str] = []
        self.prs: Optional[List[Dict[str, Any]]] = None
        self.github = github
        #: The newest commit of ``main``, when GitHub has said it.
        self.main_said = ""
        if open_prs is not None:
            self.prs = json.loads(open_prs.read_text(encoding="utf-8"))
        elif github:
            try:
                self.prs = self.challenges.fetch_open_prs(self.policy["repository"])
            except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
                self.github = False
                self.warnings.append(f"GitHub did not answer, so it is not known who works on what: {exc}")
        self.sha, self.main = self._commit()
        self.commit = self.sha if self.sha == NOT_KNOWN else self.sha[:12]
        #: The notes that ``main`` does not have, see :meth:`_beside_main`.
        self.beside_main = self._beside_main([note["path"] for note in every])
        self.gone = sorted(path for path, state in self.beside_main.items() if state == "gone")
        if self.gone:
            self.warnings.append(f"{_count(len(self.gone), 'note')} left out, `main` has them no more: {_listed(self.gone, self.limits['notes'])}")
        #: The notes that can be offered. The way of working of a broken one would be a guess.
        self.notes: List[Dict[str, Any]] = [note for note in every if not {note["path"]} & {*self.broken, *self.gone}]
        self.by_path = {note["path"]: note for note in self.notes}
        self._homes: Dict[str, "Home"] = {}
        self._plans: Dict[Tuple[int, Optional[str]], Dict[str, Any]] = {}
        self._changes: Dict[str, Optional[Tuple[int, ...]]] = {}
        self._uses: Dict[str, Dict[str, List[int]]] = {}
        self._fits: Dict[Tuple[str, str], Tuple[int, ...]] = {}
        self._sizes: Dict[str, Optional[int]] = {}
        self._committed: Dict[str, Optional[str]] = {}
        self._keys: Dict[str, bool] = {}

    def home(self, path: str) -> "Home":
        """Return what is known about one part, the same object for every note of it."""
        if path not in self._homes:
            self._homes[path] = Home(self, path)
        return self._homes[path]

    @functools.cached_property
    def lanes(self) -> Dict[str, Any]:
        """The table of how each submodule is tested without a build."""
        path = self.root / LANES
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"packages": {}, "left_out": {}, "requires": []}

    def _git(self, *words: str) -> str:
        return (_run(["git", "-C", str(self.root), *words]) or "").strip()

    def _commit(self) -> Tuple[str, str]:
        """
        Return the commit, and what it is beside ``main``.

        ``newest``: it is that commit. ``ahead``: that commit and more, a
        branch or a change without a commit. ``other``: it does not have all
        of ``main``. ``unknown``: only GitHub knows the newest ``main``. What
        this clone fetched last can be old, so a commit that has more can be
        a branch, or a newer ``main``.
        """
        here = self._git("rev-parse", "HEAD") if self.checkout.has_git else ""
        if not here:
            return NOT_KNOWN, "unknown"
        said = ""
        if self.github:
            said = (_run(["gh", "api", f"repos/{self.policy['repository']}/commits/main", "--jq", ".sha"]) or "").strip()
        main = self.main_said = said
        main = main or self._git("rev-parse", "--verify", "--quiet", "origin/main")
        if self._git("status", "--porcelain", "--untracked-files=no"):
            self.warnings.append("this checkout has changes without a commit: the prompt is about them, not about main")
            changed = True
        else:
            changed = False
        if main == here:
            return here, "ahead" if changed else "newest" if said else "unknown"
        if main and _run(["git", "-C", str(self.root), "merge-base", "--is-ancestor", main, here]) is not None:
            if said:
                self.warnings.append("this checkout has commits that main does not have: the prompt is about them, not about main")
            else:
                self.warnings.append("this checkout has commits that the main of this clone does not have: it is a branch, or that main is old (git fetch origin main)")
            return here, "ahead" if said or changed else "unknown"
        if main:
            self.warnings.append(f"this checkout is at {here[:12]}, main is at {main[:12]}: get the newest main and run this again")
        return here, "other" if main else "unknown"

    def _ledger(self, commit: str) -> Optional[FrozenSet[str]]:
        """Return the files in the ledger of *commit*, or ``None`` when this clone does not have it."""
        said = _run(["git", "-C", str(self.root), "ls-tree", "-r", "-z", "--name-only", commit, "--", "upcoming_changes"]) if commit else None
        return None if said is None else frozenset(said.split("\0"))

    def _beside_main(self, paths: Sequence[str]) -> Dict[str, str]:
        """
        Return those of *paths* that ``main`` does not have, each with one word (the values of ``onmain``).

        ``gone``: ``main`` had it and has it no more, so it is solved or has
        another name. ``no``: ``main`` never had it, so it is new and only
        here. ``unknown``: the ``main`` of this clone does not have it, but it
        can be older than the note.

        Notes
        -----
        **Developer notes.** ``no`` lets a chat work without a claim, so it is
        said only when GitHub has named the newest ``main`` and this checkout
        has all of it. Everything else that is not sure is ``unknown``.
        """
        if not self.checkout.has_git:
            return {}
        main, there = self.main_said, self._ledger(self.main_said)
        sure = there is not None and self.main in ("newest", "ahead")
        if there is None:
            main, there = "origin/main", self._ledger("origin/main")
        missing = [] if there is None else [path for path in paths if path not in there]
        if not missing:
            return {}
        before = self._ledger(self._git("merge-base", main, self.sha)) or frozenset()
        return {path: "gone" if path in before else self._ever_on(main, path) if sure else "unknown" for path in missing}

    def _ever_on(self, main: str, path: str) -> str:
        """Return ``gone`` when *main* had a note some time, ``no`` when it never had it, ``unknown`` when nobody says."""
        if self._whole_history:
            said = _run(["git", "-C", str(self.root), "log", "--format=%H", "-n1", main, "--", path])
        else:
            address = f"repos/{self.policy['repository']}/commits?sha={main}&per_page=1&path={urllib.parse.quote(path)}"
            said = _run(["gh", "api", address, "--jq", ".[].sha"])
        return "unknown" if said is None else "gone" if said.strip() else "no"

    # -- which note -------------------------------------------------------

    def plan(self, count: int, area: Optional[str] = None) -> Dict[str, Any]:
        """Return the plan of ``next_challenges.py`` for the notes of this checkout."""
        if (count, area) not in self._plans:
            self._plans[count, area] = self.challenges.plan(self.notes, self.prs, count=count, area=area, deferred=self.deferred)
        return self._plans[count, area]

    @functools.cached_property
    def claims(self) -> Dict[str, List[int]]:
        """Every note that an open pull request claims, also one that is blocked or put off: ``plan`` leaves those out."""
        notes = [{**note, "status": self.challenges.STARTABLE[0]} for note in self.notes]
        return self.challenges.plan(notes, self.prs, count=1)["claimed"] if notes and self.prs else {}

    def state(self, note: Dict[str, Any]) -> Tuple[str, Tuple[int, ...]]:
        """Return the state of a note (:data:`STATES`) and the pull requests behind it. Who has begun comes first."""
        path = note["path"]
        if path in self.claims:
            return "claimed", tuple(self.claims[path])
        if path in self.deferred:
            return "deferred", ()
        if note["status"] not in self.challenges.STARTABLE:
            return note["status"], ()
        report = self.plan(max(1, len(self.notes)))
        if path in report["busy"]:
            return "busy", tuple(report["busy"][path])
        return ("decision", ()) if path in report["decisions"] else ("free", ())

    def why(self, note: Dict[str, Any]) -> str:
        """Return in words why *note* is not free (empty when it is)."""
        state, numbers = self.state(note)
        return {
            "free": "",
            "claimed": f"it is claimed by {_numbers(numbers)}",
            "busy": f"{_numbers(numbers)} changes the same files; wait until that is merged",
            "decision": f"it waits for a decision of the maintainer: {note['decision']}",
            "blocked": "it is blocked: the note says what it waits for",
            "in-progress": "somebody works on it (status in-progress)",
            "promoted": "it is done already (status promoted)",
            "deferred": "the maintainer has put it off (.claude/new-chat-template.md)",
        }[state]

    def find(self, name: str) -> Tuple[Optional[Dict[str, Any]], str]:
        """
        Return the note that *name* means, or ``None`` and the area it means.

        A note is named by its path or by the end of it (its file name, with a
        folder where several have the same) when only one note has that;
        an area by its path, its folder in the ledger, or its last word.

        Raises
        ------
        ValueError
            When nothing, or more than one thing, has that name.
        """
        name = name.strip().strip("`").replace("\\", "/").rstrip("/")
        if name.startswith("./"):
            name = name[2:]
        for path in (name, f"{name}.md", f"upcoming_changes/{name}", f"upcoming_changes/{name}.md"):
            if path in self.by_path:
                return self.by_path[path], ""
        end = "/" + (name if name.endswith(".md") else f"{name}.md")
        gone = [path for path in self.gone if f"/{path}".endswith(end)]
        if gone and not any(path.endswith(end) for path in self.by_path):
            raise ValueError(f"no open note is at {gone[0]}: main has it no more, so it is solved, or it has another name there. Is the fault back? Then give the note a new file name")
        if name.startswith("upcoming_changes/"):
            name = name[len("upcoming_changes/"):]
            if name.endswith(".md") and f"upcoming_changes/{name}" not in self.broken:
                raise ValueError(f"no open note is at upcoming_changes/{name}: it may be solved already")
        stem = name[:-3] if name.endswith(".md") else name
        for path, mistakes in self.broken.items():
            if path not in self.by_path and path.endswith(f"/{stem}.md"):
                raise ValueError("; ".join(mistakes))
        named = [note for note in self.notes if note["path"].endswith(f"/{stem}.md")]
        areas = self._areas()
        if name in areas:
            found = [name]
        else:
            found = [area for area in areas if area.split("/")[-1].lstrip("_") == name.split("/")[-1].lstrip("_")
                     and f"/{area}".replace("/_", "/").endswith("/" + name.replace("/_", "/").lstrip("_"))]
        # `corpus` is the submodule and `libs/corpus` its package: the submodule is meant.
        ours = [area for area in found if _inside(area, "scikitplot")]
        found = ours or found
        # `utils` is `scikitplot/utils`, not a folder of that name deep inside another part.
        found = [area for area in found if area.count("/") == min(one.count("/") for one in found)]
        # `api` is `scikitplot/api`, also when there is a `scikitplot/_api`.
        found = [area for area in found if f"/{area}".endswith(f"/{name}")] or found
        choices = [note["path"] for note in named] + found
        if len(choices) > 1:
            raise ValueError(f"{name!r} can mean: {', '.join(choices)}. Write one of these")
        if named:
            return named[0], ""
        if found:
            return None, found[0]
        every = sorted({Path(note["path"]).stem for note in self.notes} | {area.split("/")[-1] for area in areas})
        near = [one for one in every if len(stem) > 2 and stem in one][:3] or difflib.get_close_matches(stem, every, 3, 0.6)
        raise ValueError(f"no open note and no part has the name {name!r}" + (f". Do you mean {', '.join(near)}?" if near else ""))

    def _areas(self) -> List[str]:
        """Return every part that a person can name: areas of notes, folders of the ledger, submodules."""
        found = {"scikitplot"}
        for note in self.notes:
            found.add(note["area"])
            found.update(folder.as_posix() for folder in PurePosixPath(note["path"][len("upcoming_changes/"):]).parents)
        for path in self.checkout.files:
            parts = path.split("/")
            if parts[0] == "scikitplot" and len(parts) > 2 and parts[-1] == "__init__.py" and "tests" not in parts:
                found.add("/".join(parts[:-1]))
        return sorted(found - {"", "."})

    def choose(self, area: Optional[str], slot: int) -> Dict[str, Any]:
        """
        Return the free note of *slot*, the same for everybody who asks.

        Raises
        ------
        NotFree
            With what holds the others.
        """
        report = self.plan(slot, area)
        if len(report["slots"]) >= slot:
            return self.by_path[report["slots"][slot - 1]["path"]]
        where = f" of {area}" if area else ""
        mine = [note for note in self.notes if area is None or self.challenges.belongs(note, area)]
        if not mine:
            raise NotFree(f"there is no open note{where}. To look for new faults: --review {area or 'AREA'}")
        lines = [f"no free note{where} for number {slot}: {_count(len(report['slots']), 'note')} can be started at the same time."]
        if slot > 1 and report["slots"]:
            lines.append(f"  Free with a smaller number: 1 to {len(report['slots'])}")
        for note in mine:
            clash = report["waiting"].get(note["path"])
            free = note["path"] in {one["path"] for one in report["slots"]}
            why = "" if free else self.why(note) or f"it changes the same files as {clash}"
            if why:
                lines.append(f"  {note['path']}: {why}")
        raise NotFree("\n".join(lines))

    # -- the subject ------------------------------------------------------

    def subject(self, note: Optional[Dict[str, Any]], area: str = "") -> Subject:
        """Return what the prompt is about."""
        if note is None:
            return Subject(None, area, (area,), self._home(area, (area,)), "free", ())
        state, numbers = self.state(note)
        return Subject(note, note["area"], tuple(note["footprint"]), self._home(note["area"], note["footprint"]), state, numbers)

    def _home(self, area: str, paths: Sequence[str]) -> str:
        """
        Return the folder that the facts are about.

        The area when it exists. A note about the whole package, or with an
        area that is no path, can still name files of one submodule only: then
        that submodule.
        """
        if self.checkout.exists(area) and area != "scikitplot":
            return area
        if self.checkout.exists(area + ".py"):
            return area + ".py"
        tops = {"/".join(path.split("/")[:2]) for path in paths if path.startswith("scikitplot/")}
        if len(tops) == 1 and all(path.startswith("scikitplot/") for path in paths):
            top = tops.pop()
            if (self.root / top).is_dir():
                return top
        return area

    # -- what the code does -----------------------------------------------

    def uses(self, path: str) -> Dict[str, List[int]]:
        """Return the groups of questions that one file calls for, each with its lines (0: the whole file)."""
        if path not in self._uses:
            found: Dict[str, List[int]] = {}
            module = self.checkout.module(path)
            for kind, name, line in (*module.events, ("files", path, 0)):
                key = (kind, name)
                if key not in self._fits:
                    self._fits[key] = tuple(
                        number for number, group in enumerate(self.texts.groups)
                        if any(_fits(kind, name, pattern) for pattern in group.find.get(kind, ()))
                    )
                for number in self._fits[key]:
                    lines = found.setdefault(self.texts.groups[number].name, [])
                    if line not in lines:
                        lines.append(line)
            self._uses[path] = {name: sorted(lines) for name, lines in found.items()}
        return self._uses[path]

    def code_of(self, paths: Iterable[str]) -> List[str]:
        """Return the files behind *paths*. Tests in a folder are left out; a test that is named counts."""
        found: List[str] = []
        for path in paths:
            for one in self.checkout.below(path):
                if one not in found and (one == path or not _is_test(one)):
                    found.append(one)
        return found

    def questions(self, paths: Iterable[str]) -> str:
        """Return the questions that fit the code behind *paths*, each group with its places."""
        by_group: Dict[str, List[Tuple[int, str, int]]] = collections.defaultdict(list)
        for path in self.code_of(paths):
            for name, lines in self.uses(path).items():
                by_group[name] += [(number, path, line) for number, line in enumerate(lines)]
        blocks = []
        for group in self.texts.groups:
            if group.name in by_group:
                # The first place of every file, then the second ones: a look into each file is worth more.
                places = [f"{path}:{line}" if line else path for _, path, line in sorted(by_group[group.name])]
                blocks.append(f"**{group.title}** ({_listed(places, self.limits['places'])})\n\n{group.questions}")
        return "\n\n".join(blocks)

    def groups_of(self, paths: Iterable[str]) -> str:
        """Return the groups that fit the code behind *paths* in one line, each with its number of places."""
        places: Dict[str, int] = collections.Counter()
        for path in self.code_of(paths):
            for name, lines in self.uses(path).items():
                places[name] += len(lines)
        return "; ".join(f"{group.title.lower()} ({_count(places[group.name], 'place')})" for group in self.texts.groups if group.name in places)

    def sizes(self, paths: Iterable[str]) -> Dict[str, Optional[int]]:
        """Return how many bytes each file has in the commit; ``None``: somebody has it only on the disk."""
        return self._ask_commit(self._sizes, paths, "--batch-check=%(objectsize)", lambda head, _: int(head[-1]))

    def committed(self, paths: Iterable[str]) -> Dict[str, Optional[str]]:
        """Return files as the commit has them, not as the disk does."""
        return self._ask_commit(self._committed, paths, "--batch=%(objectsize)", lambda _, data: data.decode("utf-8", "replace").replace("\r\n", "\n"))

    def _ask_commit(self, known: Dict[str, Any], paths: Iterable[str], how: str, read: Any) -> Dict[str, Any]:
        """Ask one ``git`` for all files that are not *known* yet: to start it for each one took half a minute."""
        paths = list(paths)
        new = [path for path in dict.fromkeys(paths) if path not in known]
        asked = [path for path in new if "\n" not in path]
        known.update(dict.fromkeys(new))
        command = ["git", "-C", str(self.root), "cat-file", how]
        said = _bytes(command, "".join(f"{self.sha}:{path}\n" for path in asked).encode("utf-8", "surrogateescape")) if asked else None
        start = 0
        for path in asked if said else ():
            end = said.index(b"\n", start)
            head, start = said[start:end].split(b" "), end + 1
            if head[-1].isdigit():  # else it ends with "missing"
                data = b""
                if "--batch=" in how:
                    data = said[start : start + int(head[-1])]
                    start += len(data) + 1
                known[path] = read(head, data)
        return {path: known[path] for path in paths}

    def has_key(self, path: str) -> bool:
        """Return whether a line of a file in the commit looks like a key or a password."""
        if path not in self._keys:
            text = self.committed([path])[path] or ""
            secrets = [*(pattern for _, pattern in _load(self.root, SECURITY)._SECRETS), _KEY]
            self._keys[path] = any(pattern.search(text) for pattern in secrets)
        return self._keys[path]

    # -- what happened to a file ------------------------------------------

    def changes(self, path: str) -> Optional[Tuple[int, ...]]:
        """
        Return the pull requests that changed *path* last, or ``None`` when nobody can tell.

        A clone without its whole history names a wrong one without an error,
        so it is not asked. GitHub is asked for this very commit, so the
        answer does not change while ``main`` moves on.
        """
        if path not in self._changes:
            most = self.limits["changes"]
            said = None
            if self.github and self.commit != NOT_KNOWN:
                address = f"repos/{self.policy['repository']}/commits?sha={self.sha}&per_page={most}&path={urllib.parse.quote(path)}"
                said = _run(["gh", "api", address, "--jq", '.[].commit.message | split("\\n")[0]'])
            if said is None and self._whole_history:
                said = _run(["git", "-C", str(self.root), "log", "--format=%s", f"-n{most}", self.sha, "--", path])
            if said is None:
                self._changes[path] = None
            else:
                found = [_NUMBER.search(line) for line in said.split("\n")]
                self._changes[path] = tuple(int(one.group(1) or one.group(2)) for one in found if one is not None)
        return self._changes[path]

    @functools.cached_property
    def _whole_history(self) -> bool:
        return self.checkout.has_git and self._git("rev-parse", "--is-shallow-repository") == "false"

    def ask_ahead(self, subjects: Iterable[Subject]) -> None:
        """Ask GitHub for the changes of many files at the same time."""
        if self.github:
            paths = {path for one in subjects for path in one.paths[: self.limits["files"]] if self.checkout.exists(path)}
            with concurrent.futures.ThreadPoolExecutor(8) as pool:
                list(pool.map(self.changes, sorted(paths)))

    @functools.cached_property
    def everything(self) -> List["Facts"]:
        """The facts of every note, and of every part that has one (as ``--review`` sees it)."""
        subjects = [self.subject(note) for note in self.notes]
        subjects += [self.subject(None, area) for area in sorted({note["area"] for note in self.notes}) if self.checkout.exists(area)]
        return [Facts(self, subject) for subject in subjects]

    # -- one prompt -------------------------------------------------------

    def prompt(
        self, subject: Subject, *, code: bool = False, copy: bool = False, anyway: bool = False, facts: Optional["Facts"] = None
    ) -> str:
        """Return the finished prompt."""
        facts = facts or Facts(self, subject)
        return render(self.texts.parts, facts.conditions(code=code, copy=copy, anyway=anyway), facts.field, self.texts.place)


def _is_plain(word: str) -> bool:
    """Return whether a name is an ordinary word such as ``create``, which stands everywhere."""
    return word.isalpha() and word.islower()


def _is_test(path: str) -> bool:
    return "tests" in path.split("/")[:-1]


def _fits(kind: str, name: str, pattern: str) -> bool:
    """Return whether a pattern of ``questions.md`` fits; for an import also the package around a name."""
    if fnmatch.fnmatchcase(name, pattern):
        return True
    return kind in ("imports", "calls") and name.startswith(pattern + ".")


def render(parts: Sequence[Part], state: Dict[str, FrozenSet[str]], field: Any, place: str) -> str:
    """
    Return the parts whose conditions are true, with their fields filled in.

    Parameters
    ----------
    parts : sequence of Part
        From :func:`parse_template`.
    state : dict
        The values of each condition key.
    field : callable
        Returns the text of a field by its name.
    place : str
        The file to name in an error.

    Raises
    ------
    TextError
        For a field that is unknown, or empty: a prompt never has a hole.

    Notes
    -----
    **Developer notes.** A line is filled once. What comes in for a field is
    not read again, so ``{title}`` in the text of a note stays as it is. A
    field with several lines keeps the indent of the line it stands on.
    """
    blocks = []
    for part in parts:
        if not holds(part.when, state):
            continue
        lines: List[str] = []
        for number, text, when in part.lines:
            if not holds(when, state) or (not text and lines[-1:] in ([], [""])):
                continue  # a line that is left out leaves no second blank line
            indent = text[: len(text) - len(text.lstrip())]

            def fill(match: "re.Match[str]", number: int = number, indent: str = indent) -> str:
                name = match.group(1)
                try:
                    value = field(name)
                except KeyError:
                    raise TextError(place, number, f"unknown field {{{name}}}") from None
                if not value.strip():
                    raise TextError(place, number, f"the field {{{name}}} is empty here; give the line a condition")
                return re.sub(r"\n(?=[^\n])", "\n" + indent, value) if indent else value

            lines.append(_FIELD.sub(fill, text))
        if any(lines):
            blocks.append("\n".join(lines).rstrip("\n"))
    return "\n\n".join(blocks) + "\n"


class Home:
    """What is known about one part of the package. Shared by every note of that part, looked up once."""

    def __init__(self, desk: Desk, home: str) -> None:
        self.desk = desk
        self.checkout = desk.checkout
        self.home = home
        relative = home[len("scikitplot/"):] if home.startswith("scikitplot/") else ""
        #: The submodule directly under ``scikitplot/``, or empty.
        self.top = relative.split("/")[0]
        self.dotted = home[:-3].replace("/", ".") if home.endswith(".py") else home.replace("/", ".")
        self.name = Path(home).stem.lstrip("_") if self.top else ""

    @functools.cached_property
    def lane(self) -> str:
        """How it is tested: ``standin``, ``build``, ``new`` or ``none``."""
        if not self.top:
            return "none"
        if not self.checkout.exists(self.home):
            return "new"
        lanes = self.desk.lanes
        return "standin" if self.top in lanes["packages"] else "build" if self.top in lanes["left_out"] else "none"

    @functools.cached_property
    def files(self) -> List[str]:
        """Its files, without its tests."""
        return [path for path in self.checkout.below(self.home) if not _is_test(path)]

    @functools.cached_property
    def tests(self) -> Dict[str, FrozenSet[str]]:
        """Its test files, each with the words in it."""
        if self.home.endswith(".py"):
            folder, _, name = self.home.rpartition("/")
            found = [path for path in self.checkout.below(folder + "/tests") if Path(path).stem == f"test_{name[:-3]}"]
        else:
            found = [path for path in self.checkout.below(self.home) if _is_test(path) and Path(path).name.startswith("test_")]
        return {path: frozenset(re.findall(r"\w+", self.checkout.text(path))) for path in found}

    @functools.cached_property
    def users(self) -> Dict[str, List[str]]:
        """The submodules that import it, each with its files; tests are left out."""
        found: Dict[str, List[str]] = collections.defaultdict(list)
        if not self.top or self.lane == "new":
            return {}
        for path in self.checkout.importing(self.dotted.rpartition(".")[2]):
            if _inside(path, self.home) or _is_test(path) or path == "scikitplot/__init__.py":
                continue
            if any(one == self.dotted or one.startswith(self.dotted + ".") for one in self.checkout.module(path).imports):
                found["/".join(path.split("/")[:2])].append(path)
        return dict(sorted(found.items()))

    @functools.cached_property
    def pages(self) -> Dict[str, FrozenSet[str]]:
        """The pages and examples that write its dotted name, each with the words of the names they write."""
        found: Dict[str, Set[str]] = collections.defaultdict(set)
        if self.top and self.lane != "new":
            for name, paths in self.checkout.mentions.items():
                if name == self.dotted or name.startswith(self.dotted + "."):
                    for path in paths:
                        if path.startswith(("docs/", "galleries/")) and "apis_reference" not in path:
                            found[path].update(name.split("."))
        return {path: frozenset(words) for path, words in sorted(found.items())}

    @functools.cached_property
    def usage_skill(self) -> str:
        """The published skill that explains it, or empty."""
        for path in self.checkout.below("plugins/scikitplot/skills"):
            if path.endswith("/SKILL.md") and f'scikitplot-module: "{self.dotted}"\n' in self.checkout.text(path):
                return path
        return ""

    @functools.cached_property
    def owner(self) -> str:
        """Its folder in ``maintenances/``, as ``pr_paths.py`` names it."""
        return _load(self.desk.root, AREA_OF).area(self.home if self.home.endswith(".py") else self.home + "/x", self.desk.root)

    @functools.cached_property
    def records(self) -> List[str]:
        """Its records that exist, from the list in ``policy.json``."""
        if self.lane == "new":
            return []  # ``owner`` would be the repository itself
        folder = f"maintenances/{self.owner}"
        return [f"{folder}/{name}" for name in self.desk.policy["records"] if self.checkout.exists(f"{folder}/{name}")]

    @functools.cached_property
    def skill(self) -> str:
        """The developer skill that says it looks after this path, or the nearest folder around it."""
        home = self.home[len("scikitplot/"):] if self.top else self.owner
        best = ("", "")
        for path in self.checkout.below("plugins/scikitplot-dev/skills"):
            if path.endswith("/SKILL.md"):
                mirror = re.search(r'^\s+scikitplot-mirror: "([^"]+)"$', self.checkout.text(path).split("\n---\n")[0], re.MULTILINE)
                if mirror is not None and _inside(home, mirror.group(1)) and len(mirror.group(1)) > len(best[0]):
                    best = (mirror.group(1), path)
        return best[1]

    @functools.cached_property
    def partial(self) -> str:
        """The partial package that ships it, or empty."""
        if not self.top or self.lane == "new":
            return ""
        return _load(self.desk.root, "scikitplot/_distributions.py").provider_of(self.dotted) or ""

    @functools.cached_property
    def extra(self) -> List[str]:
        """The packages of the extra with its name in ``pyproject.toml``."""
        groups = self.checkout.packages.groups
        found = groups.get(self.name) or groups.get(self.name.replace("_", "-")) or []
        return [one for one in found if not one.startswith("scikit-plots")]

    @functools.cached_property
    def deselected(self) -> str:
        """The tests that cannot pass beside a stand-in, with the reason, or empty."""
        entry = self.desk.lanes["packages"].get(self.top, {}) if self.lane == "standin" else {}
        tests = entry.get("deselect") or {}
        by_python = tests if isinstance(tests, dict) else {"": tests}
        where: Dict[str, List[str]] = {}
        for python, names in by_python.items():
            for name in names:
                where.setdefault(name, []).extend([python] if python else [])
        found = [f"`{name}`" + (f" on Python {' and '.join(on)}" if on else "") for name, on in where.items()]
        return f"{', '.join(found)} ({entry['why'].split('; upcoming_changes/')[0]})" if found else ""

    @functools.cached_property
    def beside(self) -> Tuple[List[str], str]:
        """
        Every part of the package that has to stand beside it when it is tested without a build.

        The second value says why the list can be too short: a file that this
        Python cannot read, such as one with newer syntax.
        """
        extra = list(self.desk.lanes["packages"].get(self.top, {}).get("with", ()))
        if self.lane != "standin":
            return extra, ""
        try:
            needed = _load(self.desk.root, STANDIN).needed_with(self.desk.root, self.top, extra)
        except SyntaxError as exc:
            return extra, f"Python {sys.version_info[0]}.{sys.version_info[1]} cannot read a file of it (line {exc.lineno}: {exc.msg})"
        return sorted({*extra, *needed}), ""


class Facts:
    """The facts about one subject. Each is looked up when the template asks for it, once."""

    def __init__(self, desk: Desk, subject: Subject) -> None:
        self.desk = desk
        self.subject = subject
        self.part = desk.home(subject.home)
        self.checkout = desk.checkout
        self.limits = desk.limits
        self._values: Dict[str, str] = {}

    # -- lookups shared by several fields ---------------------------------

    @functools.cached_property
    def words(self) -> Tuple[str, ...]:
        """What the note has in backticks."""
        if self.subject.note is None:
            return ()
        text = (self.desk.root / self.subject.note["path"]).read_text(encoding="utf-8")
        return tuple(dict.fromkeys(re.findall(r"`([^`\n]+)`", text)))

    @functools.cached_property
    def spoken(self) -> List[str]:
        """
        Return the files that the note only speaks of.

        Many notes name a folder and then write "`topic.js` does this". The
        file is meant when only one in the folders of the note has that name.
        """
        inside = self.desk.code_of(self.subject.paths)
        found = []
        for word in self.words:
            name = re.sub(r":\d+(-\d+)?$", "", word)
            if re.fullmatch(r"[\w./-]*\w\.[a-z]{1,5}", name):
                fits = [path for path in inside if path.endswith("/" + name)]
                if len(fits) == 1 and fits[0] not in self.subject.paths and fits[0] not in found:
                    found.append(fits[0])
        return found

    @functools.cached_property
    def names(self) -> List[Tuple[str, str, int]]:
        """
        Return the names in the note's backticks that the code has, with file and line.

        A file that the note names or speaks of comes before the rest of its
        part, and the place where a name is made before one that uses it.
        ``__all__`` and the like stand in every module, so they say nothing.
        An ordinary word such as ``known`` counts only where it is made.
        """
        named = [path for path in self._named() if self.checkout.exists(path)]
        rest = [*self.desk.code_of(self.subject.paths), *(self.part.files if self.part.top else ())]
        rest = [path for path in dict.fromkeys(rest) if path not in named]
        texts = {path: self.checkout.text(path) for path in named if not path.endswith((".py", ".pyi"))}
        found: List[Tuple[str, str, int]] = []
        for word in self.words:
            match = re.match(r"^[\w.]+", word)
            name = match.group(0).rstrip(".").rpartition(".")[2] if match is not None else ""
            if name.startswith("__") or len(name) < 3:
                name = ""
            word = word.rstrip("()").strip("[]")
            if len(word) < 5 or set(" /") & set(word) or any(path.endswith("/" + word) for path in named):
                word = ""
            # ``corpus.BuilderConfig``: the submodule is said, so the name is looked for there.
            top = match.group(0).partition(".")[0] if match is not None and "." in match.group(0) else ""
            told = [path for path in self.checkout.below(f"scikitplot/{top}") if not _is_test(path)] if top else []
            place = self._place(name, word, named, told or rest, texts)
            if place is not None and place not in found:
                found.append(place)
        return found

    def _place(
        self, name: str, word: str, named: List[str], rest: List[str], texts: Dict[str, str]
    ) -> Optional[Tuple[str, str, int]]:
        """Return where *name* is made, or else where *word* stands, or ``None``."""
        special = not _is_plain(name)
        # ``const text`` stands in every file; ``function render`` does not.
        made = re.compile(rf"\b(?:function|class{'|const|let|var' if special else ''})[^\S\n]+{re.escape(name)}\b")
        if name:
            for paths, kinds in ((named, ("symbols", "values")), (rest, ("symbols", "values") if special else ("symbols",))):
                # A function or a class first; a value of that name can be only a hand-over.
                for kind in kinds:
                    for path in paths:
                        lines = getattr(self.checkout.module(path), kind)
                        if name in lines:
                            return name, path, lines[name]
                        if path in texts and kind == "symbols":
                            match = made.search(texts[path])
                            if match is not None:
                                return name, path, texts[path].count("\n", 0, match.start()) + 1
        if word and not _is_plain(word):
            for path, text in texts.items():
                start = text.find(word)
                if start >= 0:
                    return word, path, text.count("\n", 0, start) + 1
        return None

    def other(self) -> List[str]:
        """Return the other repositories that the note speaks of (``repositories`` in ``policy.json``)."""
        if self.subject.note is None:
            return []
        text = (self.desk.root / self.subject.note["path"]).read_text(encoding="utf-8")
        return sorted(name for name, words in self.desk.policy["repositories"].items() if any(word in text for word in words))

    def release(self) -> str:
        """Return what the note says about a release note: ``required``, ``not-required`` or ``unknown``."""
        if self.subject.note is None:
            return "none"
        text = (self.desk.root / self.subject.note["path"]).read_text(encoding="utf-8")
        match = re.search(r'^release_note: *"?([\w-]+)"?', text, re.MULTILINE)
        return match.group(1) if match is not None else "none"

    @functools.cached_property
    def way(self) -> Tuple[str, str, str]:
        """Return the way of working, the first word of the title and the heart, by the first rule that is true."""
        for way, title, heart, when in self.desk.texts.ways:
            if holds(when, self._state):
                return way, title, heart
        raise AssertionError("the last way takes the rest")  # pragma: no cover - load_texts checks it

    # -- conditions -------------------------------------------------------

    def conditions(self, *, code: bool = False, copy: bool = False, anyway: bool = False) -> Dict[str, FrozenSet[str]]:
        """Return the values of every condition key, for :func:`holds`."""
        said = {"code": code, "copy": copy, "anyway": anyway, "takeover": anyway and self.subject.state == "claimed"}
        way = "review" if self.subject.note is None else self.way[0]
        return {**self._state, "way": frozenset({way}), **{key: frozenset({"yes" if value else "no"}) for key, value in said.items()}}

    @functools.cached_property
    def _state(self) -> Dict[str, FrozenSet[str]]:
        """What a rule for the way of working can ask: everything but the way itself."""
        subject, note, desk = self.subject, self.subject.note, self.desk
        named = len(self._files_only())
        files = "none" if not named else "one" if named == 1 else "few" if named <= self.limits["files"] else "many"
        uses = {name for path in desk.code_of(subject.paths) for name in desk.uses(path)}
        exists = bool(self.checkout.below(subject.home))

        def one(value: str) -> FrozenSet[str]:
            return frozenset({value or "none"})

        def yes(value: Any) -> FrozenSet[str]:
            return frozenset({"yes" if value else "no"})

        return {
            "mode": one("review" if note is None else "note"),
            "way": frozenset(),
            "kind": one(note["kind"] if note else ""),
            "type": one(note["type"] if note else ""),
            "release": one(self.release()),
            "status": one(note["status"] if note else ""),
            "state": one(subject.state),
            "area": frozenset({subject.area, subject.home}),
            "touches": frozenset(subject.paths),
            "attribution": one(desk.policy["attribution"]),
            "uses": frozenset(uses) or one("nothing"),
            "files": one(files),
            "spoken": yes(self.spoken),
            "wide": yes(named < len(subject.paths)),
            "exists": yes(exists),
            "whole": yes(subject.home in ("scikitplot", "docs", "tools")),
            "decision": yes(note and note["decision"]),
            "github": yes(desk.prs is not None),
            "main": one(desk.main),
            "onmain": one(desk.beside_main.get(note["path"], "yes") if note else "yes"),
            "deselected": yes(self.part.deselected),
            "lane": one(self.part.lane),
            "tests": yes(subject.home != "scikitplot" and self.part.tests),
            "partial": yes(self.part.partial),
            "optional": yes(self.part.extra),
            "skill": yes(self.part.skill),
            "records": yes(self.part.records),
            "neighbours": yes(self.part.users),
            "other": frozenset(self.other()) or one("none"),
        }

    # -- fields -----------------------------------------------------------

    def field(self, name: str) -> str:
        """
        Return the text of a field.

        Raises
        ------
        KeyError
            When the template asks for a field that does not exist, or for one
            of a note where there is no note.
        """
        if name not in FIELDS or (self.subject.note is None and FIELDS[name].startswith("*")):
            raise KeyError(name)
        if name not in self._values:
            self._values[name] = getattr(self, f"_field_{name}")()
        return self._values[name]

    def preset(self, name: str, value: str) -> None:
        """Give a field its text; it is not looked up then."""
        self._values[name] = value

    def used(self) -> Dict[str, str]:
        """Return the fields that were asked for so far."""
        return dict(sorted(self._values.items()))

    @property
    def note(self) -> Dict[str, Any]:
        """The note; fields of a note are only asked when there is one."""
        assert self.subject.note is not None  # noqa: S101 - field() has checked it
        return self.subject.note

    def _field_area(self) -> str:
        return self.subject.area

    def _field_area_name(self) -> str:
        return self.part.name or self.subject.area.split("/")[-1]

    def _field_attribution(self) -> str:
        return self.desk.policy["attribution"]

    def _field_branch(self) -> str:
        area = re.sub(r"[^a-z0-9]+", "-", (self.note["area"].split("/", 1)[-1] or "repo").lower()).strip("-")
        return f"chal/{area}/{self._field_slug()}"

    def _field_changes(self) -> str:
        numbers: List[int] = []
        paths = [path for path in self.subject.paths[: self.limits["files"]] if self.checkout.exists(path)]
        if not paths:
            return "none: nothing of it exists yet"
        for path in paths:
            found = self.desk.changes(path)
            if found is None:
                return f"{NOT_KNOWN}: this clone has no whole history. Ask GitHub: https://github.com/{self.desk.policy['repository']}/commits/main/{path}"
            numbers += [number for number in found if number not in numbers]
        return _numbers(sorted(numbers, reverse=True)[: self.limits["changes"]]) or "none with a number"

    def _field_checks(self) -> str:
        return "\n".join(self._gates()) or "python -B maintenances/_repo/_maintenance/tools/check_records.py"

    def _gates(self) -> List[str]:
        """Return the commands of ``gates-by-path.md`` for the paths this change touches."""
        if not self.checkout.exists(GATES):
            return []
        subject, owner = self.subject, self.part.owner
        area = subject.home[len("scikitplot/"):] if self.part.top else ""
        home = subject.home.rpartition("/")[0] if subject.home.endswith(".py") else subject.home
        touched = [*subject.paths, f"maintenances/{owner}/x.md", f"{FRAGMENTS}/x/1.fix.rst", f"{home}/tests/test_x.py"]
        if subject.note is not None:
            touched.append(subject.note["path"])
        commands: List[str] = []
        for line in self.checkout.text(GATES).split("\n"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) != 2 or not line.startswith("|") or set(cells[0]) <= set("-: "):
                continue
            patterns = re.findall(r"`([^`]+)`", cells[0])
            if "<area>" in cells[0]:
                fits = bool(area)
            else:
                fits = cells[0] == "any file" or any(
                    _inside(path, pattern.rstrip("/")) or fnmatch.fnmatch(path.rpartition("/")[2], pattern)
                    for path in touched for pattern in patterns
                )
            if not fits:
                continue
            for command, remark in re.findall(r"`([^`]+)`(?: \((needs [^)`;]*))?", cells[1]):
                of_area = "<area>" in command
                command = command.replace("<area>", area)
                if command.endswith(".py") and " " not in command:
                    command = f"python -B {command}"
                script = re.match(r"python\S* (?:-B )?(\S+\.py)\b", command)
                if script is None or not self.checkout.exists(script.group(1)):
                    continue
                if of_area:  # each part has a tool of its own, and not each knows every option
                    for option in unknown_options(command, self.desk.root):
                        command = command.replace(f" {option}", "")
                command += f"  # {remark}" if remark else ""
                if command not in commands:
                    commands.append(command)
        return commands

    def _field_code(self) -> str:
        """Return the files, each in a block. Only what is in the commit, and nothing that looks like a key."""
        if not self.checkout.has_git:
            return "Not here: `git` cannot say which files belong to the repository."
        wanted = self.desk.code_of(self.subject.paths)
        named = {name for name, _, _ in self.names}
        wanted += [path for path, words in self.part.tests.items() if path not in wanted and not words.isdisjoint(named)]
        room = self.limits["with_code_kb"] * 1024
        sizes = self.desk.sizes(wanted)
        texts = self.desk.committed(path for path in wanted if (sizes[path] or 0) <= room)
        blocks, left_out = [], []
        for path in wanted:
            size = sizes[path]
            if size is None:
                left_out.append(f"- `{path}`: not in this commit")
            elif size > room:
                left_out.append(f"- `{path}`: too long ({size // 1024} KB)")
            elif "\0" in texts[path]:
                left_out.append(f"- `{path}`: not a text")
            elif self.desk.has_key(path):
                left_out.append(f"- `{path}`: a line looks like a key or a password. Ask me for it")
            else:
                room -= size
                blocks.append(f"### `{path}`\n\n" + _fence(texts[path], path.rpartition(".")[2] if "." in path else "text"))
        if left_out:
            shown = left_out[: self.limits["notes"]]
            more = len(left_out) - len(shown)
            blocks.append("Not here:\n\n" + "\n".join(shown) + (f"\n- and {more} more" if more else ""))
        return "\n\n".join(blocks) or "The note names no file that exists."

    def _field_commit(self) -> str:
        return self.desk.commit

    def _field_decision(self) -> str:
        return self.note["decision"]

    def _field_deselected(self) -> str:
        return self.part.deselected or "none"

    def _missing(self, path: str) -> str:
        """Return what can be said of a path in the note that is not here. Only a plan is surely new."""
        if self.part.lane == "new" and _inside(path, self.subject.home):
            return f"`{path}` (new)"
        if set("*?[") & set(path):
            fits = [one for one in self.checkout.files if one.count("/") == path.count("/") and fnmatch.fnmatchcase(one, path)]
            if fits:
                return f"`{path}`, {_count(len(fits), 'file')}"
        if self.checkout.exists(f"upcoming_changes/{path}"):  # a folder of the ledger: a plan, or a word
            return f"`{path}` (new)" if path.startswith("scikitplot/") else f"`{path}` (a subject, not a folder)"
        twins = [one for one in self.checkout.files if one.endswith("/" + path.rpartition("/")[2])]
        if len(twins) == 1:
            return f"`{path}` (not here; do you mean `{twins[0]}`?)"
        return f"`{path}` (not here: new, moved, or in another repository?)"

    def _field_files(self) -> str:
        cells = []
        for path in self.subject.paths:
            if not self.checkout.exists(path):
                cells.append(self._missing(path))
            elif (self.desk.root / path).is_dir():
                cells.append(f"the folder `{path}`")
            else:
                cells.append(f"`{path}`, {_count(self.checkout.lines(path), 'line')}")
        return _listed(cells, self.limits["names"], ticks=False) or "none"

    def _field_fragment(self) -> str:
        section = self._field_section()
        return f"{FRAGMENTS}/{'<section>' if section == NOT_KNOWN else section}/<number>.{self.note['type'] or '<type>'}.rst"

    def _field_heart(self) -> str:
        return self.way[2]

    def _field_kind(self) -> str:
        return self.note["kind"]

    def _field_largest(self) -> str:
        files = sorted(self.part.files, key=lambda path: (-self.checkout.lines(path), path))[: self.limits["files"]]
        return _listed([f"`{path}` {self.checkout.lines(path)}" for path in files], self.limits["files"], ticks=False) or "none yet"

    def _field_made_by(self) -> str:
        return self.desk.policy["made_by"]

    def _field_names(self) -> str:
        found = [f"`{name}` (`{path}:{line}`)" for name, path, line in self.names]
        return _listed(found, self.limits["names"], ticks=False) or "the code defines none of them"

    def _field_needs(self) -> str:
        lanes = self.desk.lanes
        return " ".join(lanes["requires"]) or NOT_KNOWN

    def _field_note(self) -> str:
        return self.note["path"]

    def _field_note_text(self) -> str:
        return _fence((self.desk.root / self.note["path"]).read_text(encoding="utf-8"))

    def _field_notes(self) -> str:
        if self.subject.note is None:
            found = [note for note in self.desk.notes if self.desk.challenges.belongs(note, self.subject.area)]
            return "\n".join(f"- `{note['path']}`: " + note["title"].replace('\\"', '"') for note in found) or "- none"
        mine = self.subject.note["path"]
        folder = mine.rpartition("/")[0]
        files = set(self._files_only())
        # A folder overlaps too much to say anything: the same file, or filed side by side.
        same = [note["path"] for note in self.desk.notes if files.intersection(note["footprint"])]
        beside = [note["path"] for note in self.desk.notes if note["path"].rpartition("/")[0] == folder]
        found = [path for path in dict.fromkeys(same + beside) if path != mine]
        most = self.limits["notes"]
        shown = [Path(path).stem if path in beside else path for path in found[:most]] + found[most:]
        return f"in `{folder}/`, or with the same files: {_listed(shown, most)}. Leave them alone" if found else "none"

    def _field_numbers(self) -> str:
        return _numbers(self.subject.numbers) or "none"

    def _field_optional(self) -> str:
        found = self.part.extra
        extra = f"extra `[{self._field_area_name()}]` in `pyproject.toml`: "
        return extra + _listed(found, self.limits["names"]) if found else "no extra has its name"

    def _field_pages(self) -> str:
        names = {name for name, _, _ in self.names if not _is_plain(name)}
        # A page that writes a name of the note comes first.
        found = sorted(self.part.pages, key=lambda path: (self.part.pages[path].isdisjoint(names), path))
        if self.part.usage_skill:
            found.insert(min(len(found), self.limits["pages"] - 1), self.part.usage_skill)
        return _listed(found, self.limits["pages"]) or "none names it"

    def _field_partial(self) -> str:
        name = self.part.partial
        return f"`{name}`" if name else "none: only the whole package"

    def _field_public(self) -> str:
        home = self.subject.home
        path = home if home.endswith(".py") else f"{home}/__init__.py"
        if not self.checkout.exists(path):
            return "none yet" if self.part.lane == "new" else "no Python package"
        module = self.checkout.module(path)
        if not module.has_public:
            return f"`{path}` has no `__all__`"
        if module.public is None:
            return f"{NOT_KNOWN}: `__all__` is put together when `{path}` runs"
        return f"{len(module.public)}: {_listed(module.public, self.limits['public_names'])}" if module.public else "0: `__all__` is empty"

    def _field_python(self) -> str:
        return self.checkout.packages.python or NOT_KNOWN

    def _field_questions(self) -> str:
        return self.desk.questions(self._named()) or "No group of questions fits these files."

    def _files_only(self) -> List[str]:
        """Return the paths of the note that are files; one that is not there yet is a file when it has an ending."""
        return [path for path in self.subject.paths
                if (self.desk.root / path).is_file() or (not self.checkout.exists(path) and Path(path).suffix)]

    def _named(self) -> List[str]:
        """Return the files that the note names, and those that it speaks of."""
        return [*self._files_only(), *self.spoken]

    def _field_questions_all(self) -> str:
        return self.desk.questions(self.subject.paths) or "No group of questions fits this code."

    def _field_questions_folders(self) -> str:
        files = self._files_only()
        return self.desk.groups_of(path for path in self.subject.paths if path not in files) or "nothing that a group of questions asks for"

    def _field_records(self) -> str:
        if self.part.lane == "new":
            return "none yet"
        return _listed(self.part.records, 99) or f"none in `maintenances/{self.part.owner}/`"

    def _field_repaired_by(self) -> str:
        return self.desk.policy["repaired_by"]

    def _field_repository(self) -> str:
        return f"https://github.com/{self.desk.policy['repository']}"

    def _field_repository_name(self) -> str:
        return self.desk.policy["repository"]

    def _field_rules(self) -> str:
        found = []
        for path in self.checkout.below(".claude/rules"):
            text = self.checkout.text(path)
            head = text.split("\n---\n")[0] if text.startswith("---\n") else ""
            patterns = re.findall(r'^\s+- "?([^"\n]+)"?$', head, re.MULTILINE)
            if any(fnmatch.fnmatch(one, pattern) or fnmatch.fnmatch(one + "/x", pattern)
                   for one in self.subject.paths for pattern in patterns):
                found.append(path)
        return _listed(found, 99) or "none for these paths only"

    def _field_section(self) -> str:
        text = (self.desk.root / self.note["path"]).read_text(encoding="utf-8")
        match = re.search(r'^towncrier_section: *"?([^"\n]*)"?\s*$', text, re.MULTILINE)
        return match.group(1) if match is not None and match.group(1) not in ("", "unknown") else NOT_KNOWN

    def _field_self(self) -> str:
        return SELF

    def _field_size(self) -> str:
        files = self.part.files
        return f"{_count(len(files), 'file')}, {_count(sum(map(self.checkout.lines, files)), 'line')}" if files else "nothing yet"

    def _field_sizes(self) -> str:
        rows = ["| Size | Files | Lines written by hand | What comes out |", "|---|---|---|---|"]
        for one in self.desk.policy["sizes"]:
            rows.append(f"| {one['size']} | {one['files']} | {one['lines']} | {one['result']} |")
        return "\n".join(rows)

    def _field_skill(self) -> str:
        path = self.part.skill
        if not path:
            return "none of its own"
        text = self.checkout.text(path)
        headings = re.findall(r"^## (.+)$", re.sub(r"^```.*?^```", "", text, flags=re.MULTILINE | re.DOTALL), re.MULTILINE)
        return f"`{path}`: " + _listed([f'"{one}"' for one in headings], self.limits["headings"], ticks=False)

    def _field_slug(self) -> str:
        return Path(self.note["path"]).stem

    def _field_spec(self) -> str:
        name = re.sub(r"[^a-z0-9]+", "_", f"{self._field_area_name()}_{self._field_slug()}".lower()).strip("_")[:60].rstrip("_")
        return f"tools/maint_tools/mutations/{name}.json"

    def _field_standin(self) -> str:
        entry = self.desk.lanes["packages"].get(self.part.top, {})
        extra = "".join(f" --with {name}" for name in entry.get("with", ()))
        return f"python -B tools/maint_tools/submodule_check.py standin {self.part.top or 'PKG'} DEST{extra} --with-auto --checkout --run PYTHON"

    def _field_spoken(self) -> str:
        return _listed(self.spoken, self.limits["names"]) or "none"

    def _field_stated(self) -> str:
        return self.note["status"]

    def _field_submodule(self) -> str:
        home = self.subject.home
        if not self.checkout.below(home):
            # ``build/dependencies`` is a word of the ledger, ``scikitplot/genai`` a plan.
            return f"`{home}` (new): it does not exist yet" if self.part.top else f"`{home}`: a subject, not a folder"
        path = home if home.endswith(".py") else f"{home}/__init__.py"
        said = _sentence(self.checkout.module(path).doc) if self.checkout.exists(path) else ""
        return f'`{home}`: "{said}"' if said else f"`{home}`"

    def _field_tests(self) -> str:
        files = list(self.part.tests)
        if not files:
            return "none yet"
        folders = sorted({path[: path.index("/tests/") + 6] for path in files if "/tests/" in path}) or ["the submodule"]
        names = {name for name, _, _ in self.names if not _is_plain(name)}
        fits = [path for path, words in self.part.tests.items() if not words.isdisjoint(names)]
        said = f"{_count(len(files), 'file')} in {_listed(folders, self.limits['files'])}"
        return said + (f". The names of the note stand in {_listed(fits, self.limits['files'])}" if fits else "")

    def _field_title(self) -> str:
        return self.note["title"].replace('\\"', '"')

    def _field_title_word(self) -> str:
        return self.way[1]

    def _field_type(self) -> str:
        return self.note["type"] or NOT_KNOWN

    def _field_users(self) -> str:
        found = [f"`{name}` ({_listed(paths, 1)})" for name, paths in self.part.users.items()]
        return _listed(found, self.limits["pages"], ticks=False) or "no other submodule imports it"

    def _field_way(self) -> str:
        return self.way[0]

    def _field_why_not(self) -> str:
        lanes = self.desk.lanes
        if self.part.top in lanes["left_out"]:
            return lanes["left_out"][self.part.top]
        entry = lanes["packages"].get(self.part.top, {})
        if "python" not in entry:
            return "every Python that we promise"
        return f"Python {entry['python']}, because {entry['why'].split('; upcoming_changes/')[0]}"

    def _field_with_names(self) -> str:
        names, why = self.part.beside
        return f"`{json.dumps(names)}`" + (f", and perhaps more: {why}" if why else "")


# ---------------------------------------------------------------------------
# All prompts at once


def index(desk: Desk, area: Optional[str], prompts: Dict[str, Tuple[Dict[str, Any], str]]) -> str:
    """Return the table over all prompts: the free ones first, in the order everybody uses."""
    report = desk.plan(max(1, len(desk.notes)))
    slots = {slot["path"]: slot["slot"] for slot in report["slots"]}
    head = [
        f"# {_count(len(prompts), 'prompt')}, a copy for one day",
        "",
        f"Made from commit {desk.commit}" + ("" if desk.prs is not None else ". **It is not known who works on what**: GitHub was not asked") + ".",
        f"Only `{area}`." if area else "",
        *(f"Left out: {mistake}" for path in sorted(desk.broken) for mistake in desk.broken[path]),
        "A note can be solved tomorrow. A chat that can run something gets a newer one with",
        f"`python -B {SELF} --github NOTE`.",
        "",
        "The numbered ones can be done at the same time: they change different files.",
        "",
        "| | Prompt | Way | Kind | State | What it is about |",
        "|---|---|---|---|---|---|",
    ]
    rows = []
    for name, (note, way) in prompts.items():
        number = slots.get(note["path"])
        clash = report["waiting"].get(note["path"])
        state = desk.why(note) or (f"after `{Path(clash).stem}`: the same files" if clash else "free")
        place = (0, number) if number else (1 if clash else 2, 0)
        title = note["title"].replace('\\"', '"').replace("|", "\\|")
        rows.append((place, name, f"| {number or ''} | [{name[:-3]}]({name}) | {way} | {note['kind']} | {state} | {title} |"))
    lines = [line for number, line in enumerate(head) if line or head[number - 1]]
    return "\n".join(lines + [row for _, _, row in sorted(rows)]) + "\n"


def all_prompts(desk: Desk, area: Optional[str] = None, *, code: bool = False) -> Dict[str, bytes]:
    """
    Return the files of ``--all``: a prompt for each note, and ``README.md`` with the table.

    A prompt has the path of its note in the ledger, so the folders are the
    same. Notes that are not free are there too; their state is in the table
    and in the prompt.
    """
    notes = [note for note in desk.notes if area is None or desk.challenges.belongs(note, area)]
    if not notes:
        raise NotFree(f"there is no open note of {area}")
    subjects = [desk.subject(note) for note in notes]
    desk.ask_ahead(subjects)
    files: Dict[str, bytes] = {}
    prompts: Dict[str, Tuple[Dict[str, Any], str]] = {}
    for note, subject in zip(notes, subjects):
        name = note["path"][len("upcoming_changes/"):]
        facts = Facts(desk, subject)
        files[name] = desk.prompt(subject, code=code, copy=True, facts=facts).encode("utf-8")
        prompts[name] = (note, facts.way[0])
    files["README.md"] = index(desk, area, prompts).encode("utf-8")
    return dict(sorted(files.items()))


def _outside(root: Path, path: Path, what: str) -> Path:
    path = path.resolve()
    if path == root or root in path.parents:
        raise ValueError(f"{what} {path} is inside the checkout; name a place outside of it")
    return path


def _replace(path: Path, data: bytes) -> None:
    """Write a file in one step: a stop half way leaves the old one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=str(path.parent), prefix=".pr_prompt-")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        os.chmod(name, 0o644)
        os.replace(name, str(path))
    except BaseException:
        os.unlink(name)
        raise


def write_folder(root: Path, folder: Path, files: Dict[str, bytes]) -> None:
    """
    Make *folder* hold exactly *files*.

    Raises
    ------
    ValueError
        When it lies in the checkout, or holds a file that this program did
        not write or that was changed since. Nothing is written then.

    Notes
    -----
    **Developer notes.** ``.pr_prompt.json`` lists every file with the digests
    it can have. It is written before the first file and once more at the end,
    so a run that was stopped can be repeated.
    """
    folder = _outside(root, folder, "the folder")
    marker = folder / MARKER
    ours: Dict[str, List[str]] = {}
    if marker.is_file():
        ours = json.loads(marker.read_text(encoding="utf-8"))["files"]
    found = [path for path in sorted(folder.rglob("*")) if path.is_symlink() or not path.is_dir()] if folder.exists() else []
    for path in found:
        name = path.relative_to(folder).as_posix()
        if path != marker and (path.is_symlink() or _digest(path.read_bytes()) not in ours.get(name, ())):
            raise ValueError(f"{path} was not written by this program, or was changed since; name another folder")
    digests = {name: _digest(data) for name, data in files.items()}

    def mark(entries: Dict[str, List[str]]) -> None:
        _replace(marker, (json.dumps({"files": entries}, indent=1, sort_keys=True) + "\n").encode("utf-8"))

    mark({name: sorted({*ours.get(name, ()), *([digests[name]] if name in digests else ())}) for name in {*ours, *digests}})
    gone = [path for path in found if path != marker and path.relative_to(folder).as_posix() not in files]
    for path in gone:
        path.unlink()
    for name, data in files.items():
        _replace(folder / name, data)
    # Only a folder that has held a file of ours: an empty one of somebody else stays.
    around = {one for path in gone for one in path.parents if folder in one.parents}
    for path in sorted(around, reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    mark({name: [digest] for name, digest in digests.items()})


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_zip(root: Path, path: Path, files: Dict[str, bytes]) -> None:
    """
    Write *files* as a zip that has the same bytes on every computer.

    Names are sorted and every file has the same date. Nothing is compressed:
    two versions of zlib can press the same text into different bytes.

    Raises
    ------
    ValueError
        When *path* lies in the checkout, or is a file of somebody else.
    """
    path = _outside(root, path, "the file")
    if path.exists():
        mine = False
        if path.is_file() and zipfile.is_zipfile(str(path)):
            with zipfile.ZipFile(str(path)) as archive:
                mine = archive.comment == ZIP_COMMENT
        if not mine:
            raise ValueError(f"{path} is there already and was not written by this program; choose another name")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        archive.comment = ZIP_COMMENT
        for name in sorted(files):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o644 << 16
            archive.writestr(info, files[name])
    _replace(path, buffer.getvalue())


# ---------------------------------------------------------------------------
# --check

_TOP = r"(?:scikitplot|libs|docs|galleries|tools|plugins|upcoming_changes|maintenances|\.claude|\.github)/"
_PATH = re.compile(rf"(?<![\w./<>~-])({_TOP}[\w./<>*()-]*[\w>*/)]|AGENTS\.md|MEMORY\.md|pyproject\.toml)")
#: A path with a space in it, perhaps with a line. Only its two marks say where it ends.
_SPACED = re.compile(rf"`({_TOP}[^`\n]* [^`\n]*?)(?::\d+)?`")


def missing_paths(text: str, root: Path) -> List[str]:
    """Return the paths a prompt names that do not exist and are not marked as ``(new)`` or ``(not here`` anywhere in it."""
    missing = []
    rest = _SPACED.sub(lambda found: "" if os.path.exists(root / found.group(1)) else found.group(), text)
    for path in dict.fromkeys(_PATH.findall(rest)):
        while path.endswith(")") and path.count(")") > path.count("("):
            path = path[:-1]
        if not (set(path) & set("<>*") or os.path.exists(root / path) or f"`{path}` (new)" in text or f"`{path}` (not here" in text):
            missing.append(path)
    return missing


def unknown_options(text: str, root: Path) -> List[str]:
    """Return the options in the printed commands that the program behind them does not have in its text."""
    found = []
    for script, words in re.findall(r"python\S* (?:-B )?([\w./-]+\.py)\b([^\n`#]*)", text):
        if (root / script).is_file():
            code = (root / script).read_text(encoding="utf-8")
            found += [option for option in re.findall(r"(?<=\s)--[a-z][a-z-]*", words) if not re.search(rf"['\"]{option}['\"]", code)]
    return list(dict.fromkeys(found))


def problems(desk: Desk) -> List[str]:
    """
    Return what is wrong with the three texts, tried on every note and every submodule.

    Notes
    -----
    **Developer notes.** The texts are read (and their mistakes found) when
    the :class:`Desk` is made. Here each prompt is written once, because a
    field can be empty for one note only. The text of a note is left out of
    the search for missing paths: a note names what it wants to make.
    """
    found = [mistake for path in sorted(desk.broken) for mistake in desk.broken[path]]
    for facts in desk.everything:
        subject = facts.subject
        name = subject.note["path"] if subject.note else f"--review {subject.area}"
        facts.preset("note_text", "(the note)")
        facts.preset("title", "(its title)")
        if subject.note is None:
            facts.preset("notes", "(titles of notes)")
        facts.preset("changes", "(not asked)")
        text = desk.prompt(subject, facts=facts)
        found += [f"{name}: names {path}, which does not exist" for path in missing_paths(text, desk.root)]
        found += [f"{name}: a command has {option}, which its program does not know" for option in unknown_options(text, desk.root)]
    return found


#: Conditions that depend on the run, or on a setting, and not on the note.
_OF_THE_RUN = ("code", "copy", "github", "main", "state", "onmain", "anyway", "takeover", "attribution")


def never_printed(desk: Desk) -> List[str]:
    """
    Return the parts and lines of the template that no note and no part of the package asks for today.

    Notes
    -----
    **Developer notes.** This is no mistake by itself: the last note of a kind
    can be solved, and its line waits for the next one. It is told because a
    line with two conditions that exclude each other looks the same.
    """
    states = [facts.conditions() for facts in desk.everything]

    def fits(conditions: Iterable[Condition]) -> Set[int]:
        asked = [one for one in conditions if one.key not in _OF_THE_RUN]
        return {number for number, state in enumerate(states) if holds(asked, state)}

    found = []
    for part in desk.texts.parts:
        around = fits(part.when)
        if not around:
            found.append(f"{desk.texts.place}:{part.lines[0].number}: part {part.name!r}")
            continue
        found += [f"{desk.texts.place}:{line.number}: {line.text.strip()[:60]!r}" for line in part.lines if line.when and not around & fits(line.when)]
    return found


# ---------------------------------------------------------------------------
# The command


def find_root(start: Path) -> Path:
    """Return the checkout around *start*, else the one this program is in."""
    for folder in (start, *start.parents, *HERE.parents):
        if (folder / CHALLENGES).is_file() and (folder / "upcoming_changes/TEMPLATE.md").is_file():
            return folder
    raise ValueError("no checkout of scikit-plots here; go into one, or name it with --root")


def _say(text: str) -> None:
    """Print as UTF-8 with ``\\n``, also on Windows: the same bytes everywhere."""
    sys.stdout.flush()
    sys.stdout.buffer.write((text.rstrip("\n") + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pr_prompt.py", description="Write the prompt that turns one ledger note into one pull request.")
    parser.add_argument("target", nargs="?", help="a note (its path, or its name) or a part such as corpus; without it: any note")
    parser.add_argument("--slot", type=int, metavar="K", help="the K-th free note, so that several chats do not take the same")
    parser.add_argument("--anyway", action="store_true", help="write the prompt of a named note also when it is not free")
    parser.add_argument("--with-code", action="store_true", help="put the files in, for a chat that can only read")
    asked = parser.add_mutually_exclusive_group()
    asked.add_argument("--review", action="store_true", help="no note: look for new faults in the named part")
    asked.add_argument("--decisions", action="store_true", help="list the notes that wait for the maintainer, with the question")
    asked.add_argument("--questions", nargs="+", metavar="PATH", help="print the questions that fit these files")
    asked.add_argument("--fields", action="store_true", help="list what the template can use: fields and conditions")
    asked.add_argument("--check", action="store_true", help="check the three texts on every note; exit 1 when something is wrong")
    parser.add_argument("--all", type=Path, metavar="DIR", help="write every prompt into this folder, outside of the checkout")
    parser.add_argument("--zip", type=Path, metavar="FILE", help="write every prompt into this zip")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--github", action="store_true", help="ask GitHub (gh) who works on what")
    source.add_argument("--open-prs", type=Path, metavar="FILE", help="the open pull requests as JSON, as next_challenges.py reads them")
    parser.add_argument("--root", type=Path, help="the checkout (default: the one around this folder)")
    parser.add_argument("--texts", type=Path, default=REFERENCES, metavar="DIR", help="another folder with the three texts")
    parser.add_argument("--json", action="store_true", help="print one prompt with its facts, or a list, as JSON")
    return parser


#: What can stand beside each question. A word that would do nothing is refused: the person expects something of it.
_BESIDE = {
    "review": ("target", "with_code"), "decisions": ("target",), "questions": (), "fields": (), "check": (),
    "all": ("target", "with_code", "zip"), "zip": ("target", "with_code", "all"),
}


def _check_words(args: argparse.Namespace) -> None:
    """Refuse words of the command line that do not fit together."""
    given = [name for name in ("target", "slot", "anyway", "with_code", *_BESIDE) if getattr(args, name) not in (None, False)]
    for name in given:
        wrong = [other for other in given if other != name and other not in _BESIDE.get(name, given)]
        if wrong:
            shown = "the name of a note or a part" if wrong[0] == "target" else "--" + wrong[0].replace("_", "-")
            raise ValueError(f"--{name} does not go together with {shown}")
    if args.anyway and args.target is None:
        raise ValueError("--anyway needs the name of a note")


def _answer(args: argparse.Namespace, desk: Desk) -> Tuple[Any, str, int]:
    """Return the answer as data and as text, and the exit code."""
    if args.check:
        found = problems(desk)
        silent = [f"not printed for any note of today: {one}" for one in never_printed(desk)]
        return found + silent, "\n".join(found or ["template, questions and policy: PASS", *silent]), 1 if found else 0
    if args.fields:
        known = vocabulary(desk.root, [one[0] for one in desk.texts.ways], [group.name for group in desk.texts.groups], desk.policy)
        data = {"fields": FIELDS, "conditions": {key: sorted(values) if values else "a path" for key, values in known.items()}}
        text = ["Fields (`*`: only for a note):", ""] + [f"  {{{name}}}: {what}" for name, what in sorted(FIELDS.items())]
        text += ["", "Conditions:", ""] + [f"  {key}: {', '.join(sorted(values)) if values else 'a path'}" for key, values in sorted(known.items())]
        return data, "\n".join(text), 0
    if args.questions:
        paths = [Path(path).as_posix() for path in args.questions]
        missing = [path for path in paths if not desk.checkout.exists(path)]
        if missing:
            raise ValueError(f"no such file: {', '.join(missing)}")
        desk.checkout.add(paths)
        code = desk.code_of(paths)
        unread = [desk.checkout.module(path).error for path in code if desk.checkout.module(path).error]
        if len(unread) == len(code):
            raise ValueError("nothing could be read: " + ("; ".join(unread) or f"no file in {', '.join(paths)}"))
        text = desk.questions(paths) or "No group of questions fits this code."
        text += "".join(f"\n\nNot read, so none of its questions is here: {one}" for one in unread)
        return text, text, 0

    note, area = desk.find(args.target) if args.target else (None, "")
    if args.anyway and note is None:
        raise ValueError(f"--anyway needs the name of a note, and {area} is a part")
    if args.decisions:
        waiting = {one["path"]: one["decision"] for one in desk.notes
                   if one["decision"] and (not area or desk.challenges.belongs(one, area)) and (note is None or one is note)}
        held = {path: f"\n   {_numbers(desk.claims[path])} holds this note: perhaps the answer is there already." for path in waiting if path in desk.claims}
        text = "\n".join(f"{number}. {path}\n   {asked}{held.get(path, '')}" for number, (path, asked) in enumerate(waiting.items(), 1))
        return waiting, text or "No note waits for a decision.", 0
    if args.all is not None or args.zip is not None:
        if note is not None or args.slot is not None:
            raise ValueError("--all and --zip are for every note, or for every note of one part")
        if args.all is not None and args.zip is not None and args.all.resolve() in args.zip.resolve().parents:
            raise ValueError("the zip cannot lie in the folder of --all: that folder holds the prompts only")
        files = all_prompts(desk, area or None, code=args.with_code)
        if args.all is not None:
            write_folder(desk.root, args.all, files)
        if args.zip is not None:
            write_zip(desk.root, args.zip, files)
        return sorted(files), f"{_count(len(files) - 1, 'prompt')} and README.md written", 0
    if args.review:
        if note is not None or not area:
            raise ValueError("--review needs a part, such as corpus")
        subject = desk.subject(None, area)
        if not desk.checkout.below(subject.home):
            raise NotFree(f"{area} does not exist yet: there is nothing to review")
    elif note is not None:
        if args.slot is not None:
            raise ValueError("a note has no number: name a note, or use --slot")
        why = desk.why(note)
        if why and not args.anyway:
            raise NotFree(f"{note['path']} is not free: {why}.\nTo get its prompt all the same: --anyway")
        subject = desk.subject(note)
    else:
        subject = desk.subject(desk.choose(area or None, 1 if args.slot is None else args.slot))
    facts = Facts(desk, subject)
    text = desk.prompt(subject, code=args.with_code, anyway=args.anyway, facts=facts)
    state = facts.conditions(code=args.with_code, anyway=args.anyway)
    data = {
        "note": subject.note["path"] if subject.note else None,
        "conditions": {key: sorted(values) for key, values in state.items()},
        "fields": facts.used(),
        "warnings": desk.warnings,
        "prompt": text,
    }
    return data, text, 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command; exit 0 done, 1 nothing is free, 2 wrong input."""
    args = _parser().parse_args(argv)
    try:
        _check_words(args)
        root = (args.root or find_root(Path.cwd().resolve())).resolve()
        if args.slot is not None and args.slot < 1:
            raise ValueError("--slot begins with 1")
        desk = Desk(root, folder=args.texts.resolve(), github=args.github, open_prs=args.open_prs)
        data, text, code = _answer(args, desk)
    except NotFree as exc:
        print(f"pr_prompt: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"pr_prompt: {exc}", file=sys.stderr)  # noqa: T201
        return 2
    for warning in (*desk.warnings, *(f"left out: {one}" for path in sorted(desk.broken) for one in desk.broken[path])):
        print(f"pr_prompt: {warning}", file=sys.stderr)  # noqa: T201
    _say(json.dumps(data, indent=1, sort_keys=True) if args.json else text)
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
