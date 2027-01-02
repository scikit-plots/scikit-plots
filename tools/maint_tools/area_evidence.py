#!/usr/bin/env python3
"""
Refresh a maintenance area's records after its runtime was reviewed.

Why this exists
---------------
A maintenance area (``maintenances/<area>/_maintenance/``) records the
fingerprint of the runtime it describes in ``TRACKER.json`` and
``EVIDENCE.json``. Any change to the runtime makes both stale, and the
area's ``check_trackers.py`` then fails. Refreshing them by hand takes five
steps that are easy to get wrong in the same way each time:

1. ``check_trackers.py --update`` regenerates ``TRACKER.json``;
2. ``EVIDENCE.json`` takes the new fingerprint;
3. each gate verified in this pass gets its status, its log and the log's
   SHA-256;
4. the maintenance log is captured again, by running the commands it
   records. It must be captured while the records are consistent, or the
   log shows the failure of its own hash check. So the run is written to a
   temporary file, which then replaces the log, and the log is hashed again.
5. ``check_trackers.py`` decides the result. This tool does not.

Usage
-----
::

    python -B tools/maint_tools/area_evidence.py refresh AREA
        [--gate NAME STATUS LOG DETAIL ...] [--command "python -B PATH ..."]
        [--date YYYY-MM-DD] [--repo ROOT] [--json]
    python -B tools/maint_tools/area_evidence.py refresh --stale
        [--date YYYY-MM-DD] [--repo ROOT] [--json]
    python -B tools/maint_tools/area_evidence.py check [--base BASE_CHECKOUT]
        [--jobs N] [--timeout SECONDS] [--repo ROOT] [--json]

``refresh --stale`` refreshes every live area whose checker does not pass, one
after another. An area that is refused, or still fails, does not stop the
others; the exit status is 1 then. Use it only for a change that was reviewed
in all of them, such as a rule renamed in many comments.

``check`` runs the checker of every live area (a folder under
``maintenances/`` with a ``MAINTENANCE.json``, outside any ``history/``
folder; its checker is ``_maintenance/check_trackers.py`` or
``_maintenance/tools/check_trackers.py``) and exits 1 when one exits
non-zero, times out, or is missing. With ``--base DIR``, a checkout of the
branch the change goes into, each area that does not pass is run there too
and its ``origin`` is reported: ``this change`` (it passes on the base, so
the change being checked made it fail: refresh it in the same change),
``base`` (it fails there too: inherited, fix it on the base branch), or
``new`` (no such area on the base). The exit status does not depend on it:
an inherited failure still fails. Every checker reports
``maintenance=PASS`` with exit status 0 whatever its release status; their
JSON reports differ in shape, so the exit status is what is compared. CI
runs it on every pull request: an area whose runtime changed without its
records failing silently is what this stops (``cexternals/_annoy`` drifted
in PR 1070 and stayed red, unseen, until PR 1122).

``LOG`` is a path under ``maintenances/AREA/_maintenance/evidence/``, written
before this tool runs (the module tests of a built extension, say). The exit
status is 0 when the area's checker reports ``maintenance=PASS``, 1 when it
does not, and 2 when the request is refused or the area's checker refuses
``--update``; nothing is written then.

Notes
-----
**What it never does.** It does not re-hash a log that it was not given as a
``--gate``, except the maintenance log, which it captures again itself. A
log that changed after it was recorded stays a failure, so that drift is
not blessed blind. It does not change ``REVIEW.json``, and it does not set a
gate that was not named.

**Idempotent.** An area whose checker already reports PASS is left as it
is unless a ``--gate`` or ``--command`` is given: a test log records its run
time, so capturing it again would change it every time.

**A failing maintenance log is RED** (FAIL in the ``input_digest``
layout). When a command recorded in the
maintenance log exits non-zero, that gate is set to RED whatever status it
had or was given, and the refresh reports ``maintenance=FAIL`` (exit 1), even
if the area's checker passes. Some checkers do not run the area's own
contract tests, so a log of failing tests would otherwise be recorded GREEN.

**Which commands run.** The maintenance log's own ``$ COMMAND`` lines, or
``--command`` when the log has none. Each one must be ``python`` (optionally
with ``-B``) followed by a script inside the area's ``_maintenance``
directory. It runs without a shell, with this interpreter, from the
repository root, and with ``PYTHONDONTWRITEBYTECODE=1``. ``--command``
replaces the recorded commands, and the log then carries them as ``$``
lines, so the next refresh needs no ``--command``.

**Layouts.** An ``EVIDENCE.json`` with a ``gates`` object (per-gate
``status``, ``log`` and ``sha256``) is handled, in either form the areas use
(:data:`LAYOUTS`): ``runtime_fingerprint`` with GREEN/RED statuses, or
``input_digest`` with PASS/FAIL statuses (``cexternals/_annoy``, whose digest
also binds its build inputs, ``meson.options`` among them). The fingerprint is
always the one the area's own checker computes; this tool never computes or
types one. An area that keeps ``lanes`` (``cleanprompt``, ``datasets``,
``levenshtein``, ``logging``) knows best how its file looks, so its own
``check_trackers.py --update`` writes the fingerprint, and this tool only adds
the date and judges the result. Its lanes are left as they are: ``--gate`` and
``--command`` are refused there. An ``EVIDENCE.json`` of any other form is
refused with exit 2. ``AREA`` is the path under ``maintenances/``, nested
ones included (``cexternals/_annoy``).

**Commands of the maintenance log.** ``python -B SCRIPT ...`` with a script
in the area, ``python -B -m pytest PATH ...`` with paths in the area, or
``python -B -m unittest discover -s DIR [-t DIR] [-p PATTERN] [-v]`` with
directories in the area.

**Developer notes.** Standard library only; no import of ``scikitplot``.
Python 3.8 and newer. The JSON is written with two-space indentation and
non-ASCII kept, as the areas write it, and the key order is preserved.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: Version of the ``--json`` report.
FORMAT = 1

#: Statuses a gate may be given in the ``runtime_fingerprint`` layout.
STATUSES = ("GREEN", "RED", "UNAVAILABLE", "BLOCKED")

#: The ``EVIDENCE.json`` layouts with a ``gates`` object, by the key holding
#: the fingerprint: the statuses a gate may take, and the one a maintenance
#: log whose commands failed gets.
LAYOUTS = {
    "runtime_fingerprint": {"statuses": STATUSES, "failed": "RED"},
    "input_digest": {"statuses": ("PASS", "FAIL", "UNAVAILABLE"), "failed": "FAIL"},
}

#: The keys of a fingerprint that an area's checker may report: one of
#: :data:`LAYOUTS`, or the one of most areas with ``lanes``.
REPORTED = (*LAYOUTS, "runtime_tree_fingerprint")

#: Name of the maintenance log, which this tool captures itself.
MAINTENANCE_LOG = "maintenance-tests.log"

#: Prefix of a recorded command line in a log.
_PROMPT = "$ "

#: Keys a gate's description is kept under, in order of preference.
_DETAIL_KEYS = ("detail", "note")

#: Keys an area records its refresh date under.
_DATE_KEYS = ("recorded_on", "updated_at")


class UsageError(ValueError):
    """A request this tool refuses before it writes anything."""


class CheckerError(RuntimeError):
    """The area's checker gave no usable report (it refused, or crashed)."""


def _repo_root(start: Path) -> Path:
    """Return the checkout root above ``start`` (the folder holding ``maintenances``)."""
    for candidate in (start, *start.parents):
        if (candidate / "maintenances").is_dir() and (candidate / "tools").is_dir():
            return candidate
    raise UsageError(f"no scikit-plots checkout above {start}")


def _area_dir(root: Path, area: str) -> Path:
    """Return ``maintenances/AREA/_maintenance``; ``AREA`` may be nested (``cexternals/_annoy``)."""
    parts = area.split("/") if area else []
    if not parts or "\\" in area or any(p in ("", ".", "..") or p.startswith("~") for p in parts):
        raise UsageError(f"area must be a folder path under maintenances/, got {area!r}")
    path = root / "maintenances" / Path(*parts) / "_maintenance"
    if not _inside(path, root / "maintenances"):
        raise UsageError(f"area is not under maintenances/: {area!r}")
    if not (path / "check_trackers.py").is_file():
        raise UsageError(f"{path.relative_to(root)} has no check_trackers.py")
    return path


def normalize_log(path: Path) -> bool:
    """
    Put ``path`` in the form the pre-commit hooks leave it; return whether it changed.

    Two hooks edit a committed log: ``trailing-whitespace`` strips trailing
    spaces and tabs from each line, and ``end-of-file-fixer`` ends a
    non-empty file with exactly one newline (trailing blank lines dropped, a
    missing newline added; an empty file stays empty). Done before the hash
    is taken, a log the hooks would touch is hashed in its final form, so the
    commit does not leave a hash mismatch behind.
    """
    data = path.read_bytes()
    text = data.decode("utf-8", errors="surrogateescape")
    lines = text.split("\n")
    fixed = "\n".join(line.rstrip(" \t") for line in lines)
    if fixed.strip("\n"):
        fixed = fixed.rstrip("\n") + "\n"
    else:
        fixed = ""  # nothing but blank lines: the hook leaves an empty file
    if fixed == text:
        return False
    path.write_bytes(fixed.encode("utf-8", errors="surrogateescape"))
    return True


def _sha256(path: Path) -> str:
    """Return the hex SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> Dict[str, Any]:
    """Return a JSON object from ``path``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise UsageError(f"{path} does not hold a JSON object")
    return data


def _indent(path: Path) -> int:
    """Return the indentation ``path`` is written with (2 when it cannot tell)."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 2
    if len(lines) > 1:
        width = len(lines[1]) - len(lines[1].lstrip(" "))
        if width > 0:
            return width
    return 2


def _dump(path: Path, data: Dict[str, Any]) -> None:
    """Write ``data`` as the area wrote it: its indentation, non-ASCII kept, LF."""
    text = json.dumps(data, indent=_indent(path), ensure_ascii=False) + "\n"
    path.write_bytes(text.encode("utf-8"))


def _layout(evidence: Dict[str, Any], where: str) -> str:
    """Return the fingerprint key of ``evidence`` (a :data:`LAYOUTS` key)."""
    keys = [key for key in LAYOUTS if key in evidence]
    if not isinstance(evidence.get("gates"), dict) or len(keys) != 1:
        raise UsageError(
            f"{where}: EVIDENCE.json needs a gates object and exactly one of "
            f"{', '.join(LAYOUTS)}; this layout is not handled"
        )
    return keys[0]


def _inside(path: Path, parent: Path) -> bool:
    """Return whether ``path`` resolves inside ``parent``."""
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _env() -> Dict[str, str]:
    """Return the environment the area's commands run in."""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def parse_command(text: str, root: Path, area_dir: Path) -> List[str]:
    """
    Return the argument list for a recorded ``python -B SCRIPT ...`` line.

    ``python -B -m pytest ARG ...`` is accepted too, for an area whose
    contract tests are a pytest module with no ``__main__`` runner: run as a
    script it would run nothing and exit 0. Every argument that does not
    start with ``-`` must then be a path inside the area, and an option's
    value must be joined to it (``-pno:cacheprovider``, ``-o=addopts=``),
    so no other code is named.

    Parameters
    ----------
    text : str
        The command as the log records it, without the ``$`` prompt.
    root : pathlib.Path
        Checkout root; a relative script path is taken from here.
    area_dir : pathlib.Path
        The area's ``_maintenance`` directory, which the script must be in.

    Returns
    -------
    list of str
        ``[sys.executable, "-B", script, *args]`` or
        ``[sys.executable, "-B", "-m", "pytest", *args]``.

    Raises
    ------
    UsageError
        If the command is not ``python`` running a script in the area.
    """
    words = shlex.split(text)
    if not words or words[0] not in ("python", "python3"):
        raise UsageError(f"not a python command: {text!r}")
    rest = words[1:]
    while rest and rest[0] == "-B":
        rest = rest[1:]
    if rest[:2] == ["-m", "pytest"]:
        args = rest[2:]
        paths = [a for a in args if not a.startswith("-")]
        if not paths:
            raise UsageError(f"pytest needs a path in the area: {text!r}")
        for arg in paths:
            if not (root / arg).exists() or not _inside(root / arg, area_dir):
                raise UsageError(f"pytest path is not in {area_dir.relative_to(root)}: {arg}")
        return [sys.executable, "-B", "-m", "pytest", *args]
    if rest[:3] == ["-m", "unittest", "discover"]:
        return [sys.executable, "-B", "-m", "unittest", "discover",
                *_unittest_args(rest[3:], text, root, area_dir)]
    if not rest or rest[0].startswith("-"):
        raise UsageError(f"expected a script after python: {text!r}")
    script = root / rest[0]
    if not script.is_file() or not _inside(script, area_dir):
        raise UsageError(f"script is not a file in {area_dir.relative_to(root)}: {rest[0]}")
    return [sys.executable, "-B", str(script), *rest[1:]]


#: ``unittest discover`` options taking a directory, a pattern, or nothing.
_UNITTEST_DIRS = ("-s", "-t")
_UNITTEST_FLAGS = ("-v", "-q", "-f", "-b", "-c")


def _unittest_args(args: Sequence[str], text: str, root: Path, area_dir: Path) -> List[str]:
    """Check ``unittest discover`` options: ``-s`` given, directories in the area."""
    out: List[str] = []
    seen_start = False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in _UNITTEST_FLAGS:
            out.append(arg)
            i += 1
            continue
        if arg in _UNITTEST_DIRS + ("-p",) and i + 1 < len(args):
            value = args[i + 1]
            if arg == "-p":
                if "/" in value or "\\" in value or value.startswith("-"):
                    raise UsageError(f"unittest -p takes a file name pattern: {text!r}")
            elif not (root / value).is_dir() or not _inside(root / value, area_dir):
                raise UsageError(f"unittest {arg} is not a directory in {area_dir.relative_to(root)}: {value}")
            seen_start = seen_start or arg == "-s"
            out += [arg, value]
            i += 2
            continue
        raise UsageError(f"unittest discover option not accepted: {arg!r} in {text!r}")
    if not seen_start:
        raise UsageError(f"unittest discover needs -s DIR in the area: {text!r}")
    return out


def recorded_commands(log: Path) -> List[str]:
    """Return the ``$ COMMAND`` lines of a log, in order, without the prompt."""
    if not log.is_file():
        return []
    lines = log.read_text(encoding="utf-8").splitlines()
    return [line[len(_PROMPT):] for line in lines if line.startswith(_PROMPT)]


def capture(commands: Sequence[str], root: Path, area_dir: Path) -> Tuple[str, List[str]]:
    """
    Run ``commands``; return the log text and the commands that failed.

    The text holds each ``$`` line, then its output: stdout and stderr
    together, as a terminal shows it. Runs are separated by one blank line;
    the text ends with a newline. A failed command is listed as
    ``"exit N: COMMAND"``.
    """
    parts = []
    failed = []
    for text in commands:
        argv = parse_command(text, root, area_dir)
        done = subprocess.run(  # noqa: S603 - argv is validated, no shell
            argv,
            cwd=str(root),
            env=_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        out = done.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
        if not out.endswith("\n"):
            out += "\n"
        out = "\n".join(line.rstrip(" \t") for line in out.split("\n"))
        parts.append(f"{_PROMPT}{text}\n{out}")
        if done.returncode != 0:
            failed.append(f"exit {done.returncode}: {text}")
    return "\n".join(parts), failed


def check(area_dir: Path, root: Path, *args: str) -> Dict[str, Any]:
    """Run the area's ``check_trackers.py --json`` (plus ``args``) and return its report."""
    done = subprocess.run(  # noqa: S603 - fixed script inside the area
        [sys.executable, "-B", str(area_dir / "check_trackers.py"), *args, "--json"],
        cwd=str(root),
        env=_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    try:
        report = json.loads(done.stdout.decode("utf-8"))
    except ValueError:
        raise CheckerError(
            "check_trackers.py printed no JSON report:\n"
            + done.stderr.decode("utf-8", errors="replace")
        ) from None
    if not isinstance(report, dict) or not any(key in report for key in REPORTED):
        raise CheckerError(f"check_trackers.py report has none of {', '.join(REPORTED)}")
    return report


def _gate_log(value: str, root: Path, area_dir: Path) -> str:
    """Return a gate log path, relative to the root, after checking it."""
    path = root / value
    if not path.is_file() or not _inside(path, area_dir / "evidence"):
        raise UsageError(f"gate log is not a file under {area_dir.relative_to(root)}/evidence: {value}")
    return path.resolve().relative_to(root.resolve()).as_posix()


def _set_gate(gates: Dict[str, Any], name: str, status: str, log: str, detail: str, root: Path) -> None:
    """Set one gate, keeping its other keys and the detail key it already uses."""
    entry = gates.get(name)
    entry = dict(entry) if isinstance(entry, dict) else {}
    key = next((k for k in _DETAIL_KEYS if k in entry), _DETAIL_KEYS[0])
    normalize_log(root / log)
    entry.update({"status": status, "log": log, "sha256": _sha256(root / log), key: detail})
    gates[name] = entry


def _maintenance_gate(gates: Dict[str, Any]) -> Optional[str]:
    """Return the name of the gate whose log is the maintenance log, if one is."""
    names = [
        name
        for name, entry in gates.items()
        if isinstance(entry, dict) and str(entry.get("log") or "").endswith("/" + MAINTENANCE_LOG)
    ]
    if len(names) > 1:
        raise UsageError(f"several gates record {MAINTENANCE_LOG}: {names}")
    return names[0] if names else None


def refresh(
    area: str,
    root: Path,
    gates: Sequence[Sequence[str]] = (),
    commands: Optional[Sequence[str]] = None,
    date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Refresh one area's records and return the area checker's verdict.

    Parameters
    ----------
    area : str
        Folder name under ``maintenances/``.
    root : pathlib.Path
        Checkout root.
    gates : sequence of (name, status, log, detail), default ()
        Gates verified in this pass. ``log`` is relative to ``root``.
    commands : sequence of str or None, default None
        Commands for the maintenance log; ``None`` uses the ones it records.
    date : str or None, default None
        ISO date for ``recorded_on`` / ``updated_at`` when the file has one;
        ``None`` is today's date in UTC.

    Returns
    -------
    dict
        ``area``, ``runtime_fingerprint``, ``maintenance_status``,
        ``release_status``, ``changed``, ``gates`` (names set) and
        ``errors`` (the checker's, empty lists dropped). An area that
        already passes, asked for no gate and no command, is left
        untouched (``changed`` false), so a second refresh writes nothing.

    Raises
    ------
    UsageError
        For a refused request; nothing has been written then.
    """
    area_dir = _area_dir(root, area)
    evidence_path = area_dir / "EVIDENCE.json"
    evidence = _load(evidence_path)
    if "lanes" in evidence and "gates" not in evidence and any(k in evidence for k in REPORTED):
        if gates or commands:
            raise UsageError(f"{area} keeps lanes: edit them by hand, and refresh without --gate and --command")
        return _refresh_lanes(area, area_dir, root, date)
    key = _layout(evidence, area)
    layout = LAYOUTS[key]
    recorded = evidence["gates"]
    for name, status, log, _detail in gates:
        if status not in layout["statuses"]:
            raise UsageError(
                f"gate {name}: status must be one of {layout['statuses']}, got {status!r}"
            )
    checked = [(n, s, _gate_log(log, root, area_dir), d) for n, s, log, d in gates]
    when = date or _dt.datetime.now(_dt.timezone.utc).date().isoformat()
    _dt.date.fromisoformat(when)  # raises ValueError for a malformed date

    maintenance = _maintenance_gate(recorded)
    log_path = area_dir / "evidence" / MAINTENANCE_LOG
    to_run = list(commands) if commands else recorded_commands(log_path)
    if maintenance is not None and not to_run:
        raise UsageError(f"{area}: {MAINTENANCE_LOG} records no '$ ' commands; pass --command")
    for text in to_run:
        parse_command(text, root, area_dir)

    before = check(area_dir, root)
    if key not in before:
        raise CheckerError(f"check_trackers.py reports no {key}, the key its EVIDENCE.json holds")
    if before.get("maintenance_status") == "PASS" and not checked and not commands:
        return _report(area, before, [], changed=False)

    original = evidence_path.read_bytes()
    # Gates first: a checker whose --update refuses while a log hash is stale
    # (cython's does) must see the named gates already current.
    for name, status, log, detail in checked:
        _set_gate(recorded, name, status, log, detail, root)
    if maintenance is not None and log_path.is_file():
        recorded[maintenance]["sha256"] = _sha256(log_path)
    _dump(evidence_path, evidence)

    try:
        check(area_dir, root, "--update")
    except CheckerError:
        evidence_path.write_bytes(original)  # a refused refresh writes nothing
        raise
    # --update may rewrite EVIDENCE.json itself (cython writes the fingerprint).
    evidence = _load(evidence_path)
    recorded = evidence["gates"]
    # The fingerprint the area's own checker computes, never one typed here.
    evidence[key] = check(area_dir, root)[key]
    for key in _DATE_KEYS:
        if key in evidence:
            evidence[key] = when
    _dump(evidence_path, evidence)

    failed: List[str] = []
    if maintenance is not None:
        text, failed = capture(to_run, root, area_dir)
        fd, tmp = tempfile.mkstemp(dir=str(log_path.parent), prefix=".capture-")
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8"))
        os.replace(tmp, str(log_path))
        normalize_log(log_path)
        recorded[maintenance]["sha256"] = _sha256(log_path)
        if failed:
            # The log records a failure, so it cannot back a passing gate.
            recorded[maintenance]["status"] = layout["failed"]
        _dump(evidence_path, evidence)

    names = [name for name, *_ in checked] + ([maintenance] if maintenance else [])
    return _report(area, check(area_dir, root), names, changed=True, failed=failed)


def _refresh_lanes(area: str, area_dir: Path, root: Path, date: Optional[str]) -> Dict[str, Any]:
    """Let an area with ``lanes`` record its fingerprint itself; see :func:`refresh`."""
    when = date or _dt.datetime.now(_dt.timezone.utc).date().isoformat()
    _dt.date.fromisoformat(when)  # raises ValueError for a malformed date
    before = check(area_dir, root)
    if before.get("maintenance_status") == "PASS":
        return _report(area, before, [], changed=False)
    kept = {path: path.read_bytes() for path in sorted(area_dir.glob("*.json"))}
    passes = False
    try:
        check(area_dir, root, "--update")
        passes = check(area_dir, root).get("maintenance_status") == "PASS"
    finally:
        if not passes:  # refused, or not enough: a refresh that does not help writes nothing
            for path, content in kept.items():
                path.write_bytes(content)
    if not passes:
        return _report(area, before, [], changed=False)
    evidence = _load(area_dir / "EVIDENCE.json")
    for key in _DATE_KEYS:
        if key in evidence:
            evidence[key] = when
    _dump(area_dir / "EVIDENCE.json", evidence)
    return _report(area, check(area_dir, root), [], changed=True)


def refresh_stale(root: Path, date: Optional[str] = None) -> Dict[str, Any]:
    """
    Refresh every live area whose checker does not pass.

    Parameters
    ----------
    root : pathlib.Path
        Checkout root.
    date : str or None, default None
        As in :func:`refresh`.

    Returns
    -------
    dict
        ``format``, ``areas`` (one report of :func:`refresh` each, or ``area``
        and ``refused``, the reason) and ``failed`` (the areas that still do not
        pass). Nothing is stale: both lists are empty.
    """
    rows: List[Dict[str, Any]] = []
    for area in check_all(root)["failed"]:
        try:
            rows.append(refresh(area, root, date=date))
        except (UsageError, CheckerError) as exc:
            rows.append({"area": area, "refused": str(exc)})
    failed = [row["area"] for row in rows if row.get("maintenance_status") != "PASS"]
    return {"format": FORMAT, "areas": rows, "failed": failed}


def _report(
    area: str,
    report: Dict[str, Any],
    gates: List[str],
    changed: bool,
    failed: Sequence[str] = (),
) -> Dict[str, Any]:
    """Return this tool's report from the area checker's, plus failed log commands."""
    errors = {k: v for k, v in (report.get("errors") or {}).items() if v}
    errors.update({k: v for k, v in report.items() if k.endswith(("_errors", "_findings")) and v})
    if failed:
        errors[MAINTENANCE_LOG] = list(failed)
    return {
        "format": FORMAT,
        "area": area,
        "changed": changed,
        "runtime_fingerprint": next(report[k] for k in REPORTED if k in report),
        "maintenance_status": "FAIL" if failed else report.get("maintenance_status"),
        "release_status": report.get("release_status"),
        "gates": gates,
        "errors": errors,
    }


#: Seconds one area checker may take (the slowest took 3 s on 2026-12-06).
CHECK_TIMEOUT = 300


def live_areas(root: Path) -> List[Path]:
    """
    Return every live maintenance area under ``root/maintenances``, sorted.

    Parameters
    ----------
    root : Path
        Checkout root.

    Returns
    -------
    list of Path
        Folders holding a ``MAINTENANCE.json``, outside any ``history``
        folder (archived areas keep checkers that no longer apply).
    """
    base = root / "maintenances"
    found = []
    for manifest in base.rglob("MAINTENANCE.json"):
        rel = manifest.relative_to(base).parts
        if "history" in rel or "__pycache__" in rel:
            continue
        found.append(manifest.parent)
    return sorted(found, key=lambda p: p.relative_to(base).as_posix())


def area_checker(area: Path) -> Optional[Path]:
    """The area's ``check_trackers.py`` (``_maintenance/`` first, then ``tools/``)."""
    for rel in ("_maintenance/check_trackers.py", "_maintenance/tools/check_trackers.py"):
        if (area / rel).is_file():
            return area / rel
    return None


def check_all(
    root: Path,
    timeout: float = CHECK_TIMEOUT,
    only: Optional[Sequence[str]] = None,
    jobs: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run every live area's checker; return one row per area.

    Parameters
    ----------
    root : Path
        Checkout root.
    timeout : float, default=CHECK_TIMEOUT
        Seconds per checker; a checker past it fails.
    only : sequence of str or None, default=None
        Area names (as reported) to run; None runs every live area.
    jobs : int or None, default=None
        Checkers that run at the same time; None is one for each processor, at
        most 8. The order of the rows does not depend on it.

    Returns
    -------
    dict
        ``format``, ``areas`` (``area``, ``checker``, ``status`` PASS, FAIL,
        TIMEOUT or MISSING, ``exit``, ``seconds`` and, unless PASS, ``tail``: the last
        lines it printed) and ``failed`` (the area names that did not pass).

    Notes
    -----
    Each checker runs as ``python -B CHECKER`` from the checkout root with
    this interpreter, ``PYTHONDONTWRITEBYTECODE=1`` and no shell, so a run
    leaves no ``__pycache__`` (which some checkers report as a hygiene
    failure). Each one reads the checkout and writes at most temporary files in
    its own folder, so they run side by side.
    """
    wanted = None if only is None else set(only)
    names = {area: area.relative_to(root / "maintenances").as_posix() for area in live_areas(root)}
    chosen = [area for area in names if wanted is None or names[area] in wanted]

    def run(area: Path) -> Dict[str, Any]:
        name, checker = names[area], area_checker(area)
        if checker is None:
            return {"area": name, "checker": None, "status": "MISSING", "exit": None, "seconds": 0.0,
                    "tail": "MAINTENANCE.json without check_trackers.py"}
        row = {"area": name, "checker": checker.relative_to(root).as_posix()}
        start = time.monotonic()
        try:
            done = subprocess.run(  # noqa: S603 - a checker inside the checkout
                [sys.executable, "-B", str(checker)],
                cwd=str(root),
                env=_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            row.update(status="TIMEOUT", exit=None, tail=f"no result within {timeout:g} s")
        else:
            row.update(status="PASS" if done.returncode == 0 else "FAIL", exit=done.returncode)
            if done.returncode:
                lines = done.stdout.decode("utf-8", errors="replace").strip().splitlines()
                row["tail"] = "\n".join(lines[-12:])
        row["seconds"] = round(time.monotonic() - start, 2)
        return row

    with ThreadPoolExecutor(max_workers=jobs or min(8, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(run, chosen))
    return {
        "format": FORMAT,
        "areas": rows,
        "failed": [r["area"] for r in rows if r["status"] != "PASS"],
    }


#: ``origin`` of an area that does not pass, given a base checkout.
ORIGINS = {
    "this change": "passes on the base: this change made it fail; refresh it here "
    "(tools/maint_tools/area_evidence.py refresh {area})",
    "base": "fails on the base too: inherited; fix it on the base branch",
    "new": "not an area on the base",
}


def attribute(result: Dict[str, Any], base: Path, timeout: float = CHECK_TIMEOUT) -> Dict[str, Any]:
    """
    Tell, for each area that does not pass, whether the base fails it too.

    Parameters
    ----------
    result : dict
        :func:`check_all`'s result for the checkout being checked.
    base : Path
        Root of a checkout of the branch the change goes into.
    timeout : float, default=CHECK_TIMEOUT
        Seconds per checker.

    Returns
    -------
    dict
        ``result``, with ``origin`` (an :data:`ORIGINS` key) on each row that
        does not pass and ``base`` (the base root) at the top. Passing rows
        and the ``failed`` list are unchanged.

    Notes
    -----
    Only the failing areas run on the base, so a clean result costs nothing.
    The base's own checkers judge the base: the comparison is "does the
    branch this change goes into fail this area already", not a guess from
    the files the change touched.
    """
    failed = list(result["failed"])
    out = dict(result, base=str(base))
    if not failed:
        return out
    there = {row["area"]: row for row in check_all(base, timeout, only=failed)["areas"]}
    rows = []
    for row in result["areas"]:
        if row["status"] != "PASS":
            other = there.get(row["area"])
            if other is None:
                origin = "new"
            elif other["status"] == "PASS":
                origin = "this change"
            else:
                origin = "base"
            row = dict(row, origin=origin)
        rows.append(row)
    out["areas"] = rows
    return out


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="area_evidence.py",
        description="Refresh a maintenance area's records after its runtime was reviewed.",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    ref = sub.add_parser("refresh", help="update TRACKER.json, EVIDENCE.json and the maintenance log")
    ref.add_argument("area", nargs="?", help="folder path under maintenances/ (e.g. annoy, cexternals/_annoy)")
    ref.add_argument("--stale", action="store_true", help="every live area whose checker does not pass")
    ref.add_argument(
        "--gate",
        nargs=4,
        action="append",
        default=[],
        metavar=("NAME", "STATUS", "LOG", "DETAIL"),
        help="a gate verified in this pass (repeatable); LOG is under the area's evidence/",
    )
    ref.add_argument(
        "--command",
        action="append",
        default=None,
        help="command for the maintenance log (repeatable); default: the ones it records",
    )
    ref.add_argument("--date", default=None, help="ISO date for recorded_on/updated_at (default: today, UTC)")
    ref.add_argument("--repo", default=None, help="checkout root (default: found above this file)")
    ref.add_argument("--json", action="store_true", help="print the report as JSON")
    chk = sub.add_parser("check", help="run every live area's checker (exit 1 when one fails)")
    chk.add_argument("--jobs", type=int, default=None, help="checkers at the same time (default: processors, at most 8)")
    chk.add_argument("--timeout", type=float, default=CHECK_TIMEOUT, help="seconds per checker")
    chk.add_argument(
        "--base",
        default=None,
        help="checkout of the branch the change goes into; reports whether each failure is inherited",
    )
    chk.add_argument("--repo", default=None, help="checkout root (default: found above this file)")
    chk.add_argument("--json", action="store_true", help="print the report as JSON")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; return the exit status."""
    args = _parser().parse_args(argv)
    if args.action == "check":
        try:
            root = _repo_root(Path(args.repo).resolve() if args.repo else Path(__file__).resolve().parent)
        except UsageError as exc:
            sys.stderr.write(f"area_evidence.py: {exc}\n")
            return 2
        if not args.timeout > 0:
            sys.stderr.write("area_evidence.py: --timeout must be positive\n")
            return 2
        if args.jobs is not None and args.jobs < 1:
            sys.stderr.write("area_evidence.py: --jobs must be 1 or more\n")
            return 2
        result = check_all(root, args.timeout, jobs=args.jobs)
        if args.base is not None:
            try:
                base = _repo_root(Path(args.base).resolve())
            except UsageError as exc:
                sys.stderr.write(f"area_evidence.py: --base: {exc}\n")
                return 2
            if base == root:
                sys.stderr.write("area_evidence.py: --base is the checkout being checked\n")
                return 2
            result = attribute(result, base, args.timeout)
        if args.json:
            sys.stdout.write(json.dumps(result, indent=2) + "\n")
        else:
            for row in result["areas"]:
                sys.stdout.write(f"{row['status']:8} {row['area']}\n")
                if row["status"] != "PASS":
                    for line in str(row["tail"]).splitlines():
                        sys.stdout.write(f"         {line}\n")
                    if "origin" in row:
                        why = ORIGINS[row["origin"]].format(area=row["area"])
                        sys.stdout.write(f"         origin: {row['origin']} ({why})\n")
            sys.stdout.write(
                f"{len(result['areas'])} areas, {len(result['failed'])} not passing\n"
            )
        return 1 if result["failed"] else 0
    try:
        root = _repo_root(Path(args.repo).resolve() if args.repo else Path(__file__).resolve().parent)
        if args.stale == bool(args.area) or (args.stale and (args.gate or args.command)):
            raise UsageError("refresh needs one AREA, or --stale without --gate and --command")
        if args.stale:
            whole = refresh_stale(root, args.date)
            reports = whole["areas"]
        else:
            whole = refresh(args.area, root, args.gate, args.command, args.date)
            reports = [whole]
    except (UsageError, ValueError) as exc:
        sys.stderr.write(f"area_evidence.py: {exc}\n")
        return 2
    except CheckerError as exc:
        sys.stderr.write(f"area_evidence.py: the area's checker refused or failed: {exc}\n")
        return 2
    if args.json:
        sys.stdout.write(json.dumps(whole, indent=2) + "\n")
    else:
        for report in reports:
            if "refused" in report:
                sys.stdout.write(f"{report['area']}: refused: {report['refused']}\n")
                continue
            sys.stdout.write(
                f"{report['area']}: maintenance={report['maintenance_status']} "
                f"release={report['release_status']}\n"
            )
            for lane, problems in report["errors"].items():
                for problem in problems:
                    sys.stdout.write(f"  {lane}: {problem}\n")
        if not reports:
            sys.stdout.write("no area is stale\n")
    return 0 if all(report.get("maintenance_status") == "PASS" for report in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
