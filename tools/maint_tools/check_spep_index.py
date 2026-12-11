#!/usr/bin/env python
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Check the enhancement-proposal (SPEP) index against the proposals.

``docs/source/devel/SPEP/index.rst`` lists each proposal under a toctree
whose caption is a status; each proposal states its own status in a
``:Status:`` field. This check fails when they disagree, so a proposal cannot
be listed twice, under the wrong status, or not at all.

Usage
-----
``python tools/maint_tools/check_spep_index.py [--spep-dir DIR] [--json]``

Exit status: 0 when the index agrees with every proposal, 1 with each problem
listed, 2 when the folder or its index is missing.

Checks
------
* every ``spepNNN/proposal.rst`` is listed exactly once;
* it is listed under the caption equal to its ``:Status:``;
* its status is one of :data:`STATUSES` (the template's phases, plus
  ``Accepted``, which SPEP000 uses);
* every listed entry exists;
* the folder number, the title (``SPEPNNN: ...``) and the reference label
  (``.. _spep_NNN:``) agree.

Notes
-----
User notes: when a proposal's status changes, change its ``:Status:`` field
and move its line in the index to the matching caption, in the same pull
request; a caption is added the first time a status is used.

Developer notes: a stand-alone helper (Rule 173): standard library only,
nothing of scikit-plots is imported. The index is read as text, not with
docutils: only ``.. toctree::`` blocks, their ``:caption:`` option and their
indented entries matter. Real case: the index listed SPEP000 under four
statuses at once (issue #38).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "docs" / "source" / "devel" / "SPEP"
#: Statuses a proposal may have: the template's phases, and SPEP000's.
STATUSES = ("Discussion", "Progress", "Completed", "Superseded", "Rejected", "Accepted")

_FOLDER = re.compile(r"^spep(\d{3})$")
_STATUS = re.compile(r"^:Status:\s*(\S.*?)\s*$", re.MULTILINE)
_TITLE = re.compile(r"^SPEP(\d{3}):", re.MULTILINE)
_LABEL = re.compile(r"^\.\. _spep_(\d{3}):\s*$", re.MULTILINE)


def toctrees(index_text: str) -> List[Tuple[Optional[str], List[str]]]:
    """
    Return each toctree of an index as ``(caption, entries)``.

    Parameters
    ----------
    index_text : str
        Text of ``index.rst``.

    Returns
    -------
    list of tuple
        In order; ``caption`` is None for a toctree without one. Entries are
        document names as written (``spep001/proposal``).
    """
    result: List[Tuple[Optional[str], List[str]]] = []
    lines = index_text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() != ".. toctree::":
            i += 1
            continue
        caption: Optional[str] = None
        entries: List[str] = []
        i += 1
        while i < len(lines) and (not lines[i].strip() or lines[i][:1] in (" ", "\t")):
            text = lines[i].strip()
            if text.startswith(":caption:"):
                caption = text[len(":caption:"):].strip()
            elif text and not text.startswith(":"):
                entries.append(text)
            i += 1
        result.append((caption, entries))
    return result


def check(spep_dir: Path) -> Dict[str, object]:
    """
    Compare the index with the proposals.

    Parameters
    ----------
    spep_dir : pathlib.Path
        The SPEP folder (holds ``index.rst`` and ``spepNNN/proposal.rst``).

    Returns
    -------
    dict
        ``proposals`` (``{folder: status}``) and ``problems`` (list of str).

    Raises
    ------
    FileNotFoundError
        The folder or its ``index.rst`` does not exist.
    """
    index = spep_dir / "index.rst"
    if not index.is_file():
        raise FileNotFoundError(f"{index} does not exist")
    problems: List[str] = []
    proposals: Dict[str, Optional[str]] = {}
    for folder in sorted(p for p in spep_dir.iterdir() if p.is_dir() and _FOLDER.match(p.name)):
        number = _FOLDER.match(folder.name).group(1)
        doc = folder / "proposal.rst"
        if not doc.is_file():
            problems.append(f"{folder.name}: no proposal.rst")
            continue
        text = doc.read_text(encoding="utf-8")
        status_match = _STATUS.search(text)
        status = status_match.group(1) if status_match else None
        proposals[folder.name] = status
        if status is None:
            problems.append(f"{folder.name}: no :Status: field")
        elif status not in STATUSES:
            problems.append(f"{folder.name}: status {status!r} is not one of {', '.join(STATUSES)}")
        title = _TITLE.search(text)
        if not title or title.group(1) != number:
            problems.append(f"{folder.name}: the title must start with 'SPEP{number}:'")
        label = _LABEL.search(text)
        if not label or label.group(1) != number:
            problems.append(f"{folder.name}: the reference label must be '.. _spep_{number}:'")

    listed: Dict[str, List[Optional[str]]] = {}
    for caption, entries in toctrees(index.read_text(encoding="utf-8")):
        for entry in entries:
            name = entry.split("/")[0]
            if not _FOLDER.match(name):
                continue
            listed.setdefault(name, []).append(caption)
            if not (spep_dir / (entry + ".rst")).is_file():
                problems.append(f"index.rst lists {entry}, which does not exist")
    for name, status in proposals.items():
        captions = listed.get(name, [])
        if not captions:
            problems.append(f"{name} (status {status}) is not listed in index.rst")
        elif len(captions) > 1:
            problems.append(f"{name} is listed {len(captions)} times (captions: {', '.join(map(str, captions))})")
        elif status is not None and captions[0] != status:
            problems.append(f"{name} has status {status!r} but is listed under caption {captions[0]!r}")
    return {"proposals": proposals, "problems": problems}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--spep-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    try:
        report = check(args.spep_dir)
    except FileNotFoundError as exc:
        print(f"check_spep_index.py: error: {exc}", file=sys.stderr)  # noqa: T201
        return 2
    if args.json:
        print(json.dumps(report, indent=2))  # noqa: T201
    else:
        for problem in report["problems"]:
            print(problem)  # noqa: T201
        state = "FAIL" if report["problems"] else "PASS"
        print(f"SPEP index: {state} ({len(report['proposals'])} proposals)")  # noqa: T201
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
