# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_publication_drift_cli.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

r"""List what changed in the catalog since a draft was generated.

A publication request names the catalog revision its draft was generated
against (``base_revision``). The planner plans against the current catalog and
records whether it moved (``review.stale_base``), but a revision is a hash, so
it cannot say *what* moved. This command finds the commit whose content had
that revision and lists the records and sections changed since, for the
reviewer of the publication pull request.

Notes
-----
**User note** -- Run it from a checkout with git history::

    python -m <package>._sphinx_ai_learn._publication_drift_cli \\
        --prefix docs/source/learn-ai --base-revision tree-0123456789abcdef \\
        --markdown

With ``--markdown`` it prints a short section for a pull request body; with
``--json`` the ``learn.publication-drift.v1`` document. When the revision is not
found in the commits searched (``--max-commits``), it says so: the reviewer
then compares the draft with the current catalog alone.

**Developer note** -- Revisions of past commits come from git objects only
(``git ls-tree`` and ``git cat-file --batch``), never a checkout, through
:func:`._materialize.content_revision`, which shares the loader's parsing and
hashing. Only commits that touch the content prefix are examined: the content
of any other commit equals that of its nearest such ancestor. git runs with an
argument list (no shell), and every path printed is relative to the prefix.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import PurePosixPath

from ._materialize import _is_feedback, _parse_json_bytes, content_revision
from ._schema import LearnValidationError

DRIFT_CONTRACT = "learn.publication-drift.v1"
#: Commits touching the content prefix examined by default, newest first.
DEFAULT_MAX_COMMITS = 200
_REVISION = re.compile(r"tree-[0-9a-f]{16}")
_PREFIX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,239}")
_STATUS = {"A": "added", "M": "changed", "D": "deleted"}


class DriftError(RuntimeError):
    """git failed, or an argument is unsafe."""


def _git(repo, *args, data=None):
    git = shutil.which("git")
    if git is None:
        raise DriftError("git is not installed")
    proc = subprocess.run(  # noqa: S603 - argv from fixed strings and validated values
        [git, "-C", str(repo), *args],
        input=data,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()
        raise DriftError(f"git {args[0]} failed: {detail}")
    return proc.stdout


def _check_prefix(prefix):
    if (
        not _PREFIX.fullmatch(prefix)
        or ".." in prefix.split("/")
        or prefix.endswith("/")
    ):
        raise DriftError(f"--prefix: expected a relative folder, got {prefix!r}")
    return prefix


def files_at(repo, commit, prefix):
    """
    Return the JSON files under ``prefix`` at ``commit``, read from git objects.

    Parameters
    ----------
    repo : path-like
        A git working tree or bare repository.
    commit : str
        A commit-ish.
    prefix : str
        Content root relative to the repository.

    Returns
    -------
    dict of str to bytes
        Path relative to ``prefix`` -> blob bytes.
    """
    listing = _git(repo, "ls-tree", "-r", "-z", commit, "--", prefix + "/")
    blobs = []
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        meta, _, path = entry.partition(b"\t")
        _mode, kind, sha = meta.split()
        name = path.decode("utf-8")
        if kind == b"blob" and name.endswith(".json"):
            blobs.append((name[len(prefix) + 1 :], sha.decode()))
    if not blobs:
        return {}
    out = _git(
        repo, "cat-file", "--batch", data="".join(s + "\n" for _, s in blobs).encode()
    )
    files, pos = {}, 0
    for rel, _sha in blobs:
        header_end = out.index(b"\n", pos)
        size = int(out[pos:header_end].split()[2])
        start = header_end + 1
        files[rel] = out[start : start + size]
        pos = start + size + 1
    return files


def find_base_commit(repo, prefix, base_revision, *, max_commits=DEFAULT_MAX_COMMITS):
    """
    Return the newest commit whose content has ``base_revision``.

    Parameters
    ----------
    repo : path-like
        Git checkout.
    prefix : str
        Content root relative to the repository.
    base_revision : str
        ``tree-`` and 16 hex digits.
    max_commits : int, optional
        How many commits touching ``prefix`` to examine, newest first.

    Returns
    -------
    tuple
        ``(commit or None, commits examined)``.
    """
    commits = (
        _git(
            repo,
            "rev-list",
            f"--max-count={int(max_commits)}",
            "HEAD",
            "--",
            prefix + "/",
        )
        .decode()
        .split()
    )
    for count, commit in enumerate(commits, 1):
        if _revision_or_none(files_at(repo, commit, prefix)) == base_revision:
            return commit, count
    return None, len(commits)


def _revision_or_none(files):
    """Return the files' revision, or None: broken JSON produced no draft."""
    try:
        return content_revision(files)
    except LearnValidationError:
        return None


def _describe(raw):
    """
    Return ``(subject_id, section_id, is_feedback)`` for one canonical file.

    A record wrapper names its subject; a section names its record and
    itself; anything else (pages, prompts, broken JSON) names neither.
    """
    try:
        data = _parse_json_bytes(raw, "file")
    except LearnValidationError:
        return None, None, False
    if not isinstance(data, dict):
        return None, None, False
    record, section = data.get("record"), data.get("section")
    if isinstance(record, dict) and isinstance(record.get("id"), str):
        return record["id"], None, False
    if isinstance(data.get("record_id"), str) and isinstance(section, dict):
        return data["record_id"], section.get("id"), False
    return None, None, _is_feedback(data)


def drift(repo, prefix, base_revision, *, max_commits=DEFAULT_MAX_COMMITS):
    """
    Describe the catalog changes since ``base_revision`` (``learn.publication-drift.v1``).

    Parameters
    ----------
    repo : path-like
        Git checkout whose ``HEAD`` is the current catalog.
    prefix : str
        Content root relative to the repository.
    base_revision : str
        The draft's revision.
    max_commits : int, optional
        Search depth, see :func:`find_base_commit`.

    Returns
    -------
    dict
        ``found``, ``base_commit``, ``commits_searched``, ``current_revision``,
        ``changes`` (path, status, subject_id, section_id; feedback sidecars
        excluded, like the revision) and ``subjects``.

    Raises
    ------
    DriftError
        On an unsafe argument or a git failure.
    """
    prefix = _check_prefix(prefix)
    if not _REVISION.fullmatch(base_revision or ""):
        raise DriftError("--base-revision: expected tree- and 16 hex digits")
    current = files_at(repo, "HEAD", prefix)
    doc = {
        "contract": DRIFT_CONTRACT,
        "base_revision": base_revision,
        "current_revision": content_revision(current),
        "found": False,
        "base_commit": None,
        "commits_searched": 0,
        "changes": [],
        "subjects": [],
    }
    if doc["current_revision"] == base_revision:
        doc.update(
            found=True, base_commit=_git(repo, "rev-parse", "HEAD").decode().strip()
        )
        return doc
    commit, searched = find_base_commit(
        repo, prefix, base_revision, max_commits=max_commits
    )
    doc["commits_searched"] = searched
    if commit is None:
        return doc
    base = files_at(repo, commit, prefix)
    changes = []
    for rel in sorted(set(base) | set(current)):
        if any(part.startswith(".") for part in PurePosixPath(rel).parts):
            continue
        before, after = base.get(rel), current.get(rel)
        if before == after:
            continue
        status = "A" if before is None else "D" if after is None else "M"
        subject, section, feedback = _describe(after if after is not None else before)
        if feedback:
            continue
        changes.append(
            {
                "path": rel,
                "status": _STATUS[status],
                "subject_id": subject,
                "section_id": section,
            }
        )
    doc.update(
        found=True,
        base_commit=commit,
        changes=changes,
        subjects=sorted({c["subject_id"] for c in changes if c["subject_id"]}),
    )
    return doc


def markdown(doc, *, limit=30):
    """Return a pull-request section describing ``doc`` in plain words."""
    lines = ["### Catalog changes since this draft was generated", ""]
    if doc["current_revision"] == doc["base_revision"]:
        lines.append(f"None: the catalog is still at `{doc['base_revision']}`.")
        return "\n".join(lines) + "\n"
    if not doc["found"]:
        lines.append(
            f"The draft's revision `{doc['base_revision']}` was not found in the last "
            f"{doc['commits_searched']} content commits, so what changed is unknown. "
            "Review the draft against the current catalog."
        )
        return "\n".join(lines) + "\n"
    lines.append(
        f"Generated against `{doc['base_revision']}` (commit `{doc['base_commit'][:12]}`); "
        f"now `{doc['current_revision']}`. The planner applied the draft to the current "
        "catalog; check that these changes do not contradict it."
    )
    lines.append("")
    by_subject = {}
    for change in doc["changes"]:
        key = change["subject_id"] or "(not a record)"
        by_subject.setdefault(key, []).append(change)
    for count, (subject, rows) in enumerate(sorted(by_subject.items())):
        if count == limit:
            lines.append(f"- … and {len(by_subject) - limit} more")
            break
        parts = sorted(
            {
                f"{r['section_id'] or ('record' if r['subject_id'] else r['path'])} "
                f"({r['status']})"
                for r in rows
            }
        )
        lines.append(f"- `{subject}`: " + ", ".join(parts))
    return "\n".join(lines) + "\n"


def main(argv=None):
    """Run the command line; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=".", help="git checkout (default: .)")
    parser.add_argument(
        "--prefix", required=True, help="content root, e.g. docs/learn-ai"
    )
    parser.add_argument(
        "--base-revision", required=True, help="the draft's tree- revision"
    )
    parser.add_argument("--max-commits", type=int, default=DEFAULT_MAX_COMMITS)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print the drift document")
    output.add_argument(
        "--markdown", action="store_true", help="print a PR body section"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.max_commits <= 5000:  # noqa: PLR2004
        parser.error("--max-commits: expected 1-5000")
    try:
        doc = drift(
            args.repo, args.prefix, args.base_revision, max_commits=args.max_commits
        )
    except DriftError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    if args.markdown:
        sys.stdout.write(markdown(doc))
    else:
        indent = 2 if args.json else None
        sys.stdout.write(json.dumps(doc, indent=indent, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
