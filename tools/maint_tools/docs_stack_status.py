#!/usr/bin/env python3
"""
Report which scikit-plots commit each part of the docs stack runs.

Why this exists
---------------
Five places run the Sphinx extensions and the AI proxy together, and they
must move to a new scikit-plots commit together (a coordinated cutover):

========================  ==========================================  =========================================
target                    where it records its scikit-plots commit    updated by
========================  ==========================================  =========================================
scikit-plots              the reference itself (``main`` by default)  a merged pull request
learn                     ``docs/source/scikitplot/_externals/        ``vendor-update`` (one click)
                          _sphinx_ext/vendor.lock.json``
sphinx-ai-learn-template  ``sphinx-ext.lock.json``                    ``Vendor upstream`` (one click, weekly)
HF Space scikit-plots/ai  the newest ``Deploy scikit-plots@...``      ``CD HF Space proxy`` (one click)
                          commit on the Space
main documentation        the newest ``Pushing the docs to dev/ ...   the CircleCI pipeline, started by hand
(scikit-plots.github.io)  commit ...`` message of its repository      with ``run_docs_build`` = true
========================  ==========================================  =========================================

This tool reads those records (public, no credential), compares each
commit with the reference through the GitHub compare API, and prints a table:
``identical``, ``up to date`` (older, but nothing it copies changed since),
``behind by N``, ``ahead by N``, ``diverged`` or ``unknown``.

A target that is behind is still **current** when none of the commits it
misses touches the folder it copies (:data:`WATCHED`): re-vendoring would
give the same tree, so the vendor workflows rightly propose nothing and the
lock keeps naming the older commit. Only a change inside that folder makes a
target stale.

Usage
-----
::

    python tools/maint_tools/docs_stack_status.py                # main
    python tools/maint_tools/docs_stack_status.py --commit SHA   # one commit
    python tools/maint_tools/docs_stack_status.py --json
    python tools/maint_tools/docs_stack_status.py --commit SHA --require-aligned

``--require-aligned`` exits 1 unless learn and the template are current
for the reference (``--targets`` changes the set); a target whose state
cannot be read counts as not current, so a deploy gate fails closed.
``--summary FILE`` appends the table as Markdown (``$GITHUB_STEP_SUMMARY``).
``--github-output FILE`` appends what ``ci_docs_stack.yml`` does next (see
:func:`next_jobs`); ``--update-space`` allows it to update the Space.

Notes
-----
**User note** -- A Space deployed by hand (not by the deploy workflow) has no
``Deploy scikit-plots@...`` commit, so it reads ``unknown`` until the next
workflow deploy.

**Developer note** -- Every network read goes through one function, given
to :func:`report` as ``fetch``, so the tests run with recorded answers and no
network. ``GITHUB_TOKEN``, when set, is sent to ``api.github.com`` only and
never to Hugging Face. Remote values are validated (40 hexadecimal digits)
before they are used in a URL.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

#: The repository every target is compared with.
UPSTREAM = "scikit-plots/scikit-plots"
#: The Hugging Face Space that runs the AI proxy.
SPACE = "scikit-plots/ai"

LEARN_LOCK = (
    "https://raw.githubusercontent.com/scikit-plots/learn/main/"
    "docs/source/scikitplot/_externals/_sphinx_ext/vendor.lock.json"
)
TEMPLATE_LOCK = (
    "https://raw.githubusercontent.com/scikit-plots/sphinx-ai-learn-template/main/"
    "sphinx-ext.lock.json"
)
SPACE_COMMITS = f"https://huggingface.co/api/spaces/{SPACE}/commits/main"
SPACE_RUNTIME = f"https://huggingface.co/api/spaces/{SPACE}/runtime"
GITHUB_API = "https://api.github.com"
#: Newest first; ``dev`` is the folder that is built from ``main``.
DOCS_COMMITS = f"{GITHUB_API}/repos/scikit-plots/scikit-plots.github.io/commits?path=dev&per_page=10"
DOCS_PIPELINE = "https://app.circleci.com/pipelines/github/scikit-plots/scikit-plots?branch=main"

#: What each target copies from upstream; changes elsewhere never stale it. The
#: documentation has more sources, but these decide how its pages work.
WATCHED: Dict[str, Tuple[str, ...]] = {
    "learn": ("scikitplot/_externals/_sphinx_ext/",),
    "template": ("scikitplot/_externals/_sphinx_ext/",),
    "space": ("scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/",),
    "docs": ("scikitplot/_externals/_sphinx_ext/", "docs/source/conf.py"),
}
#: The compare API lists at most this many files; a full page is never
#: taken as proof that the watched folder is untouched.
COMPARE_FILE_LIMIT = 300

#: Targets in report order. ``--require-aligned`` checks DEFAULT_REQUIRED.
TARGETS: Tuple[str, ...] = ("learn", "template", "space", "docs")
DEFAULT_REQUIRED: Tuple[str, ...] = ("learn", "template")

#: Largest accepted reply, in bytes; every answer here is a few kilobytes.
MAX_BYTES = 2 * 1024 * 1024
TIMEOUT = 20

_SHA_RE = re.compile(r"[0-9a-f]{40}\Z")
_DEPLOY_TITLE_RE = re.compile(r"Deploy scikit-plots@([0-9a-f]{7,40})\b")
_DEPLOY_MESSAGE_RE = re.compile(r"scikit-plots commit ([0-9a-f]{40})\b")
_DOCS_MESSAGE_RE = re.compile(r"Pushing the docs to dev/ for branch: main, commit ([0-9a-f]{40})\b")
_REF_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}\Z")

Fetch = Callable[[str], Any]


class StatusError(RuntimeError):
    """A record could not be read or was not what it should be."""


def _headers(url: str, token: Optional[str]) -> Dict[str, str]:
    """
    Return the request headers for *url*.

    Parameters
    ----------
    url : str
        The address about to be read.
    token : str or None
        A GitHub token, sent only to ``api.github.com``.

    Returns
    -------
    dict
    """
    headers = {
        "Accept": "application/json",
        "User-Agent": "scikit-plots-docs-stack-status",
    }
    if token and urlsplit(url).hostname == "api.github.com":
        headers["Authorization"] = f"Bearer {token}"
        headers["X-GitHub-Api-Version"] = "2022-11-28"
    return headers


def fetch_json(url: str, token: Optional[str] = None) -> Any:
    """
    Read one JSON document over HTTPS.

    Parameters
    ----------
    url : str
        An ``https://`` address.
    token : str, optional
        GitHub token, see :func:`_headers`.

    Returns
    -------
    object
        The decoded JSON.

    Raises
    ------
    StatusError
        On a non-HTTPS address, an HTTP or network error, a reply larger than
        :data:`MAX_BYTES`, or invalid JSON.
    """
    if urlsplit(url).scheme != "https":
        raise StatusError(f"refusing a non-HTTPS address: {url}")
    request = urllib.request.Request(url, headers=_headers(url, token))
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:  # noqa: S310
            raw = reply.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise StatusError(f"{url}: HTTP {exc.code}") from None
    except (urllib.error.URLError, OSError) as exc:
        raise StatusError(f"{url}: {exc}") from None
    if len(raw) > MAX_BYTES:
        raise StatusError(f"{url}: reply larger than {MAX_BYTES} bytes")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise StatusError(f"{url}: not JSON") from None


def _sha(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _SHA_RE.fullmatch(value):
        raise StatusError(f"{where}: not a full commit id")
    return value


def learn_commit(fetch: Fetch) -> Tuple[str, str]:
    """
    Return the commit learn's vendored copy pins, and a detail line.

    Parameters
    ----------
    fetch : callable
        ``fetch(url) -> JSON``.

    Returns
    -------
    tuple of (str, str)
    """
    lock = fetch(LEARN_LOCK)
    if not isinstance(lock, dict):
        raise StatusError("learn vendor.lock.json: not an object")
    return _sha(lock.get("commit_hash"), "learn vendor.lock.json commit_hash"), (
        f"tree {str(lock.get('tree_hash', ''))[:12]}"
    )


def template_commit(fetch: Fetch) -> Tuple[str, str]:
    """
    Return the commit the template's vendored stack pins, and a detail line.

    Parameters
    ----------
    fetch : callable
        ``fetch(url) -> JSON``.

    Returns
    -------
    tuple of (str, str)
    """
    lock = fetch(TEMPLATE_LOCK)
    source = lock.get("source") if isinstance(lock, dict) else None
    if not isinstance(source, dict):
        raise StatusError("template sphinx-ext.lock.json: no source")
    return _sha(source.get("commit"), "template sphinx-ext.lock.json source.commit"), (
        f"ref {source.get('ref', '?')}"
    )


def space_commit(fetch: Fetch) -> Tuple[str, str]:
    """
    Return the scikit-plots commit the Space was last deployed from.

    Parameters
    ----------
    fetch : callable
        ``fetch(url) -> JSON``.

    Returns
    -------
    tuple of (str, str)
        The full commit, and a detail line with the Space's runtime stage
        and whether newer, non-workflow commits sit on top of the deploy.

    Raises
    ------
    StatusError
        When no commit on the Space's first page records a deploy.
    """
    commits = fetch(SPACE_COMMITS)
    if not isinstance(commits, list):
        raise StatusError("Space commits: not a list")
    for position, item in enumerate(commits):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "")
        if not _DEPLOY_TITLE_RE.search(title):
            continue
        found = _DEPLOY_MESSAGE_RE.search(str(item.get("message") or ""))
        if not found:
            raise StatusError("Space deploy commit: no full scikit-plots commit in its message")
        detail = []
        try:
            runtime = fetch(SPACE_RUNTIME)
            if isinstance(runtime, dict) and isinstance(runtime.get("stage"), str):
                detail.append(f"stage {runtime['stage']}")
        except StatusError:
            detail.append("stage unknown")
        if position:
            detail.append(f"{position} later commit(s) not from the deploy workflow")
        return found.group(1), ", ".join(detail)
    raise StatusError("no 'Deploy scikit-plots@...' commit on the Space (deployed by hand?)")


def docs_commit(fetch: Fetch) -> Tuple[str, str]:
    """
    Return the commit the published main documentation was built from.

    Parameters
    ----------
    fetch : callable
        ``fetch(url) -> JSON``.

    Returns
    -------
    tuple of (str, str)
        The full commit, and a detail line with the day it was published.

    Raises
    ------
    StatusError
        When none of the newest commits records a build of ``main``.
    """
    commits = fetch(DOCS_COMMITS)
    if not isinstance(commits, list):
        raise StatusError("main documentation commits: not a list")
    for item in commits:
        commit = item.get("commit") if isinstance(item, dict) else None
        if not isinstance(commit, dict):
            continue
        found = _DOCS_MESSAGE_RE.search(str(commit.get("message") or ""))
        if found:
            day = re.match(r"\d{4}-\d\d-\d\d", str((commit.get("committer") or {}).get("date") or ""))
            return found.group(1), f"published {day.group() if day else '?'}"
    raise StatusError("no build of main among the newest commits of the main documentation")


def relation(
    fetch: Fetch, commit: str, reference: str, watched: Tuple[str, ...]
) -> Tuple[str, bool]:
    """
    Describe *commit* relative to *reference*, and whether it is current.

    Parameters
    ----------
    fetch : callable
        ``fetch(url) -> JSON``.
    commit, reference : str
        Full commit ids: what the target runs, and what it should run.
    watched : tuple of str
        What the target copies from upstream; a folder ends with ``/``.

    Returns
    -------
    tuple of (str, bool)
        The relation (``identical``, ``up to date (...)``, ``behind by N``,
        ``ahead by N`` or ``diverged (behind N, ahead M)``) and whether the
        target is current: identical, or up to date because none of the
        commits it misses changes *watched*.
    """
    if commit == reference:
        return "identical", True
    # commit...reference: what reference has that commit lacks.
    data = fetch(f"{GITHUB_API}/repos/{UPSTREAM}/compare/{commit}...{reference}")
    if not isinstance(data, dict):
        raise StatusError("compare: not an object")
    status = data.get("status")
    ahead, behind = data.get("ahead_by"), data.get("behind_by")
    if status == "identical":
        return "identical", True
    if status == "ahead" and isinstance(ahead, int):
        files = data.get("files")
        if not isinstance(files, list):
            raise StatusError("compare: no file list")
        names = [f.get("filename", "") for f in files if isinstance(f, dict)]
        touched = any(str(name).startswith(watched) for name in names)
        if touched or len(files) >= COMPARE_FILE_LIMIT:
            return f"behind by {ahead}", False
        return f"up to date (nothing it copies changed in the {ahead} commit(s) since)", True
    if status == "behind" and isinstance(behind, int):
        return f"ahead by {behind}", False
    if status == "diverged" and isinstance(ahead, int) and isinstance(behind, int):
        return f"diverged (behind {ahead}, ahead {behind})", False
    raise StatusError(f"compare: unexpected status {status!r}")


def resolve_reference(fetch: Fetch, ref: str) -> str:
    """
    Return the full commit id of an upstream branch, tag or commit.

    Parameters
    ----------
    fetch : callable
        ``fetch(url) -> JSON``.
    ref : str
        A branch, tag or (abbreviated) commit.

    Returns
    -------
    str
    """
    if _SHA_RE.fullmatch(ref):
        return ref
    if not _REF_RE.fullmatch(ref) or ".." in ref:
        raise StatusError(f"not a git name: {ref!r}")
    data = fetch(f"{GITHUB_API}/repos/{UPSTREAM}/commits/{ref}")
    return _sha(data.get("sha") if isinstance(data, dict) else None, f"{UPSTREAM}@{ref}")


_READERS: Dict[str, Callable[[Fetch], Tuple[str, str]]] = {
    "learn": learn_commit,
    "template": template_commit,
    "space": space_commit,
    "docs": docs_commit,
}
_LINKS = {
    "learn": "https://github.com/scikit-plots/learn",
    "template": "https://github.com/scikit-plots/sphinx-ai-learn-template",
    "space": f"https://huggingface.co/spaces/{SPACE}",
    "docs": "https://scikit-plots.github.io/dev/",
}


#: The one-click workflow that updates each downstream repository.
_UPDATE = {
    "learn": f"{_LINKS['learn']}/actions/workflows/vendor-update.yml",
    "template": f"{_LINKS['template']}/actions/workflows/vendor-upstream.yml",
}


def report(fetch: Fetch, reference: str) -> Dict[str, Any]:
    """
    Read every target and compare it with *reference*.

    Parameters
    ----------
    fetch : callable
        ``fetch(url) -> JSON``.
    reference : str
        Full upstream commit id.

    Returns
    -------
    dict
        ``{"reference": str, "targets": [{"name", "commit", "relation",
        "aligned", "detail", "link"}]}``; ``aligned`` is true for a
        current target (see :func:`relation`); ``commit`` is None and
        ``relation`` ``unknown`` when a record cannot be read.
    """
    rows: List[Dict[str, Any]] = []
    for name in TARGETS:
        row: Dict[str, Any] = {"name": name, "link": _LINKS[name]}
        try:
            commit, detail = _READERS[name](fetch)
            text, current = relation(fetch, commit, reference, WATCHED[name])
            row.update(commit=commit, detail=detail, relation=text, aligned=current)
        except StatusError as exc:
            row.update(commit=None, detail=str(exc), relation="unknown", aligned=False)
        rows.append(row)
    return {"reference": reference, "targets": rows}


def next_jobs(data: Dict[str, Any], update_space: bool = False) -> Dict[str, str]:
    """
    Decide which jobs of ``ci_docs_stack.yml`` have something to do.

    Parameters
    ----------
    data : dict
        A :func:`report` result.
    update_space : bool, optional
        Whether the person who started the run allows it to update the Space.

    Returns
    -------
    dict
        ``propose``: the sites that are not current, separated by a space;
        empty when both are. ``update_space``: ``true`` or ``false``.

    Notes
    -----
    **User note** -- The Space is updated only when learn and the template are
    current and the Space is known to be behind. A Space that cannot be read,
    or that runs a commit this run does not have, is left alone: an older
    run started again must not take the Space back.

    **Developer note** -- A site that cannot be read counts as not current: it
    is asked to update, which at most opens a pull request there, and the
    Space waits.
    """
    rows = {row["name"]: row for row in data["targets"]}
    sites = [name for name in DEFAULT_REQUIRED if not rows[name]["aligned"]]
    update = update_space and not sites and rows["space"]["relation"].startswith("behind by ")
    return {"propose": " ".join(sites), "update_space": "true" if update else "false"}


def next_steps(data: Dict[str, Any], update_space: bool = False) -> List[str]:
    """
    Say what brings every target to the reference, in the order it must happen.

    Parameters
    ----------
    data : dict
        A :func:`report` result.
    update_space : bool, optional
        As for :func:`next_jobs`.

    Returns
    -------
    list of str
        Markdown sentences; empty when every target is current.
    """
    reference = data["reference"]
    rows = {row["name"]: row for row in data["targets"]}
    steps: List[str] = []
    unread = [name for name, row in rows.items() if row["relation"] == "unknown"]
    if unread:
        steps.append(f"Could not read: {', '.join(unread)}. Run `status` again.")
    stale = [n for n in _UPDATE if n in rows and n not in unread and not rows[n]["aligned"]]
    if stale:
        links = " and ".join(f"[{name}]({_UPDATE[name]})" for name in stale)
        steps.append(
            f"Update {links}: **Run workflow** with `ref` = `{reference}`, or run "
            "`propose` here. Merge the pull requests they open."
        )
    space = rows.get("space")
    if space and "space" not in unread and not space["aligned"]:
        if not space["relation"].startswith("behind by "):
            steps.append(
                f"The Space runs a commit that is not older than this one ({space['relation']}). "
                "Only `deploy` replaces it."
            )
        elif next_jobs(data, update_space)["update_space"] == "true":
            steps.append("The Space is behind: this run updates it now.")
        else:
            after = "After those merges, run" if stale else "Run"
            steps.append(f"{after} `deploy` here to update the Space.")
    docs = rows.get("docs")
    if docs and "docs" not in unread and not docs["aligned"]:
        steps.append(
            f"Rebuild the main documentation: [CircleCI]({DOCS_PIPELINE}), **Trigger Pipeline** "
            "on `main` with the parameter `run_docs_build` = `true`. Until then its readers "
            "see the older pages and the older assistant."
        )
    return steps


def markdown(data: Dict[str, Any], update_space: bool = False) -> str:
    """
    Render a report as a Markdown table, with the next steps below it.

    Parameters
    ----------
    data : dict
        A :func:`report` result.
    update_space : bool, optional
        As for :func:`next_jobs`.

    Returns
    -------
    str
    """
    lines = [
        f"### Docs stack against scikit-plots `{data['reference'][:12]}`",
        "",
        "| target | scikit-plots commit | relation | detail |",
        "|---|---|---|---|",
    ]
    for row in data["targets"]:
        commit = f"`{row['commit'][:12]}`" if row["commit"] else "?"
        mark = "OK" if row["aligned"] else ("??" if row["relation"] == "unknown" else "--")
        lines.append(
            f"| [{row['name']}]({row['link']}) | {commit} | {mark} {row['relation']} "
            f"| {row['detail']} |"
        )
    steps = next_steps(data, update_space)
    if steps:
        lines += ["", "**Next**", ""]
        lines += [f"{number}. {step}" for number, step in enumerate(steps, 1)]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None, fetch: Optional[Fetch] = None) -> int:
    """
    Print the docs-stack status.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; defaults to ``sys.argv[1:]``.
    fetch : callable, optional
        ``fetch(url) -> JSON``; defaults to :func:`fetch_json` with
        ``GITHUB_TOKEN`` from the environment.

    Returns
    -------
    int
        0, or 1 when ``--require-aligned`` finds a required target not
        identical to the reference (or unreadable), or the reference cannot
        be resolved.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 2)[1])
    parser.add_argument("--commit", default="main", help="upstream branch, tag or commit (default: main)")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--summary", help="append the Markdown table to this file")
    parser.add_argument("--github-output", help="append the next jobs to this file, as name=value lines")
    parser.add_argument("--update-space", action="store_true",
                        help="this run may update the Space when learn and the template are current")
    parser.add_argument("--require-aligned", action="store_true",
                        help="exit 1 unless the --targets are current for the reference")
    parser.add_argument("--targets", default=",".join(DEFAULT_REQUIRED),
                        help=f"targets --require-aligned checks (default: {','.join(DEFAULT_REQUIRED)})")
    args = parser.parse_args(argv)
    required = [t for t in args.targets.split(",") if t]
    unknown = sorted(set(required) - set(TARGETS))
    if unknown:
        parser.error(f"unknown target(s): {', '.join(unknown)}")

    if fetch is None:
        token = os.environ.get("GITHUB_TOKEN") or None
        fetch = lambda url: fetch_json(url, token)  # noqa: E731
    try:
        reference = resolve_reference(fetch, args.commit)
    except StatusError as exc:
        sys.stderr.write(f"docs_stack_status: {exc}\n")
        return 1
    data = report(fetch, reference)
    table = markdown(data, args.update_space)
    sys.stdout.write(json.dumps(data, indent=2) + "\n" if args.json else table)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as handle:
            handle.write(table)
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as handle:
            handle.writelines(f"{k}={v}\n" for k, v in next_jobs(data, args.update_space).items())
    if args.require_aligned:
        behind = [r for r in data["targets"] if r["name"] in required and not r["aligned"]]
        if behind:
            names = ", ".join(f"{r['name']} ({r['relation']})" for r in behind)
            sys.stderr.write(f"docs_stack_status: not aligned with {reference[:12]}: {names}\n")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
