#!/usr/bin/env python3
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Stop GitHub Actions runs in bulk, so that the ones you wait for start now.

The Actions tab stops one run at a time. This stops all that are waiting or
running, except the ones you keep. ``--keep`` takes one or more, with a comma
or a space between them:

============================  ================================================
``newest`` (default)          the newest commit of ``main`` and of every open
                              pull request
``1312`` or ``#1312``         that pull request
``stop-runs``                 that branch
``1f229740``                  that commit (at least seven digits)
an address of a run           that run
``none``                      nothing
============================  ================================================

Two kinds of runs go on unless you say otherwise (``.github/ci/run_policy.json``):

* tests that send a report to Codecov (``every-run``); ``--codecov`` stops them.
  Those of a pull request that was closed without a merge are always stopped.
* runs that publish or deploy (``publisher``, ``own``); ``--publishing`` stops
  them. On a pull request they only check, and are stopped like any other.

Usage::

    python tools/maint_tools/stop_workflow_runs.py --repo OWNER/NAME --dry-run
    python tools/maint_tools/stop_workflow_runs.py --repo OWNER/NAME --keep 1312 --codecov

The token is read from ``GH_TOKEN`` or ``GITHUB_TOKEN`` and needs
``actions: write``. Standard library only.

Notes
-----
**User note** -- Nothing is deleted: open a stopped run and press "Re-run all
jobs" to start it again. When every runner is busy the workflow has to wait for
one too. The command on your own computer does not:
``GH_TOKEN=$(gh auth token) python tools/maint_tools/stop_workflow_runs.py ...``.

**Developer note** -- A job with ``if: always()`` ignores an ordinary stop and
waits for a runner, so what is still there after ``--patience`` seconds is
stopped with GitHub's *force-cancel*.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_run_policy import load_policy  # noqa: E402
from prune_workflow_runs import API, PAGE_SIZE, _REPO, http_request  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ACTIVE = ("in_progress", "queued", "waiting", "pending", "requested")
_RUN = re.compile(r"/actions/runs/(\d+)")
_COMMIT = re.compile(r"(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}")


class StopError(Exception):
    """A setting is wrong or GitHub refused a request; nothing more is stopped."""


def _pages(request, address, key=None):
    """Yield every item of a list of the API."""
    page = 1
    while True:
        status, body = request("GET", f"{address}{'&' if '?' in address else '?'}per_page={PAGE_SIZE}&page={page}")
        items = body.get(key) if key and isinstance(body, dict) else body
        if status != 200 or not isinstance(items, list):
            raise StopError(f"GitHub answered {status} for {address}: {body!r}")
        yield from items
        if len(items) < PAGE_SIZE:
            return
        page += 1


def active_runs(request, repo):
    """Return every run that waits or works, oldest first, each once."""
    found = {}
    for status in ACTIVE:
        for run in _pages(request, f"{API}/repos/{repo}/actions/runs?status={status}", "workflow_runs"):
            found[run["id"]] = run
    return [found[number] for number in sorted(found)]


def keeper(request, repo, words, branch="main"):
    """
    Return ``keeps(run)``, true for a run that somebody waits for.

    Raises
    ------
    StopError
        For a word that names nothing: a typing mistake must not stop
        the very run that should be kept.
    """
    commits, runs, branches = [], set(), set()

    def get(path, word):
        status, body = request("GET", f"{API}/repos/{repo}/{path}")
        if status != 200:
            raise StopError(f"--keep {word}: GitHub does not know it ({status}); nothing was stopped")
        return body

    for word in words:
        number = _RUN.search(word)
        if word == "none":
            if len(words) > 1:
                raise StopError("--keep none: it does not go together with another word")
        elif word == "newest":
            commits.append(get(f"commits/{branch}", word)["sha"])
            commits += [pull["head"]["sha"] for pull in _pages(request, f"{API}/repos/{repo}/pulls?state=open")]
        elif number:
            runs.add(get(f"actions/runs/{number[1]}", word)["id"])
        elif re.fullmatch(r"#?\d{1,6}", word):
            commits.append(get(f"pulls/{word.lstrip('#')}", word)["head"]["sha"])
        elif _COMMIT.fullmatch(word) or re.fullmatch(r"\d{7,40}", word):
            commits.append(get(f"commits/{word}", word)["sha"])
        elif re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", word) and ".." not in word:
            branches.add(get(f"branches/{word}", word)["name"])
        else:
            raise StopError(f"--keep {word!r} is no pull request, branch, commit or address of a run")
    return lambda run: run["id"] in runs or run["head_sha"] in commits or run.get("head_branch") in branches


def given_up(request, repo):
    """Return the last commits of the newest pull requests that were closed without a merge."""
    status, body = request("GET", f"{API}/repos/{repo}/pulls?state=closed&sort=updated&direction=desc&per_page={PAGE_SIZE}")
    if status != 200 or not isinstance(body, list):
        raise StopError(f"GitHub answered {status} for the closed pull requests")
    merged = {pull["head"]["sha"] for pull in body if pull.get("merged_at")}
    return {pull["head"]["sha"] for pull in body if not pull.get("merged_at")} - merged


def choose(runs, keeps, kinds, abandoned=(), *, codecov=False, publishing=False, itself=0):
    """
    Return ``[(run, reason)]``; an empty reason means that the run is stopped.

    Parameters
    ----------
    runs : list of dict
        Runs of the API.
    keeps : callable
        From :func:`keeper`.
    kinds : callable
        ``kinds(file name)`` returns the kind of a workflow in the run policy.
    abandoned : set of str
        Commits of :func:`given_up`.
    codecov, publishing : bool
        Also stop those two kinds.
    itself : int
        The run that does the stopping.
    """
    rows = []
    for run in runs:
        kind = kinds(Path(str(run.get("path") or "").split("@")[0]).name)
        on_pull = run.get("event") in ("pull_request", "pull_request_target")
        if run["id"] == itself:
            reason = "this run"
        elif keeps(run):
            reason = "you keep it"
        elif kind == "every-run" and not codecov and not (on_pull and run["head_sha"] in abandoned):
            reason = "reports to Codecov"
        elif kind in ("publisher", "own") and not publishing and not on_pull:
            reason = "publishes"
        else:
            reason = ""
        rows.append((run, reason))
    return rows


def stop(request, repo, runs, *, patience=20, sleep=time.sleep):
    """
    Stop runs, by force where an ordinary stop has no effect.

    Returns
    -------
    list of tuple
        ``(run, problem)`` for each that GitHub refused to stop.
    """
    refused = {}
    for run in runs:
        status, body = request("POST", f"{API}/repos/{repo}/actions/runs/{run['id']}/cancel")
        if status not in (202, 409):  # 409: it has just ended, or a stop is on its way
            refused[run["id"]] = f"HTTP {status}: {body!r}"[:200]
    if not runs:
        return []
    sleep(patience)
    left = {run["id"] for run in active_runs(request, repo)}
    for run in runs:
        if run["id"] in left:
            status, body = request("POST", f"{API}/repos/{repo}/actions/runs/{run['id']}/force-cancel")
            if status in (202, 409):
                refused.pop(run["id"], None)
            else:
                refused[run["id"]] = f"HTTP {status}: {body!r}"[:200]
        else:
            refused.pop(run["id"], None)
    return [(run, refused[run["id"]]) for run in runs if run["id"] in refused]


def main(argv=None, request=None, sleep=time.sleep):
    """Run the command line; return 0 (done), 1 (GitHub refused something) or 2 (a setting is wrong)."""
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--keep", default="newest")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--codecov", action="store_true", help="also stop the tests that report to Codecov")
    parser.add_argument("--publishing", action="store_true", help="also stop runs that publish or deploy")
    parser.add_argument("--patience", type=float, default=20, help="seconds before a stop is forced")
    parser.add_argument("--dry-run", action="store_true", help="only list")
    args = parser.parse_args(argv)
    words = [word for word in re.split(r"[\s,]+", args.keep.strip()) if word] or ["newest"]
    try:
        if not _REPO.fullmatch(args.repo):
            raise StopError("--repo must be OWNER/NAME")
        if request is None:
            token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
            if not token:
                raise StopError("set GH_TOKEN or GITHUB_TOKEN")
            request = http_request(token)
        policy = load_policy(ROOT)
        itself = os.environ.get("GITHUB_RUN_ID", "")
        rows = choose(
            active_runs(request, args.repo),
            keeper(request, args.repo, words, args.branch),
            lambda name: policy["workflows"].get(name, {}).get("kind", policy["default"]),
            given_up(request, args.repo),
            codecov=args.codecov, publishing=args.publishing, itself=int(itself) if itself.isdigit() else 0,
        )
        chosen = [run for run, reason in rows if not reason]
        refused = [] if args.dry_run else stop(request, args.repo, chosen, patience=args.patience, sleep=sleep)
    except StopError as exc:
        print(f"stop_workflow_runs: {exc}", file=sys.stderr)
        return 2
    problem = {run["id"]: why for run, why in refused}
    word = "would stop" if args.dry_run else "stopped"
    print(f"{word} {len(chosen) - len(problem)} of {len(rows)} runs; kept: {' '.join(words)}\n")
    print("| Run | Commit | Workflow | |\n|---|---|---|---|")
    for run, reason in rows:
        name = str(run.get("name")).replace("|", "/")
        state = f"goes on: {reason}" if reason else f"refused: {problem[run['id']]}" if run["id"] in problem else word
        print(f"| {run['id']} | {run['head_sha'][:8]} | {name} | {state} |")
    return 1 if problem else 0


if __name__ == "__main__":
    raise SystemExit(main())
