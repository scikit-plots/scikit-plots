#!/usr/bin/env python3
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Stop GitHub Actions runs in bulk, so that the ones you wait for start now.

The Actions tab stops one run at a time. This stops the ones that wait or work:

* without an option, the **old** ones: every run that is not of the newest
  commit of ``main`` or of an open pull request. Tests that report to Codecov
  and runs that publish or deploy go on (``every-run``, ``publisher`` and
  ``own`` in ``.github/ci/run_policy.json``) unless ``--codecov`` or
  ``--publishing`` is given. A pull request that was closed without a merge
  needs no report: its tests are always old.
* with ``--all``, **every** one, whatever it does.

Both take two lists of pull requests (``1312``), branches, commits and addresses
of runs, with a comma or a space between them: ``--keep`` names what goes on,
``--only`` what may be stopped. ``--workflow`` limits it to one workflow.

Usage::

    python tools/maint_tools/stop_workflow_runs.py --repo OWNER/NAME --dry-run
    python tools/maint_tools/stop_workflow_runs.py --repo OWNER/NAME --all
    python tools/maint_tools/stop_workflow_runs.py --repo OWNER/NAME --all --keep 1312
    python tools/maint_tools/stop_workflow_runs.py --repo OWNER/NAME --all --only 1290,1291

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
import importlib.util
import os
import sys
import time
from pathlib import Path


def _neighbour(name):
    """Load a helper of this folder from its file, so that ``python -I`` finds it too."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


load_policy = _neighbour("ci_run_policy").load_policy
_prune = _neighbour("prune_workflow_runs")
API, PAGE_SIZE, PruneError = _prune.API, _prune.PAGE_SIZE, _prune.PruneError
http_request, matcher = _prune.http_request, _prune.matcher

ROOT = Path(__file__).resolve().parents[2]
ACTIVE = ("in_progress", "queued", "waiting", "pending", "requested")


def _pages(request, address, key=None):
    """Yield every item of a list of the API."""
    page = 1
    while True:
        status, body = request("GET", f"{address}{'&' if '?' in address else '?'}per_page={PAGE_SIZE}&page={page}")
        items = body.get(key) if key and isinstance(body, dict) else body
        if status != 200 or not isinstance(items, list):
            raise PruneError(f"GitHub answered {status} for {address}: {body!r}")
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


def given_up(request, repo):
    """Return the last commits of the newest pull requests that were closed without a merge."""
    status, body = request("GET", f"{API}/repos/{repo}/pulls?state=closed&sort=updated&direction=desc&per_page={PAGE_SIZE}")
    if status != 200 or not isinstance(body, list):
        raise PruneError(f"GitHub answered {status} for the closed pull requests")
    merged = {pull["head"]["sha"] for pull in body if pull.get("merged_at")}
    return {pull["head"]["sha"] for pull in body if not pull.get("merged_at")} - merged


def choose(runs, spared, kinds):
    """
    Return ``[(run, reason)]``; an empty reason means that the run is stopped.

    Parameters
    ----------
    runs : list of dict
        Runs of the API.
    spared : list of tuple
        ``(reason, test)``: the first test that is true for a run spares it. A
        test gets the run and its kind.
    kinds : callable
        ``kinds(file name)`` returns the kind of a workflow in the run policy.
    """
    rows = []
    for run in runs:
        kind = kinds(Path(str(run.get("path") or "").split("@")[0]).name)
        rows.append((run, next((reason for reason, test in spared if test(run, kind)), "")))
    return rows


def rules(request, args, itself):
    """Return what spares a run, in the order of :func:`choose`."""
    keep = matcher(request, args.repo, args.keep, "--keep", args.branch)
    only = matcher(request, args.repo, args.only, "--only", args.branch)
    spared = [
        ("this run", lambda run, kind: run["id"] == itself),
        ("another workflow", lambda run, kind: not _prune._matches(run, args.workflow.strip())),
        ("not on your list", lambda run, kind: bool(args.only.strip()) and not only(run)),
        ("you keep it", lambda run, kind: keep(run)),
    ]
    if args.all:
        return spared
    newest = matcher(request, args.repo, "newest", "--branch", args.branch)
    dropped = given_up(request, args.repo)

    def on_pull(run):
        return run.get("event") in ("pull_request", "pull_request_target")

    return [
        *spared,
        ("the newest commit", lambda run, kind: newest(run)),
        ("reports to Codecov", lambda run, kind: kind == "every-run" and not args.codecov
            and not (on_pull(run) and run["head_sha"] in dropped)),
        ("publishes", lambda run, kind: kind in ("publisher", "own") and not args.publishing and not on_pull(run)),
    ]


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
    parser.add_argument("--all", action="store_true", help="every run, not only the old ones")
    parser.add_argument("--keep", default="", help="these pull requests, branches, commits, runs go on")
    parser.add_argument("--only", default="", help="stop only runs of these")
    parser.add_argument("--workflow", default="", help="only this workflow: name or file name")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--codecov", action="store_true", help="also stop the tests that report to Codecov")
    parser.add_argument("--publishing", action="store_true", help="also stop runs that publish or deploy")
    parser.add_argument("--patience", type=float, default=20, help="seconds before a stop is forced")
    parser.add_argument("--dry-run", action="store_true", help="only list")
    args = parser.parse_args(argv)
    try:
        if not _prune._REPO.fullmatch(args.repo):
            raise PruneError("--repo must be OWNER/NAME")
        if request is None:
            token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
            if not token:
                raise PruneError("set GH_TOKEN or GITHUB_TOKEN")
            request = http_request(token)
        policy = load_policy(ROOT)
        itself = os.environ.get("GITHUB_RUN_ID", "")
        number = int(itself) if itself.isdigit() else 0
        spared = rules(request, args, number)  # a wrong word ends it here
        rows = choose(
            active_runs(request, args.repo),
            spared,
            lambda name: policy["workflows"].get(name, {}).get("kind", policy["default"]),
        )
        chosen = [run for run, reason in rows if not reason]
        refused = [] if args.dry_run else stop(request, args.repo, chosen, patience=args.patience, sleep=sleep)
    except PruneError as exc:
        print(f"stop_workflow_runs: {exc}", file=sys.stderr)
        return 2
    problem = {run["id"]: why for run, why in refused}
    word = "would stop" if args.dry_run else "stopped"
    print(f"{word} {len(chosen) - len(problem)} of {len(rows)} runs that waited or worked\n")
    print("| Run | Commit | Workflow | |\n|---|---|---|---|")
    for run, reason in rows:
        name = str(run.get("name")).replace("|", "/")
        state = f"goes on: {reason}" if reason else f"refused: {problem[run['id']]}" if run["id"] in problem else word
        print(f"| {run['id']} | {run['head_sha'][:8]} | {name} | {state} |")
    return 1 if problem else 0


if __name__ == "__main__":
    raise SystemExit(main())
