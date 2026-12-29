#!/usr/bin/env python3
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Keep one issue for a scheduled check, so that a red night does not stay unseen.

Nobody looks at a workflow that runs at night. This tool is its last step:

* the check failed: open an issue with what failed, or update the open one. If
  something failed that was fine the night before, a comment says so.
* the check passed: close the issue, if there is one.
* the check did not run: change nothing.

There is never a second open issue for the same ``--key``.

Usage::

    python tools/maint_tools/night_issue.py --key docs-stack-ui --name "Docs stack" \\
        --result failure --report report.txt
    python tools/maint_tools/night_issue.py ... --dry-run    # only say what would be done

The token is read from ``GH_TOKEN`` or ``GITHUB_TOKEN`` and needs
``issues: write``. Standard library only.

Notes
-----
**User note** -- Write what you find in a comment. The text of the issue is
written again each night. Did you close it by hand, and the check is still red?
Then the next night opens a new one.

**Developer note** -- For another workflow: give ``--result`` once for each job
that counts (``needs.<job>.result``), and call the tool only for a complete run
of the default branch. A run of a part would close an issue that is still true.

The state is kept in a comment of the text that GitHub does not show, with a
seal. If somebody changes it, it counts as empty and is written again. Only an
issue that ``--author`` opened is read, so nobody can take the place of it with
an issue of the same text. The report is only shown, inside a code block: a name
in it calls nobody.

A run that is started again counts once. An older run changes nothing after a
newer one has written into an issue, also into one that it closed. A green run
without any issue leaves no trace: if two runs overlap and the older one ends
last and is red, it opens an issue, and the next green night closes it. After
somebody changed the state, the newest run is not known either: an older run that
is started again can then open, update or close the issue. The next night of the
schedule puts it right.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import quote


def _neighbour(name):
    """Load a helper of this folder from its file, so that ``python -I`` finds it too."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_stop = _neighbour("stop_workflow_runs")
API, NightError, http_request, _pages = _stop.API, _stop.PruneError, _stop.http_request, _stop._pages

BOT = "github-actions[bot]"
KEY = re.compile(r"[a-z0-9][a-z0-9-]{0,60}")
#: A line of a report that names what somebody has to look at. ``FIXED`` is a known defect that is gone.
SIGN = re.compile(r"^(?:FAIL\b|FIXED\b|Not everything was done)")
#: GitHub takes 65,536 characters. A name needs 16 in the state, and the rest of the text less than 2,000.
MOST_SHOWN, MOST_NAMED = 40_000, 500
#: The state and its seal. A line without a seal fits too, so that it can be taken away.
_STATE = re.compile(r"^<!-- night-issue-state (.*?)(?: ([0-9a-f]{12}))? -->\r?$", re.MULTILINE)


def verdict(results):
    """
    Return what the results of the jobs say together.

    Parameters
    ----------
    results : list of str
        ``success``, ``failure``, ``cancelled`` or ``skipped``, as GitHub gives them.

    Returns
    -------
    bool or None
        ``True`` for green, ``False`` for red, ``None`` when the check did not run. A job
        that took too long is ``cancelled``, and that is red: nobody would see it otherwise.
    """
    if any(result in ("failure", "cancelled") for result in results):
        return False
    return True if results and all(result == "success" for result in results) else None


def failures(report):
    """
    Return what failed, and the lines that say more about it.

    Parameters
    ----------
    report : str
        Output of the check. A line that begins with ``FAIL`` or ``FIXED`` names one, and
        the indented lines below it belong to it.

    Returns
    -------
    names : list of str
        One line for each failure, without double spaces, in the order of the report.
    shown : str
        These lines and what belongs to them, at most :data:`MOST_SHOWN` characters.
    """
    names, shown, inside = [], [], False
    for line in report.splitlines():
        if SIGN.match(line):
            names.append(" ".join(line.split()))
        inside = bool(SIGN.match(line)) or (inside and line[:1].isspace() and bool(line.strip()))
        if inside:
            shown.append(line.rstrip())
    return list(dict.fromkeys(names)), shortened("\n".join(shown))


def shortened(text):
    """Return *text*, or as many of its characters as an issue can hold."""
    return text if len(text) <= MOST_SHOWN else f"{text[:MOST_SHOWN]}\n... and more: see the run"


def fingerprint(name):
    """Return the few letters by which the state knows a failure, or by which it is sealed. A text has any length."""
    return hashlib.sha256(name.encode("utf-8", "replace")).hexdigest()[:12]


def fenced(text):
    """Return *text* as a code block that nothing in it can end."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def _marker(key):
    return f"<!-- night-issue {key} -->"


def _kept(state):
    text = json.dumps(state, sort_keys=True)
    return f"<!-- night-issue-state {text} {fingerprint(text)} -->"


def read_state(body):
    """
    Return the state in the text of an issue, or an empty one if this tool did not write it like that.

    The seal behind the state says so. Without it one wrong number is enough to make each later run look old,
    and then nobody is told of a red night. It is no secret: it finds a change, not somebody who wants to deceive.
    """
    found = _STATE.search(body or "")
    if found and found[2] == fingerprint(found[1]):
        return json.loads(found[1])
    return {"run": 0, "nights": 0, "since": "", "failed": []}


def text_of(key, name, state, shown, links):
    """
    Return the text of the issue.

    Parameters
    ----------
    key, name : str
        Of the check.
    state : dict
        As :func:`read_state` returns it.
    shown : str
        The failures, from :func:`failures`.
    links : dict
        ``run``, ``commit`` and ``guide``; an empty one is left out.
    """
    nights = "once" if state["nights"] == 1 else f"{state['nights']} times in a row"
    lines = [
        _marker(key), _kept(state),
        f"The scheduled check **{name}** has failed {nights}, since {state['since']}.", "",
        f"- Newest run: {links['run']}",
    ]
    if links["commit"]:
        lines.append(f"- Commit: {links['commit']}")
    if links["guide"]:
        lines.append(f"- How to repeat it: [`{Path(links['guide']).name}`]({links['guide_url']})")
    return "\n".join([
        *lines, "", "## What failed", "",
        fenced(shown) if shown else "The report names nothing. The run itself says more.", "",
        "This text is written again after each run, so write what you find in a comment. The issue closes by "
        "itself when the check is green.", "",
        "<sub>Written by `tools/maint_tools/night_issue.py`.</sub>",
    ])


def find(request, repo, key, author):
    """
    Return the issues of *key* that *author* opened.

    Returns
    -------
    issue : dict or None
        The open one; the oldest, if somebody opened a second one again.
    told : int
        The newest run that wrote into a closed one, or 0.
    """
    mine = [
        issue for issue in _pages(request, f"{API}/repos/{repo}/issues?state=all&creator={quote(author, safe='')}")
        if "pull_request" not in issue and (issue.get("user") or {}).get("login") == author
        and (issue.get("body") or "").startswith(_marker(key))
    ]
    still = [issue for issue in mine if issue["state"] == "open"]
    told = max((read_state(issue["body"])["run"] for issue in mine if issue["state"] != "open"), default=0)
    return min(still, key=lambda issue: issue["number"], default=None), told


def closed_text(body, run):
    """
    Return the text of an issue with the number of the green run that closes it.

    Nothing else stays in the state: if somebody opens the issue again, the count begins again.
    """
    state = {**read_state(""), "run": run}
    head, _, rest = _STATE.sub("", body, count=1).partition("\n")
    return f"{head}\n{_kept(state)}\n{rest.lstrip()}"


def plan(issue, told, green, run, today, names):
    """
    Return what to do, without doing it.

    Parameters
    ----------
    issue, told : dict or None, int
        From :func:`find`.
    green : bool or None
        From :func:`verdict`.
    run : int
        Number of the run.
    today : str
        Date of the run.
    names : list of str
        What failed.

    Returns
    -------
    what : {"nothing", "open", "update", "close"}
    why : str
        One sentence for the log.
    state : dict or None
        The new state of the issue.
    new : list of str
        What failed now and not the time before; empty for a new issue.
    """
    if green is None:
        return "nothing", "the check did not run", None, []
    before = read_state(issue["body"]) if issue else None
    newest = max(told, before["run"] if before else 0)
    if run < newest:
        return "nothing", f"a newer run, {newest}, has already been told", None, []
    if green:
        return ("close", "the check is green again", None, []) if issue else ("nothing", "the check is green", None, [])
    state = {
        "run": run, "since": (before or {}).get("since") or today,
        # A night whose report names nothing knows nothing, so what was known stays known.
        "failed": [fingerprint(name) for name in names[:MOST_NAMED]] or (before or {}).get("failed", []),
        # At least one: the run that closed an issue left 0 and its own number, and can be started again.
        "nights": 1 if not before else max(1, before["nights"] + (run != before["run"])),
    }
    if not issue:
        return "open", "the check failed", state, []
    new = [name for name in names[:MOST_NAMED] if fingerprint(name) not in before["failed"]]
    return "update", "the check failed again", state, new


def _write(request, method, address, data, wanted):
    status, body = request(method, address, data)
    if status != wanted:
        raise NightError(f"GitHub answered {status} for {method} {address}: {body!r}"[:300])
    return body


def main(argv=None, request=None, today=None):
    """Run the command line; return 0 (done) or 2 (a setting is wrong, or GitHub refused something)."""
    env = os.environ
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--key", required=True, help="short name of the check; one issue for each")
    parser.add_argument("--name", required=True, help="name of the check, for people")
    parser.add_argument("--result", action="append", required=True, choices=("success", "failure", "cancelled", "skipped"))
    parser.add_argument("--report", type=Path, help="text with the lines that begin with FAIL or FIXED")
    parser.add_argument("--guide", default="", help="file of the repository that says how to repeat it")
    parser.add_argument("--repo", default=env.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--run", type=int, default=int(env.get("GITHUB_RUN_ID") or 0), help="number of the run")
    parser.add_argument("--sha", default=env.get("GITHUB_SHA", ""), help="commit that was checked")
    parser.add_argument("--author", default=BOT, help=f"who opens the issue (default: {BOT})")
    parser.add_argument("--dry-run", action="store_true", help="only say what would be done")
    args = parser.parse_args(argv)
    try:
        if not _stop._prune._REPO.fullmatch(args.repo):
            raise NightError("--repo must be OWNER/NAME")
        if not KEY.fullmatch(args.key):
            raise NightError("--key must be small letters, digits and dashes")
        if args.run < 1:
            raise NightError("--run must be the number of a run")
        if request is None:
            token = env.get("GH_TOKEN") or env.get("GITHUB_TOKEN")
            if not token:
                raise NightError("set GH_TOKEN or GITHUB_TOKEN")
            request = http_request(token)
        try:
            report = args.report.read_text(encoding="utf-8", errors="replace") if args.report else ""
        except OSError:
            report = ""  # The job that writes it can fail too. The issue then says that nothing is named.
        names, shown = failures(report)
        today = today or dt.datetime.now(dt.timezone.utc).date().isoformat()
        issue, told_run = find(request, args.repo, args.key, args.author)
        what, why, state, new = plan(issue, told_run, verdict(args.result), args.run, today, names)
        where = f" #{issue['number']}" if issue else ""
        if args.dry_run or what == "nothing":
            print(f"night_issue: {'would ' if args.dry_run else ''}{what}{where}: {why}")
            return 0
        home, issues = f"https://github.com/{args.repo}", f"{API}/repos/{args.repo}/issues"
        links = {
            "run": f"{home}/actions/runs/{args.run}", "commit": args.sha[:40], "guide": args.guide,
            "guide_url": f"{home}/blob/HEAD/{args.guide}",
        }
        # The change comes first and the comment after it. If the comment is lost, nothing is told twice.
        if what == "close":
            done = {"state": "closed", "state_reason": "completed", "body": closed_text(issue["body"], args.run)}
            _write(request, "PATCH", f"{issues}/{issue['number']}", done, 200)
            told = f"The check is green again: {links['run']}"
        else:
            body = text_of(args.key, args.name, state, shown, links)
            title = f"Red at night: {args.name}"
            if what == "open":
                made = _write(request, "POST", issues, {"title": title, "body": body}, 201)
                where = f" #{made['number']}"
            else:
                _write(request, "PATCH", f"{issues}/{issue['number']}", {"title": title, "body": body}, 200)
            told = f"New since the last run, {links['run']}:\n\n{fenced(shortened(chr(10).join(new)))}" if new else ""
        if told:
            _write(request, "POST", f"{issues}/{issue['number']}/comments", {"body": told}, 201)
    except NightError as exc:
        print(f"night_issue: {exc}", file=sys.stderr)
        return 2
    print(f"night_issue: {what}{where}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
