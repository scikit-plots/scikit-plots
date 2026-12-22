# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``tools/maint_tools/stop_workflow_runs.py`` against a small stand-in for GitHub."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("stop_workflow_runs", ROOT / "tools/maint_tools/stop_workflow_runs.py")
swr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(swr)

MAIN, OLD, PULL, OLD_PULL, DROPPED, MERGED = (letter * 40 for letter in "abcdef")
CHECK, CODECOV, PUBLISH, DOCS = (
    "pr_check_records.yml", "ci_codecov_test_coverage.yml", "ci_claude_plugins_publish.yml", "ci_docs_stack.yml",
)


def run(number, sha, workflow=CHECK, event="push", status="queued", branch="main", home="o/r"):
    return {
        "head_repository": {"full_name": home},
        "id": number, "head_sha": sha, "path": f".github/workflows/{workflow}", "event": event,
        "status": status, "head_branch": branch, "name": f"W {number}",
    }


class GitHub:
    """Answers what the tool asks and remembers what it stops."""

    def __init__(self, runs, stubborn=(), refuse=()):
        self.runs, self.stubborn, self.refuse = list(runs), set(stubborn), set(refuse)
        self.asked, self.stopped, self.forced = [], [], []

    def __call__(self, method, url):
        parts = urlsplit(url)
        path, query = parts.path.split("/repos/o/r/")[1], parse_qs(parts.query)
        self.asked.append((method, path))
        if method == "POST":
            number, how = re.fullmatch(r"actions/runs/(\d+)/(cancel|force-cancel)", path).groups()
            number = int(number)
            (self.stopped if how == "cancel" else self.forced).append(number)
            if number in self.refuse:
                return 403, {"message": "no"}
            if how == "force-cancel" or number not in self.stubborn:
                self.runs = [row for row in self.runs if row["id"] != number]
            return 202, {}
        if path == "actions/runs":
            rows = [row for row in self.runs if row["status"] == query["status"][0]]
            start = (int(query["page"][0]) - 1) * 100
            return 200, {"workflow_runs": rows[start:start + 100]}
        if path == "pulls":
            if query["state"] == ["open"]:
                return 200, [{"head": {"sha": PULL}}]
            return 200, [
                {"head": {"sha": DROPPED}, "merged_at": None},
                {"head": {"sha": MERGED}, "merged_at": "2026-12-22"},
                {"head": {"sha": MERGED}, "merged_at": None},
            ]
        known = {
            "commits/main": {"sha": MAIN}, "pulls/12": {"head": {"sha": PULL, "ref": "x", "repo": {"full_name": "o/r"}}},
            "pulls/13": {"head": {"sha": DROPPED, "ref": "main", "repo": {"full_name": "fork/r"}}},
            "pulls/15": {"head": {"sha": MAIN, "ref": "y", "repo": {"full_name": "o/r"}}},
            "branches/main": {"name": "main"},
            "pulls/14": {"head": {"sha": DROPPED, "ref": "main", "repo": None}}, "commits/bbbbbbb": {"sha": OLD}, "commits/ccccccc": {"sha": PULL},
            "branches/fix/one": {"name": "fix/one"}, "actions/runs/7": {"id": 7}, "commits/1234567": {"sha": OLD},
        }
        return (200, known[path]) if path in known else (404, {"message": "Not Found"})


ROWS = [
    run(1, OLD), run(2, MAIN), run(3, PULL, event="pull_request", branch="x"),
    run(4, OLD_PULL, event="pull_request", branch="x", status="in_progress"),
    run(5, OLD, CODECOV, status="in_progress"),
    run(6, DROPPED, CODECOV, event="pull_request", home="fork/r"),
    run(7, MERGED, CODECOV, event="pull_request", branch="z"), run(8, OLD, PUBLISH),
    run(9, OLD_PULL, DOCS, event="pull_request", branch="x"),
    run(10, OLD, branch="fix/one", status="waiting"),
]


def go(github, *args):
    waits = []
    code = swr.main(["--repo", "o/r", *args], request=github, sleep=waits.append)
    return code, sorted(github.stopped), waits


@pytest.mark.parametrize(
    ("args", "stopped"),
    [
        ([], [1, 4, 6, 9, 10]),
        (["--codecov"], [1, 4, 5, 6, 7, 9, 10]),
        (["--publishing"], [1, 4, 6, 8, 9, 10]),
        (["--keep", "12"], [1, 6, 10]),  # every run of the pull request
        (["--only", "12"], [4, 9]),  # not its newest commit
        (["--workflow", CODECOV], [6]),
        (["--all"], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        (["--all", "--keep", "#12"], [1, 2, 5, 6, 7, 8, 10]),
        (["--all", "--keep", "12, fix/one"], [1, 2, 5, 6, 7, 8]),
        (["--all", "--keep", "newest"], [1, 4, 5, 6, 7, 8, 9, 10]),
        (["--all", "--keep", "bbbbbbb"], [2, 3, 4, 6, 7, 9]),
        (["--all", "--keep", "1234567"], [2, 3, 4, 6, 7, 9]),
        (["--all", "--keep", "https://github.com/o/r/actions/runs/7/job/3"], [1, 2, 3, 4, 5, 6, 8, 9, 10]),
        (["--all", "--only", "12"], [3, 4, 9]),
        (["--all", "--only", "12 fix/one", "--keep", "ccccccc"], [4, 9, 10]),
        (["--all", "--only", "13"], [6]),  # a fork's "main" is not our "main"
        (["--all", "--only", "14"], [6]),  # the fork was deleted
        (["--all", "--only", "15"], []),  # rebased: its commit is the newest of main
        (["--all", "--only", "main"], [1, 2, 5, 8]),  # not the fork's
        (["--all", "--only", ","], []),
        (["--all", "--workflow", "W 2"], [2]),
    ],
)
def test_what_is_spared_goes_on_and_the_rest_stops(args, stopped):
    code, found, _waits = go(GitHub(ROWS), *args)
    assert (code, found) == (0, stopped)


@pytest.mark.parametrize("option", ["--keep", "--only"])
@pytest.mark.parametrize("word", ["99", "no-such-branch", "fffffff", "/actions/runs/404", "a..b", "$(id)", "12, 99"])
def test_a_word_that_names_nothing_stops_nothing(option, word, capsys):
    github = GitHub(ROWS)
    code, stopped, _waits = go(github, "--all", f"{option}={word}")
    assert (code, stopped, github.forced) == (2, [], [])
    assert option in capsys.readouterr().err


def test_a_run_that_ignores_the_stop_is_forced():
    github = GitHub(ROWS, stubborn=[1])
    code, _stopped, waits = go(github, "--patience", "7")
    assert (code, github.forced, waits) == (0, [1], [7.0])


def test_a_refused_stop_is_reported(capsys):
    code, _stopped, _waits = go(GitHub(ROWS, refuse=[1]))
    out = capsys.readouterr().out
    assert code == 1
    assert "stopped 4 of 10" in out
    assert "refused: HTTP 403" in out


def test_a_list_stops_nothing(capsys):
    github = GitHub(ROWS)
    code, stopped, waits = go(github, "--dry-run")
    go(github, "--dry-run", "--all")
    assert not github.stopped
    assert (code, stopped, waits) == (0, [], [])
    assert "would stop 5 of 10" in capsys.readouterr().out


def test_nothing_to_stop_waits_for_nothing():
    assert go(GitHub([run(2, MAIN)])) == (0, [], [])


def test_it_does_not_stop_itself(monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "1")
    assert 1 not in go(GitHub(ROWS), "--all")[1]


def test_more_than_one_page_of_runs():
    assert len(go(GitHub([run(number, OLD) for number in range(1, 251)]))[1]) == 250


def test_a_workflow_that_the_policy_does_not_know_is_an_ordinary_check():
    assert go(GitHub([run(1, OLD, "dynamic/dependabot/update-graph")]))[1] == [1]


def test_settings_are_checked_before_anything_is_asked(monkeypatch, capsys):
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert swr.main(["--repo", "o/r"]) == 2
    assert "GH_TOKEN" in capsys.readouterr().err
    github = GitHub(ROWS)
    assert swr.main(["--repo", "o/r/x"], request=github) == 2
    assert not github.asked


def test_an_error_of_github_stops_nothing(capsys):
    assert swr.main(["--repo", "o/r"], request=lambda method, url: (500, None)) == 2
    assert "500" in capsys.readouterr().err
