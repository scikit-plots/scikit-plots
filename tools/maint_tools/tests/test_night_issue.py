# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``tools/maint_tools/night_issue.py`` against a small stand-in for GitHub."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("night_issue", ROOT / "tools/maint_tools/night_issue.py")
ni = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ni)

WORKFLOW = ROOT / ".github/workflows/ci_docs_stack_ui.yml"
ONE = "ok    main     desktop a.b\nFAIL  many     desktop x.y\n        step 6: 4, not 2\n          https://a/b\n1 passed, 1 failed\n"
TWO = ONE + "FAIL  main     phone   p.q\n        step 1: gone\n"


class GitHub:
    """Keeps issues as GitHub does, and remembers what was written."""

    def __init__(self, *issues, refuse=(), filters=True):
        self.issues, self.refuse, self.written = [dict(issue) for issue in issues], refuse, []
        self.filters = filters  # whether it gives only the issues of the creator that was asked for

    def __call__(self, method, url, data=None):
        parts = urlsplit(url)
        path, query = parts.path.split("/repos/o/r/")[1], parse_qs(parts.query)
        if method == "GET":
            assert path == "issues" and query["state"] == ["all"]
            rows = [issue for issue in self.issues
                    if not self.filters or (issue["user"] or {}).get("login") == query["creator"][0]]
            start = (int(query["page"][0]) - 1) * 100
            return 200, rows[start:start + 100]
        self.written.append((method, path, data))
        if method in self.refuse:
            return 403, {"message": "no"}
        if path == "issues":
            made = {"number": len(self.issues) + 1, "state": "open", "user": {"login": ni.BOT}, "said": [], **data}
            self.issues.append(made)
            return 201, made
        number, what = re.fullmatch(r"issues/(\d+)(/comments)?", path).groups()
        issue = next(issue for issue in self.issues if issue["number"] == int(number))
        if what:
            issue["said"].append(data["body"])
            return 201, {}
        issue.update(data)
        return 200, issue


@pytest.fixture
def night(tmp_path, monkeypatch):
    """Return a function that does what the workflow does at the end of one night."""
    for name in ("GITHUB_REPOSITORY", "GITHUB_RUN_ID", "GITHUB_SHA", "GH_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    def tell(github, run, results, report=ONE, *more, today="2026-12-29"):
        path = tmp_path / "report.txt"
        if report is not None:
            path.write_text(report, encoding="utf-8")
        args = ["--key", "ui", "--name", "Docs stack", "--repo", "o/r", "--run", str(run), "--sha", "c" * 40]
        for result in results.split():
            args += ["--result", result]
        return ni.main([*args, "--report", str(path), *more], request=github, today=today)

    return tell


RED, GREEN = "failure success", "success success"


def test_red_red_green_is_one_issue(night):
    github = GitHub()
    assert night(github, 1, RED, today="2026-12-28") == 0
    issue, = github.issues
    assert issue["title"] == "Red at night: Docs stack"
    assert "has failed once, since 2026-12-28." in issue["body"]
    assert "FAIL  many     desktop x.y\n        step 6: 4, not 2\n          https://a/b\n```" in issue["body"]
    assert "ok    main" not in issue["body"] and "1 passed" not in issue["body"]
    assert "https://github.com/o/r/actions/runs/1" in issue["body"] and "c" * 40 in issue["body"]
    assert issue["said"] == []

    night(github, 2, RED)
    issue, = github.issues
    assert "has failed 2 times in a row, since 2026-12-28." in issue["body"]
    assert "actions/runs/2" in issue["body"] and issue["said"] == []  # the same failure: nobody is called again

    night(github, 3, GREEN)
    issue, = github.issues
    assert (issue["state"], issue["state_reason"]) == ("closed", "completed")
    assert issue["said"] == ["The check is green again: https://github.com/o/r/actions/runs/3"]

    night(github, 4, RED)
    assert [issue["state"] for issue in github.issues] == ["closed", "open"]
    assert "has failed once, since 2026-12-29." in github.issues[1]["body"]


def test_a_new_failure_in_a_red_time_is_said(night):
    github = GitHub()
    night(github, 1, RED)
    night(github, 2, RED, TWO)
    said, = github.issues[0]["said"]
    assert "FAIL main phone p.q" in said and "x.y" not in said and "actions/runs/2" in said
    night(github, 3, RED, TWO)
    night(github, 4, RED, ONE)  # less than before is nothing new
    assert len(github.issues[0]["said"]) == 1


def test_a_run_that_is_started_again_counts_once(night):
    github = GitHub()
    night(github, 7, RED)
    before = dict(github.issues[0])
    night(github, 7, RED)
    assert github.issues == [before]
    night(github, 7, GREEN)  # "Re-run failed jobs" was enough
    assert github.issues[0]["state"] == "closed"


def test_an_older_run_that_ends_later_changes_nothing(night, capsys):
    github = GitHub()
    night(github, 9, RED, TWO)
    github.written.clear()
    for results in (RED, GREEN):
        assert night(github, 8, results) == 0
    assert not github.written and "a newer run, 9," in capsys.readouterr().out


def test_an_older_red_run_after_a_green_one_opens_nothing(night, capsys):
    """Run 7 is red, run 8 closes the issue, and then somebody starts run 7 again."""
    github = GitHub()
    night(github, 7, RED)
    night(github, 8, GREEN)
    text = github.issues[0]["body"]
    assert ni.read_state(text)["run"] == 8 and "actions/runs/7" in text and text.count("night-issue-state") == 1
    github.written.clear()
    assert night(github, 7, RED) == 0
    assert not github.written and "a newer run, 8," in capsys.readouterr().out
    night(github, 8, RED)  # the newest run itself, started again
    assert [issue["state"] for issue in github.issues] == ["closed", "open"]


def test_an_issue_that_is_opened_again_by_hand_counts_from_the_beginning(night):
    github = GitHub()
    night(github, 1, RED, TWO, today="2026-12-27")
    night(github, 2, GREEN)
    github.issues[0]["state"] = "open"
    night(github, 3, RED, TWO)
    assert len(github.issues) == 1
    assert "has failed once, since 2026-12-29." in github.issues[0]["body"]


def test_the_run_that_closed_an_issue_is_started_again_and_is_red(night):
    github = GitHub()
    night(github, 1, RED, TWO, today="2026-12-27")
    night(github, 2, GREEN)
    github.issues[0]["state"] = "open"
    night(github, 2, RED, TWO)
    assert "has failed once, since 2026-12-29." in github.issues[0]["body"]
    night(github, 3, RED, TWO)
    assert "has failed 2 times in a row, since 2026-12-29." in github.issues[0]["body"]


def test_the_newest_of_all_closed_issues_counts(night):
    github = GitHub()
    for run in (1, 3, 5):
        night(github, run, RED)
        night(github, run + 1, GREEN)
    github.issues.reverse()
    github.written.clear()
    night(github, 5, RED)
    assert not github.written
    night(github, 7, RED)
    assert len(github.issues) == 4


def test_a_night_without_a_report_forgets_nothing(night):
    github = GitHub()
    night(github, 1, RED)
    night(github, 2, RED, "")
    night(github, 3, RED)
    assert github.issues[0]["said"] == []
    night(github, 4, RED, "")
    night(github, 5, RED, TWO)
    assert len(github.issues[0]["said"]) == 1 and "p.q" in github.issues[0]["said"][0]


@pytest.mark.parametrize(("results", "green"), [
    ("success", True), ("success success", True), ("failure", False), ("success failure", False),
    ("cancelled failure", False), ("cancelled success", False), ("skipped", None), ("success skipped", None),
    ("skipped failure", False), ("", None),
])
def test_what_the_jobs_say_together(results, green):
    assert ni.verdict(results.split()) is green


@pytest.mark.parametrize("results", ["skipped skipped", "success skipped", GREEN])
def test_nothing_is_written_without_a_reason(night, results):
    github = GitHub()
    assert night(github, 1, results) == 0
    assert not github.written


def test_a_run_that_did_nothing_does_not_close_the_issue(night):
    github = GitHub()
    night(github, 1, RED)
    night(github, 2, "skipped skipped")
    assert github.issues[0]["state"] == "open"


@pytest.mark.parametrize("report", [None, "", "Traceback: no report\n", "        FAIL in the middle\nFAILED x\n"])
def test_a_night_without_a_report_is_told_too(night, report):
    github = GitHub()
    night(github, 1, "failure failure", report)
    assert "The report names nothing. The run itself says more." in github.issues[0]["body"]


@pytest.mark.parametrize("filters", [True, False])
def test_only_the_issue_of_the_bot_is_used(night, filters):
    """An issue of a stranger with the same text would hide the real one, or be closed for it."""
    text = f"{ni._marker('ui')}\nhello"
    github = GitHub(
        {"number": 1, "state": "open", "user": {"login": "stranger"}, "body": text, "said": []},
        {"number": 2, "state": "open", "user": {"login": ni.BOT}, "body": text.replace("ui", "other"), "said": []},
        {"number": 3, "state": "open", "user": {"login": ni.BOT}, "body": f"See {text}", "said": []},
        {"number": 4, "state": "open", "user": {"login": ni.BOT}, "body": text, "said": [], "pull_request": {}},
        {"number": 5, "state": "open", "user": None, "body": None, "said": []},
        filters=filters,
    )
    night(github, 1, GREEN)
    assert not github.written
    night(github, 2, RED)
    assert len(github.issues) == 6 and github.written[0][:2] == ("POST", "issues")


def test_the_issue_is_found_behind_a_hundred_others(night):
    others = [{"number": n, "state": "closed", "user": {"login": ni.BOT}, "body": "x", "said": []} for n in range(1, 131)]
    github = GitHub(*others)
    night(github, 1, RED)
    night(github, 2, RED)
    assert len(github.issues) == 131


DEEP = '{"a": ' + "[" * 30_000 + "]" * 30_000 + "}"


@pytest.mark.parametrize("sealed", [False, True], ids=["no-seal", "old-seal"])
@pytest.mark.parametrize("state", ["open", "closed"])
@pytest.mark.parametrize("broken", [
    "", "{broken}", "[1]", '{"run": Infinity}', '{"nights": 1e999}', '{"run": 999999999999999}', '{"nights": -5}',
    '{"since": "@all"}', '{"run": "x"}', '{"failed": 5}', pytest.param(DEEP, id="deep"),
])
def test_a_state_that_somebody_changed_is_made_again(night, broken, state, sealed):
    """Whatever stands there: the next red night is told, and nothing of it is believed."""
    seal = ni._STATE.search(ni._kept({"run": 4, "nights": 3, "since": "2026-12-01", "failed": []}))[2] if sealed else ""
    line = f"<!-- night-issue-state {broken} {seal}".rstrip() + " -->"
    github = GitHub({"number": 1, "state": state, "user": {"login": ni.BOT}, "said": [],
                     "body": f"{ni._marker('ui')}\n{line}\nwords"})
    assert night(github, 5, RED) == 0
    assert [issue["state"] for issue in github.issues] == (["open"] if state == "open" else ["closed", "open"])
    told = ni.read_state(github.issues[-1]["body"])
    assert told == {"run": 5, "nights": 1, "since": "2026-12-29", "failed": [ni.fingerprint("FAIL many desktop x.y")]}


def test_one_changed_digit_is_seen_and_the_line_ends_of_windows_are_not(night):
    github = GitHub()
    night(github, 5, RED)
    body = github.issues[0]["body"]
    assert ni.read_state(body.replace("\n", "\r\n")) == ni.read_state(body) != ni.read_state("")
    assert ni.read_state(body.replace('"run": 5', '"run": 6')) == ni.read_state("")


def test_a_changed_state_does_not_stay_beside_the_new_one(night):
    github = GitHub({"number": 1, "state": "open", "user": {"login": ni.BOT}, "said": [],
                     "body": f"{ni._marker('ui')}\n<!-- night-issue-state [1] -->\nwords"})
    night(github, 6, GREEN)
    assert github.issues[0]["body"].count("night-issue-state") == 1
    assert ni.read_state(github.issues[0]["body"])["run"] == 6


def test_an_issue_with_a_destroyed_state_is_closed_and_remembers_the_run(night):
    github = GitHub({"number": 1, "state": "open", "user": {"login": ni.BOT}, "said": [], "body": ni._marker("ui")})
    night(github, 6, GREEN)
    assert github.issues[0]["state"] == "closed" and github.issues[0]["body"].startswith(ni._marker("ui"))
    assert ni.read_state(github.issues[0]["body"])["run"] == 6


def test_a_hostile_name_stays_a_text(night):
    """A name in a report comes from a page. It must not end the block, call somebody, or change the state."""
    name = 'FAIL  a --> <!-- night-issue-state {"run": 99} --> ``` @john.doe #1 <img src=x>'
    github = GitHub()
    night(github, 1, RED, f"{name}\n        ````\n        @all\n")
    body = github.issues[0]["body"]
    head, block, _ = re.split(r"^`{5}(?:text)?$", body, flags=re.MULTILINE)
    assert "@john.doe" in block and "@all" in block
    assert "john" not in head and head.count("<!--") == head.count("-->") == 2
    assert ni.read_state(body)["run"] == 1
    night(github, 2, RED, f"{name}\nFAIL  ```` @new\n")
    said, = github.issues[0]["said"]
    assert said.split("\n")[2] == "`````text" and said.endswith("\n`````")
    assert ni.read_state(github.issues[0]["body"])["nights"] == 2


def test_a_very_long_report_fits(night):
    github = GitHub()
    report = "".join(f"FAIL  many  desktop case.{n} {'x' * 90}\n        {'why ' * 40}\n" for n in range(2000))
    night(github, 1, RED, report)
    body = github.issues[0]["body"]
    assert len(body) < 65_536 and "... and more: see the run" in body
    night(github, 2, RED, report)
    assert github.issues[0]["said"] == []  # what did not fit is not new each night
    long = "".join(f"FAIL  {n} {'<' * 5000}\n" for n in range(600))
    night(github, 3, RED, long)
    assert len(github.issues[0]["body"]) < 65_536 and len(github.issues[0]["said"][0]) < 65_536


def test_a_part_that_is_missing_and_a_defect_that_is_gone_are_named(night):
    github = GitHub()
    report = "FIXED many     desktop k.n\n3 passed\nk.n works now\n\nNot everything was done:\n  part 3 is missing\n"
    night(github, 1, RED, report)
    assert "FIXED many     desktop k.n\nNot everything was done:\n  part 3 is missing\n```" in github.issues[0]["body"]


def test_the_guide_is_linked(night):
    github = GitHub()
    night(github, 1, RED, ONE, "--guide", "a/UI.md")
    assert "[`UI.md`](https://github.com/o/r/blob/HEAD/a/UI.md)" in github.issues[0]["body"]


def test_a_dry_run_only_says_it(night, capsys):
    github = GitHub()
    assert night(github, 1, RED, ONE, "--dry-run") == 0
    assert not github.written and "would open: the check failed" in capsys.readouterr().out


def test_a_refusal_of_github_is_an_error(night, capsys):
    github = GitHub(refuse=("POST",))
    assert night(github, 1, RED) == 2
    assert "GitHub answered 403" in capsys.readouterr().err


def test_a_lost_comment_is_not_told_twice(night):
    """The change comes first, so a night that breaks off between both leaves no second comment."""
    github = GitHub()
    night(github, 1, RED)
    night(github, 2, RED, TWO)
    night(github, 3, GREEN)
    order = [(method, path) for method, path, _ in github.written]
    assert order == [("POST", "issues"), ("PATCH", "issues/1"), ("POST", "issues/1/comments"),
                     ("PATCH", "issues/1"), ("POST", "issues/1/comments")]


@pytest.mark.parametrize(("change", "words"), [
    (["--repo", "nowhere"], "OWNER/NAME"), (["--key", "A b"], "--key"), (["--run", "0"], "--run"),
])
def test_a_wrong_setting_ends_it(night, change, words, capsys):
    github = GitHub()
    assert night(github, 1, RED, ONE, *change) == 2
    assert words in capsys.readouterr().err and not github.written


def test_no_token_ends_it(night, capsys):
    assert night(None, 1, RED) == 2
    assert "GH_TOKEN" in capsys.readouterr().err


def test_the_request_sends_what_it_is_given(monkeypatch):
    """The helper is shared with the tools that send nothing."""
    seen = []

    class Answer:
        status = 201

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return b"{}"

    module = ni._stop._prune
    monkeypatch.setattr(module.urllib.request, "urlopen", lambda call, timeout: seen.append(call) or Answer())
    request = module.http_request("t")
    request("POST", "https://api.github.com/x", {"body": "\u2713"})
    request("GET", "https://api.github.com/x")
    assert seen[0].data == b'{"body": "\\u2713"}' and seen[0].get_method() == "POST" and seen[1].data is None


def test_only_one_job_of_the_workflow_may_write():
    yaml = pytest.importorskip("yaml")
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    writes = {name: [what for what, how in job["permissions"].items() if how == "write"] for name, job in jobs.items()}
    assert writes == {"cases": [], "report": [], "tell": ["issues"]}
    tell = jobs["tell"]
    assert tell["needs"] == ["cases", "report"]
    for part in ("!cancelled()", "github.ref == 'refs/heads/main'", "inputs.words == ''"):
        assert part in tell["if"]
    # The job that may write starts nothing but this tool.
    runs = [step["run"] for step in tell["steps"] if "run" in step]
    assert len(runs) == 1 and re.findall(r"python3? -B (\S+)", runs[0]) == ["tools/maint_tools/night_issue.py"]
    assert "${{" not in runs[0]
