"""Tests for ``tools/maint_tools/prune_workflow_runs.py`` (no network)."""

from __future__ import annotations

import datetime as dt
import importlib.util
import io
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "prune_workflow_runs.py"
_SPEC = importlib.util.spec_from_file_location("_prune_workflow_runs", _PATH)
assert _SPEC is not None
assert _SPEC.loader is not None
prune = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = prune
_SPEC.loader.exec_module(prune)

NOW = dt.datetime(2026, 11, 14, 12, tzinfo=dt.timezone.utc)


def _run(number: int, days_old: float, status="completed", name="CI", path="ci.yml"):
    created = NOW - dt.timedelta(days=days_old)
    return {
        "id": number,
        "status": status,
        "conclusion": "success",
        "name": name,
        "path": f".github/workflows/{path}",
        "workflow_id": 7,
        "created_at": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


RUNS = [_run(i, days_old=i) for i in range(1, 11)]  # newest first: 1..10 days old


def _ids(**kwargs) -> list[int]:
    kwargs.setdefault("keep_latest", 0)
    kwargs.setdefault("max_delete", 100)
    return [run["id"] for run in prune.select(iter(RUNS), **kwargs)]


class TestSelect:
    def test_the_newest_runs_are_kept(self):
        assert _ids(keep_latest=3) == [4, 5, 6, 7, 8, 9, 10]
        assert _ids(keep_latest=10) == _ids(keep_latest=99) == []

    def test_created_before_is_exclusive(self):
        edge = NOW - dt.timedelta(days=5)
        assert _ids(created_before=edge) == [6, 7, 8, 9, 10]

    def test_all_conditions_must_hold(self):
        edge = NOW - dt.timedelta(days=5)
        assert _ids(keep_latest=7, created_before=edge) == [8, 9, 10]

    def test_running_and_excluded_runs_are_never_selected(self):
        runs = [_run(1, 9, status="in_progress"), _run(2, 9, status="queued"), _run(3, 9), _run(4, 9)]
        chosen = prune.select(runs, keep_latest=0, exclude_ids=[4], max_delete=9)
        assert [run["id"] for run in chosen] == [3]

    def test_a_run_without_a_creation_time_is_kept_under_a_date_bound(self):
        runs = [dict(_run(1, 9), created_at=None), _run(2, 9)]
        chosen = prune.select(runs, keep_latest=0, created_before=NOW, max_delete=9)
        assert [run["id"] for run in chosen] == [2]

    @pytest.mark.parametrize("workflow", ["Docs", "docs", "docs.yml", ".github/workflows/docs.yml", "7"])
    def test_the_workflow_filter_matches_name_file_path_or_id(self, workflow):
        runs = [_run(1, 9), _run(2, 9, name="Docs", path="docs.yml")]
        chosen = prune.select(runs, keep_latest=0, workflow=workflow, max_delete=9)
        assert [run["id"] for run in chosen] == ([1, 2] if workflow == "7" else [2])

    def test_max_delete_stops_reading_the_listing(self):
        seen = []

        def listing():
            for run in RUNS:
                seen.append(run["id"])
                yield run

        chosen = prune.select(listing(), keep_latest=2, max_delete=3)
        assert [run["id"] for run in chosen] == [3, 4, 5]
        assert seen == [1, 2, 3, 4, 5]

    @pytest.mark.parametrize("kwargs", [{"keep_latest": -1, "max_delete": 1}, {"keep_latest": 0, "max_delete": 0}])
    def test_bad_numbers_are_refused(self, kwargs):
        with pytest.raises(prune.PruneError):
            prune.select([], **kwargs)


class TestCutoff:
    def test_no_setting_is_no_bound(self):
        assert prune.cutoff(NOW, None, None) is None

    def test_days_and_date(self):
        assert prune.cutoff(NOW, None, 1) == NOW - dt.timedelta(days=1)
        assert prune.cutoff(NOW, "2026-11-01", None) == dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc)
        assert prune.cutoff(NOW, "2026-11-01T06:00:00Z", None).hour == 6

    def test_with_both_the_earlier_instant_applies(self):
        assert prune.cutoff(NOW, "2026-11-01", 1) == dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc)
        assert prune.cutoff(NOW, "2026-11-14", 5) == NOW - dt.timedelta(days=5)

    @pytest.mark.parametrize(("before", "days"), [("yesterday", None), (None, -1), (None, float("nan"))])
    def test_bad_settings_are_refused(self, before, days):
        with pytest.raises(prune.PruneError):
            prune.cutoff(NOW, before, days)


class _Api:
    """A fake API: pages of runs, and a record of every call."""

    def __init__(self, runs, fail_on=None, pulls=()):
        self.runs = list(runs)
        self.pulls = list(pulls)
        self.calls = []
        self.fail_on = fail_on

    def __call__(self, method, url):
        if "/pulls?" in url:
            page = int(url.rsplit("page=", 1)[1])
            size = prune.PAGE_SIZE
            return 200, self.pulls[(page - 1) * size : page * size]
        self.calls.append((method, url))
        if method == "GET":
            page = int(url.rsplit("page=", 1)[1])
            size = prune.PAGE_SIZE
            return 200, {"workflow_runs": self.runs[(page - 1) * size : page * size]}
        number = int(url.rsplit("/", 1)[1])
        if number == self.fail_on:
            return 403, {"message": "API rate limit exceeded"}
        if all(run["id"] != number for run in self.runs):
            return 404, None
        self.runs = [run for run in self.runs if run["id"] != number]
        return 204, None

    @property
    def deleted(self):
        return [int(url.rsplit("/", 1)[1]) for method, url in self.calls if method == "DELETE"]


def _main(api, *args, monkeypatch=None):
    # The runs are dated relative to NOW, so ages are measured from NOW too:
    # measured from the wall clock, a run "0.5 days old" was 15 days old a
    # fortnight later and the age tests failed by the calendar alone.
    return prune.main(["--repo", "o/r", *args], request=api, now=NOW)


class TestCommand:
    def test_a_dry_run_deletes_nothing(self, capsys, monkeypatch):
        monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
        api = _Api(RUNS)
        assert _main(api, "--keep-latest", "8") == 0
        assert api.deleted == []
        out = capsys.readouterr().out
        assert "would delete (dry run): 2 run(s) of o/r" in out
        assert "\n9  " in out

    def test_apply_deletes_and_a_second_run_changes_nothing(self, capsys, monkeypatch):
        monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
        api = _Api(RUNS)
        assert _main(api, "--keep-latest", "8", "--apply") == 0
        assert api.deleted == [9, 10]
        assert _main(api, "--keep-latest", "8", "--apply") == 0
        assert api.deleted == [9, 10]

    def test_the_listing_is_paged_before_any_deletion(self, monkeypatch):
        monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
        api = _Api([_run(i, i / 100) for i in range(1, 251)])
        assert _main(api, "--keep-latest", "25", "--apply", "--max-delete", "1000") == 0
        methods = [method for method, _ in api.calls]
        assert methods == ["GET"] * 3 + ["DELETE"] * 225
        assert [run["id"] for run in api.runs] == list(range(1, 26))

    def test_the_current_run_is_never_deleted(self, monkeypatch):
        monkeypatch.setenv("GITHUB_RUN_ID", "9")
        api = _Api(RUNS)
        assert _main(api, "--keep-latest", "8", "--apply") == 0
        assert api.deleted == [10]

    def test_a_refused_deletion_stops_and_reports(self, capsys, monkeypatch):
        monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
        api = _Api(RUNS, fail_on=9)
        assert _main(api, "--keep-latest", "7", "--apply") == 1
        assert api.deleted == [8, 9]
        assert "stopped: deleting run 9 failed (HTTP 403)" in capsys.readouterr().out

    def test_a_run_already_gone_counts_as_deleted(self, monkeypatch):
        monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
        api = _Api(RUNS)
        chosen = iter([_run(77, 9)])
        monkeypatch.setattr(prune, "list_runs", lambda *_: chosen)
        assert _main(api, "--keep-latest", "0", "--apply") == 0

    def test_older_than_days_from_the_command_line(self, monkeypatch):
        monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
        api = _Api([_run(1, 0.5), _run(2, 400)])
        assert _main(api, "--keep-latest", "0", "--older-than-days", "1", "--apply") == 0
        assert api.deleted == [2]
        assert _main(_Api(RUNS), "--older-than-days", "") == 0  # empty: no bound

    @pytest.mark.parametrize(
        "args", [["--before", "soon"], ["--keep-latest", "-1"], ["--max-delete", "0"]]
    )
    def test_bad_settings_exit_2_and_delete_nothing(self, args, capsys, monkeypatch):
        monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
        api = _Api(RUNS)
        assert _main(api, "--apply", *args) == 2
        assert api.deleted == []

    def test_a_bad_repository_and_a_missing_token(self, monkeypatch, capsys):
        assert prune.main(["--repo", "not a repo"], request=_Api(RUNS)) == 2
        monkeypatch.delenv("GH_TOKEN", raising=False)
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        assert prune.main(["--repo", "o/r"]) == 2

    def test_a_failed_listing_exits_1(self, capsys):
        assert prune.main(["--repo", "o/r"], request=lambda *_: (500, None)) == 1


class TestLists:
    """``--keep`` and ``--only`` name pull requests, branches, commits and runs."""

    @pytest.fixture(autouse=True)
    def _no_run(self, monkeypatch):
        monkeypatch.delenv("GITHUB_RUN_ID", raising=False)

    @staticmethod
    def _delete(*args):
        runs = [_run(number, 5.0) for number in (3, 2, 1)]
        for row, branch in zip(runs, ("a", "b", "b")):
            row["head_branch"], row["head_sha"] = branch, branch * 40
        api = _Api(runs)

        def request(method, url):
            for name in "ab":
                if url.endswith(f"/branches/{name}"):
                    return 200, {"name": name}
            return (404, None) if "/branches/" in url else api(method, url)

        code = prune.main(
            ["--repo", "o/r", "--keep-latest", "0", "--keep-checked-prs", "0", "--apply", *args], request=request
        )
        return code, sorted(api.deleted)

    @pytest.mark.parametrize(
        ("args", "deleted"),
        [((), [1, 2, 3]), (("--keep", "b"), [3]), (("--only", "b"), [1, 2]), (("--only", "a b", "--keep", "a"), [1, 2])],
    )
    def test_only_what_the_lists_allow_is_deleted(self, args, deleted):
        assert self._delete(*args) == (0, deleted)

    @pytest.mark.parametrize("option", ["--keep", "--only"])
    def test_a_word_that_names_nothing_deletes_nothing(self, option, capsys):
        code, deleted = self._delete(option, "c")
        assert code != 0
        assert deleted == []
        assert "GitHub does not know it" in capsys.readouterr().err


def _checked(number, sha, days_old=5.0, conclusion="success", event="pull_request", path="lint.yml"):
    return {**_run(number, days_old, path=path), "head_sha": sha, "event": event, "conclusion": conclusion}


def _pull(sha, day, merged=True):
    return {"head": {"sha": sha}, "merged_at": f"2026-11-{day:02}T00:00:00Z" if merged else None}


class TestProof:
    """A merged pull request keeps the check that proves it was tested (Scorecard, CI-Tests)."""

    @pytest.fixture(autouse=True)
    def _no_run(self, monkeypatch):
        monkeypatch.delenv("GITHUB_RUN_ID", raising=False)

    def test_one_run_stays_and_the_test_run_comes_first(self):
        runs = [
            _checked(1, "a", 5),
            _checked(2, "a", 6, path=prune.EVIDENCE),
            _checked(3, "a", 7),
            _checked(4, "b", 8),
            _checked(5, "b", 9),
            _checked(6, "closed", 9),
        ]
        api = _Api(runs, pulls=[_pull("a", 9), _pull("b", 8), _pull("closed", 7, merged=False)])
        assert _main(api, "--keep-latest", "0", "--apply") == 0
        assert api.deleted == [1, 3, 5, 6]
        assert _main(api, "--keep-latest", "0", "--apply") == 0
        assert api.deleted == [1, 3, 5, 6]

    @pytest.mark.parametrize(
        "other", [{"conclusion": "cancelled"}, {"conclusion": "failure"}, {"event": "push"}]
    )
    def test_only_a_success_of_the_pull_request_proves_something(self, other):
        api = _Api([_checked(1, "a", 5, **other), _checked(2, "a", 6)], pulls=[_pull("a", 9)])
        assert _main(api, "--keep-latest", "0", "--apply") == 0
        assert api.deleted == [1]

    def test_the_newest_merges_count_not_the_newest_updates(self):
        runs = [_checked(i, sha, 5) for i, sha in enumerate("abc", 1)]
        api = _Api(runs, pulls=[_pull("a", 1), _pull("b", 9), _pull("c", 8)])
        assert _main(api, "--keep-latest", "0", "--keep-checked-prs", "2", "--apply") == 0
        assert api.deleted == [1]

    def test_all_pages_are_read_until_there_are_enough(self):
        pulls = [_pull(f"x{i}", 1, merged=False) for i in range(100)] + [_pull("a", 9)]
        api = _Api([_checked(1, "a", 5)], pulls=pulls)
        assert _main(api, "--keep-latest", "0", "--apply") == 0
        assert api.deleted == []

    def test_zero_turns_it_off(self):
        api = _Api([_checked(1, "a", 5)], pulls=[_pull("a", 9)])
        assert _main(api, "--keep-latest", "0", "--keep-checked-prs", "0", "--apply") == 0
        assert api.deleted == [1]
        assert _main(api, "--keep-checked-prs", "-1") == 2

    def test_without_the_list_nothing_is_deleted(self, capsys):
        api = _Api([_checked(1, "a", 5)])

        def refused(method, url):
            return (403, {"message": "no"}) if "/pulls?" in url else api(method, url)

        assert _main(refused, "--keep-latest", "0", "--apply") == 1
        assert api.deleted == []
        assert "listing pull requests failed (HTTP 403)" in capsys.readouterr().err

    def test_the_evidence_is_a_workflow_of_this_repository(self):
        root = Path(__file__).resolve().parents[3]
        assert (root / ".github/workflows" / prune.EVIDENCE).is_file()
