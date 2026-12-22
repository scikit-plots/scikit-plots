# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``tools/maint_tools/ci_run_policy.py``, and the gate on the repository's workflows."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("ci_run_policy", ROOT / "tools/maint_tools/ci_run_policy.py")
crp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(crp)

KINDS = {
    "newest": {"means": "m", "group": "N", "cancel": "true", "closed": True},
    "quick": {"means": "m", "group": "Q", "cancel": "true", "closed": False},
    "every-run": {"means": "m", "group": "R", "cancel": "false", "closed": False},
    "own": {"means": "m"},
}


def workflow(on, job="    if: github.event.action != 'closed'\n", between=""):
    return f"name: x\n\non:\n{on}\n{between}permissions: {{}}\n\njobs:\n  one:\n{job}    runs-on: ubuntu-latest\n    steps: []\n"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / ".github/workflows").mkdir(parents=True)
    (tmp_path / ".github/ci").mkdir()

    def make(files, rows=None, **changes):
        for name, text in files.items():
            (tmp_path / ".github/workflows" / name).write_text(text, encoding="utf-8")
        policy = {"contract": crp.CONTRACT, "kinds": KINDS, "default": "newest", "workflows": rows or {}, **changes}
        (tmp_path / ".github/ci/run_policy.json").write_text(json.dumps(policy), encoding="utf-8")
        return ["--root", str(tmp_path)]

    make.read = lambda name: (tmp_path / ".github/workflows" / name).read_text(encoding="utf-8")
    return make


def test_the_repository_follows_its_policy(capsys):
    assert crp.main(["check"]) == 0, capsys.readouterr().out


def test_coverage_is_never_stopped():
    text = (ROOT / ".github/workflows/ci_codecov_test_coverage.yml").read_text(encoding="utf-8")
    assert "group: ${{ github.workflow }}-${{ github.run_id }}\n  cancel-in-progress: false\n" in text
    assert "closed" not in crp.pull_request_types(text.split("\n"))


def test_forks_and_manual_runs_have_groups_of_their_own():
    group = crp.load_policy(ROOT)["kinds"]["newest"]["group"]
    assert "github.event_name" in group  # a manual or weekly run on main must not stop a push to main
    assert "github.event.pull_request.number" in group  # two forks can both open one from "main"
    assert "head_ref" not in group


class TestWrite:
    def test_a_new_workflow_gets_the_default_and_a_second_run_changes_nothing(self, repo):
        where = repo({"a.yml": workflow("  pull_request:\n  push:\n    branches: [main]\n")})
        assert crp.main([*where, "check"]) == 1
        assert crp.main([*where, "write"]) == 0
        once = repo.read("a.yml")
        assert "concurrency:\n  group: N\n  cancel-in-progress: true\n" in once
        assert "  pull_request:\n    types: [opened, synchronize, reopened, closed]" in once
        assert crp.main([*where, "write"]) == 0
        assert repo.read("a.yml") == once

    def test_an_old_block_is_replaced_and_its_neighbours_stay(self, repo):
        old = "concurrency:\n  # why\n  group: old\n\n  cancel-in-progress: false\n\n# About the permissions.\n"
        where = repo({"a.yml": workflow("  push:\n", between=old)})
        assert crp.main([*where, "write"]) == 0
        text = repo.read("a.yml")
        assert text.count("concurrency:") == 1
        assert "old" not in text
        assert "# About the permissions.\npermissions: {}" in text

    @pytest.mark.parametrize("types", ["    types: [opened, edited]\n", "    types: [opened, edited, closed]\n"])
    def test_types_that_are_named_are_kept(self, repo, types):
        where = repo({"a.yml": workflow("  pull_request:\n    paths: ['a/**']\n" + types + "  issues:\n    types: [opened]\n")})
        assert crp.main([*where, "write"]) == 0
        text = repo.read("a.yml")
        assert "types: [opened, edited, closed]" in text
        assert "  issues:\n    types: [opened]\n" in text

    def test_types_of_another_trigger_are_not_touched(self, repo):
        where = repo({"a.yml": workflow("  pull_request:\n  issues:\n    types: [opened]\n")})
        assert crp.main([*where, "write"]) == 0
        assert "  issues:\n    types: [opened]\n" in repo.read("a.yml")

    def test_what_only_people_start_is_left_alone(self, repo):
        text = workflow("  workflow_dispatch:\n  workflow_call:\n")
        where = repo({"a.yml": text})
        assert crp.main([*where, "write"]) == 0
        assert repo.read("a.yml") == text


class TestCheck:
    @pytest.mark.parametrize(
        ("job", "said"),
        [
            ("", True),
            ("    if: github.repository == 'a/b'\n", True),
            ("    if: >-\n      github.repository == 'a/b' &&\n      github.event.action != 'closed'\n", False),
            ("    if: github.event_name == 'workflow_dispatch'\n", False),
            ("    if: github.event_name == 'pull_request'\n", True),
            ("    needs: zero\n", False),
            ("    needs: zero\n    if: always()\n", True),
            ("    needs: zero\n    if: ${{ !cancelled() }}\n", True),
            ("    # if: github.event.action != 'closed'\n", True),
            ("    if: true  # github.event.action != 'closed'\n", True),
        ],
    )
    def test_a_job_that_would_run_for_a_closed_pull_request(self, repo, capsys, job, said):
        where = repo({"a.yml": workflow("  pull_request:\n", job)})
        crp.main([*where, "write"])
        capsys.readouterr()
        assert crp.main([*where, "check"]) == int(said)
        assert ("job 'one' would run" in capsys.readouterr().out) == said

    @pytest.mark.parametrize(("old", "new"), [("group: N", "group: other"), ("progress: true", "progress: false")])
    def test_a_block_changed_by_hand_is_named(self, repo, capsys, old, new):
        where = repo({"a.yml": workflow("  push:\n")})
        assert crp.main([*where, "write"]) == 0
        repo({"a.yml": repo.read("a.yml").replace(old, new)})
        assert crp.main([*where, "check"]) == 1
        assert "a.yml: the concurrency block is not the one of kind 'newest'" in capsys.readouterr().out

    def test_a_kind_that_runs_to_the_end_must_not_listen_to_closed(self, repo, capsys):
        on = "  pull_request:\n    types: [opened, closed]\n"
        where = repo({"a.yml": workflow(on)}, {"a.yml": {"kind": "every-run", "why": "w"}})
        crp.main([*where, "write"])
        assert "must not have the pull-request type 'closed'" in capsys.readouterr().out

    def test_own_needs_a_block(self, repo):
        row = {"a.yml": {"kind": "own", "why": "w"}}
        assert crp.main([*repo({"a.yml": workflow("  push:\n")}, row), "check"]) == 1
        kept = workflow("  push:\n", between="concurrency: mine\n\n")
        where = repo({"a.yml": kept}, row)
        assert crp.main([*where, "write"]) == 0
        assert repo.read("a.yml") == kept

    @pytest.mark.parametrize(
        "changes",
        [
            {"rows": {"a.yml": {"kind": "every-run"}}},
            {"rows": {"a.yml": {"kind": "other", "why": "w"}}},
            {"rows": {"gone.yml": {"kind": "quick"}}},
            {"contract": "x"},
            {"default": "own"},
        ],
    )
    def test_a_wrong_policy_is_refused(self, repo, changes, capsys):
        where = repo({"a.yml": workflow("  push:\n")}, changes.pop("rows", None), **changes)
        assert crp.main([*where, "check"]) == 2
        assert "run_policy.json" in capsys.readouterr().err

    def test_triggers_in_another_form_are_named(self, repo, capsys):
        where = repo({"a.yml": "on: [push]\njobs:\n"})
        assert crp.main([*where, "check"]) == 2
        assert "a.yml: write the triggers as a mapping" in capsys.readouterr().err

    def test_list_and_json(self, repo, capsys):
        where = repo({"a.yml": workflow("  push:\n"), "b.yml": workflow("  workflow_dispatch:\n")})
        assert crp.main([*where, "list"]) == 0
        assert capsys.readouterr().out == "newest     a.yml\nby hand    b.yml\n"
        assert crp.main([*where, "check", "--json"]) == 1
        assert json.loads(capsys.readouterr().out)["b.yml"] == {"kind": None, "problems": []}
