"""Tests for the start-of-chat and delivery tools (``orient.py``, ``deliver.py``)."""

from __future__ import annotations

import os
import runpy
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")

TOOLS = Path(__file__).resolve().parent.parent / "tools"
orient = runpy.run_path(str(TOOLS / "orient.py"))
deliver = runpy.run_path(str(TOOLS / "deliver.py"))

_TEMPLATE = """# start

## FILL IN

- Pull request number for new fragments: `42`
- Task for this chat: `continue`
- Notes I am deferring (do not work on them unless I name them):
  - `upcoming_changes/a/later.md`
- Decisions I have already taken (do not reopen them):
  - none

## 1. Who I am
"""


def _note(path: Path, status: str, title: str = "T") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'---\ntitle: "{title}"\nstatus: {status}\n---\n\nbody\n', encoding="utf-8"
    )


@pytest.fixture
def checkout(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude/new-chat-template.md").write_text(_TEMPLATE, encoding="utf-8")
    for name in (
        "AGENTS.md",
        "maintenances/MAINTAINING.md",
        "maintenances/_repo/_maintenance/FRESH_CHAT_HANDOFF.md",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("# doc\n", encoding="utf-8")
    (tmp_path / ".claude/init").write_text(
        "- `.claude/new-chat-template.md` - start\n- `python -B x/orient.py` - run\n"
        "- `maintenances/<area>/MAINTAINING.md` - pattern\n",
        encoding="utf-8",
    )
    _note(tmp_path / "upcoming_changes/a/later.md", "open", "Later")
    _note(tmp_path / "upcoming_changes/a/now.md", "open", "Now")
    _note(tmp_path / "upcoming_changes/a/done.md", "promoted")
    _note(tmp_path / "upcoming_changes/a/wait.md", "blocked", "Wait")
    (tmp_path / "upcoming_changes/README.md").write_text(
        "status: open\n", encoding="utf-8"
    )
    frag = tmp_path / "docs/source/whats_new/upcoming_changes/sec"
    frag.mkdir(parents=True)
    (frag / "42.fix.rst").write_text("- x\n", encoding="utf-8")
    (frag / "41.fix.rst").write_text("- y\n", encoding="utf-8")
    area = tmp_path / "maintenances/demo"
    (area / "_maintenance").mkdir(parents=True)
    (area / "REVIEW.json").write_text(
        '{"findings": [{"id": "D-007"}, {"id": "D-012"}]}', encoding="utf-8"
    )
    (area / "_maintenance/RESUME.md").write_text(
        "# R\n\n## Next action\n\nDo the thing.\n\n## Other\n", encoding="utf-8"
    )
    return tmp_path


class TestOrient:
    def test_next_ids_keep_each_series_and_its_padding(self):
        assert orient["next_ids"](["CP-9", "CP-119", "LOG-FMT-001", "x"]) == {
            "CP-": "CP-120",
            "LOG-FMT-": "LOG-FMT-002",
        }

    def test_state_reads_only_the_checkout(self, checkout):
        report = orient["state"](checkout)
        assert report["pr"] == "42"
        assert report["open_notes"] == [
            {
                "path": "upcoming_changes/a/later.md",
                "title": "Later",
                "status": "open",
                "deferred": True,
                "decision": "",
            },
            {
                "path": "upcoming_changes/a/now.md",
                "title": "Now",
                "status": "open",
                "deferred": False,
                "decision": "",
            },
            {
                "path": "upcoming_changes/a/wait.md",
                "title": "Wait",
                "status": "blocked",
                "deferred": False,
                "decision": "",
            },
        ]
        assert report["fragments"] == ["sec/42.fix.rst"]
        assert report["areas"] == [
            {
                "area": "demo",
                "findings": 2,
                "ledger_ids": 0,
                "next_ids": {"D-": "D-013"},
                "next_action": "Do the thing.",
            }
        ]
        assert report["problems"] == []

    def test_pr_override_and_deterministic_output(self, checkout):
        first = orient["render"](orient["state"](checkout, "41"))
        assert "sec/41.fix.rst" in first
        assert first == orient["render"](orient["state"](checkout, "41"))

    def test_fragments_under_another_number_are_reported(self, checkout):
        problems = orient["state"](checkout, "43")["problems"]
        assert any(
            "no fragments are filed under 43, but some are under 41 (1), 42 (1)" in p
            for p in problems
        )
        assert not any(
            "no fragments" in p for p in orient["state"](checkout)["problems"]
        )

    def test_problems_are_reported_not_raised(self, checkout):
        (checkout / "upcoming_changes/a/later.md").unlink()
        (checkout / "maintenances/demo/REVIEW.json").write_text("{", encoding="utf-8")
        problems = orient["state"](checkout)["problems"]
        assert any("deferred note not found" in p for p in problems)
        assert any("REVIEW.json" in p for p in problems)

    def test_a_moved_path_is_reported_once_per_document(self, checkout):
        init = checkout / ".claude/init"
        init.write_text(
            init.read_text(encoding="utf-8")
            + "- `docs/gone.md` and `python -B tools/gone.py --x`\n",
            encoding="utf-8",
        )
        dead = orient["dead_paths"](checkout)
        assert ".claude/init: docs/gone.md" in dead
        assert ".claude/init: tools/gone.py" in dead
        assert not any("<area>" in one for one in dead)
        assert any(
            "dead path in .claude/init: docs/gone.md" in p
            for p in orient["state"](checkout)["problems"]
        )

    def test_a_missing_read_order_document_is_reported(self, checkout):
        (checkout / "AGENTS.md").unlink()
        assert "AGENTS.md: (the document itself)" in orient["dead_paths"](checkout)

    def test_the_real_read_order_names_only_existing_paths(self):
        root = orient["repository_root"](Path(__file__).resolve())
        assert orient["dead_paths"](root) == []

    def test_without_a_number_the_next_one_is_derived(self, checkout):
        (checkout / ".claude/new-chat-template.md").unlink()
        report = orient["state"](checkout)
        # Fragments are filed under 41 and 42; no git history here.
        assert (report["pr"], report["pr_source"]) == ("43", "derived")
        assert not any("no fragments" in p for p in report["problems"])
        assert orient["render"](report).startswith("pull request: 43 (derived")

    def test_auto_in_the_template_derives_the_number(self, checkout):
        template = checkout / ".claude/new-chat-template.md"
        template.write_text(
            template.read_text(encoding="utf-8").replace("`42`", "`auto`"),
            encoding="utf-8",
        )
        report = orient["state"](checkout)
        assert (report["pr"], report["pr_source"]) == ("43", "derived")

    def test_an_explicit_number_wins(self, checkout):
        assert orient["state"](checkout)["pr_source"] == "template"
        report = orient["state"](checkout, "7")
        assert (report["pr"], report["pr_source"]) == ("7", "--pr")
        assert orient["state"](checkout, "auto")["pr"] == "43"

    def test_nothing_known_asks_for_a_number(self, checkout):
        (checkout / ".claude/new-chat-template.md").unlink()
        shutil.rmtree(checkout / "docs")
        report = orient["state"](checkout)
        assert report["pr"] is None
        assert any("pull request number" in p for p in report["problems"])

    @needs_git
    def test_merged_subjects_count(self, checkout):
        import subprocess

        def git(*args):
            subprocess.run(
                ["git", "-C", str(checkout), *args],
                check=True,
                capture_output=True,
            )

        git("init", "-q")
        git(
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "fix: something (#120)",
        )
        (checkout / ".claude/new-chat-template.md").unlink()
        assert orient["state"](checkout)["pr"] == "121"

    @needs_git
    def test_a_merged_number_is_a_problem(self, checkout):
        import subprocess

        subprocess.run(
            ["git", "-C", str(checkout), "init", "-q"], check=True, capture_output=True
        )
        subprocess.run(
            ["git", "-C", str(checkout), "-c", "user.name=t", "-c", "user.email=t@t",
             "commit", "-q", "--allow-empty", "-m", "fix: the template PR (#42)"],
            check=True,
            capture_output=True,
        )
        report = orient["state"](checkout)
        assert any("pull request 42 is already merged" in p for p in report["problems"])
        assert report["warnings"] == []

    def test_own_fragments_never_warn(self, checkout):
        # Template says 42 and 42.fix.rst is filed: the normal case.
        report = orient["state"](checkout)
        assert (report["problems"], report["warnings"]) == ([], [])
        assert "warnings:" not in orient["render"](report)

    def test_a_lower_fixed_number_warns_but_does_not_fail(self, checkout):
        report = orient["state"](checkout, "41")
        assert report["problems"] == []
        assert report["warnings"] == [
            "pull request 41 is below the highest known number 42 (next derived:"
            " 43): stale unless it is still open; prefer `auto` in the template"
        ]
        assert "\nwarnings:\n  pull request 41" in orient["render"](report)
        assert orient["main"](["--pr", "41", "--root", str(checkout)]) == 0

    @pytest.mark.parametrize("value", ["#42", "", "042", "0", "forty"])
    def test_a_malformed_template_line_is_reported(self, checkout, value):
        template = checkout / ".claude/new-chat-template.md"
        template.write_text(
            template.read_text(encoding="utf-8").replace("`42`", f"`{value}`"),
            encoding="utf-8",
        )
        report = orient["state"](checkout)
        assert any("write a number or `auto`" in p for p in report["problems"])
        assert (report["pr"], report["pr_source"]) == ("43", "derived")

    def test_a_malformed_pr_argument_is_refused(self, checkout, capsys):
        with pytest.raises(SystemExit) as raised:
            orient["main"](["--pr", "4x2", "--root", str(checkout)])
        assert raised.value.code == 2
        assert "--pr must be a number or 'auto'" in capsys.readouterr().err
        problems = orient["state"](checkout, "4x2")["problems"]
        assert "pull request number `4x2` is not a number" in problems

    def test_pr_checks_cases(self):
        check = orient["pr_checks"]
        assert check("43", "44", [40]) == ([], [])
        assert check("44", "44", []) == ([], [])
        assert check("40", "44", [40])[0] != []
        assert check("42", "44", [])[1] != []
        assert check("42", None, []) == ([], [])


class TestDeclaredIdSeries:
    @staticmethod
    def _declare(checkout, area, value):
        folder = checkout / "maintenances" / area
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "MAINTENANCE.json").write_text(value, encoding="utf-8")

    def test_record_ids_match_whole_tokens_and_keep_padding(self):
        text = "CX-05, CX-46 to CX-53 (CX-16 (a)); XCX-99 CX-7b UTF-8 CX-"
        assert orient["record_ids"]([text, "no ids"], "CX-") == [
            "CX-05",
            "CX-16",
            "CX-46",
            "CX-53",
        ]

    def test_a_declared_series_is_counted_from_notes_and_ledgers(self, checkout):
        self._declare(checkout, "demo", '{"finding_id_series": ["D-", "X-"]}')
        (checkout / "maintenances/demo/todo").mkdir()
        (checkout / "maintenances/demo/todo/todo.md").write_text(
            "D-012 again, D-019 open, X-3, UTF-8, SHA-256\n", encoding="utf-8"
        )
        _note(checkout / "upcoming_changes/a/x.md", "open", "X-4 (X-04)")
        report = orient["state"](checkout)
        (demo,) = report["areas"]
        # D-012 is also in REVIEW.json: counted once; the maximum wins.
        assert (demo["findings"], demo["ledger_ids"]) == (2, 3)
        assert demo["next_ids"] == {"D-": "D-020", "X-": "X-05"}
        assert "demo: 2 findings + 3 ids in notes and ledgers; next D-020, X-05" in (
            orient["render"](report)
        )
        assert report["problems"] == []

    def test_an_area_with_only_a_manifest_is_listed(self, checkout):
        self._declare(checkout, "ledger", '{"finding_id_series": ["LG-"]}')
        _note(checkout / "upcoming_changes/a/lg.md", "open", "LG-7")
        report = orient["state"](checkout)
        (ledger,) = [a for a in report["areas"] if a["area"] == "ledger"]
        assert (ledger["findings"], ledger["ledger_ids"]) == (0, 1)
        assert ledger["next_ids"] == {"LG-": "LG-8"}
        rendered = orient["render"](report)
        assert "  ledger: 0 findings + 1 ids in notes and ledgers; next LG-8\n" in rendered

    def test_undeclared_tokens_are_not_ids(self, checkout):
        (checkout / "maintenances/demo/notes.md").write_text(
            "UTF-8 CX-99\n", encoding="utf-8"
        )
        (demo,) = orient["state"](checkout)["areas"]
        assert demo["next_ids"] == {"D-": "D-013"}

    def test_a_series_declared_twice_is_a_problem(self, checkout):
        self._declare(checkout, "demo", '{"finding_id_series": ["D-"]}')
        self._declare(checkout, "other", '{"finding_id_series": ["D-"]}')
        problems = orient["state"](checkout)["problems"]
        assert "id series D- is declared by both demo and other" in problems

    @pytest.mark.parametrize(
        "value", ['{"finding_id_series": "D-"}', '{"finding_id_series": ["d-"]}',
                  '{"finding_id_series": ["D"]}', '{"finding_id_series": [1]}',
                  '{"finding_id_series": []}']
    )
    def test_a_malformed_declaration_is_a_problem(self, checkout, value):
        self._declare(checkout, "demo", value)
        problems = orient["state"](checkout)["problems"]
        assert any("finding_id_series must be a non-empty list" in p for p in problems)

    def test_an_unreadable_manifest_is_a_problem(self, checkout):
        self._declare(checkout, "demo", "{")
        problems = orient["state"](checkout)["problems"]
        assert any(p.startswith("maintenances/demo/MAINTENANCE.json:") for p in problems)

    def test_the_real_corpus_series_is_found(self):
        root = orient["repository_root"](Path(__file__).resolve())
        problems = []
        (corpus,) = [a for a in orient["areas"](root, problems) if a["area"] == "corpus"]
        assert problems == []
        assert int(corpus["next_ids"]["CX-"][3:]) > 55


def _open_prs(checkout, prs):
    import json

    path = checkout / "open-prs.json"
    path.write_text(json.dumps(prs), encoding="utf-8")
    return path


def _busy_note(checkout):
    (checkout / "upcoming_changes/b").mkdir(parents=True)
    (checkout / "upcoming_changes/b/busy.md").write_text(
        '---\ntitle: "Busy"\nstatus: open\narea: "src/x"\n---\n\nbody\n',
        encoding="utf-8",
    )


_PRS = [
    {"number": 50, "title": "fix", "body": "Closes `upcoming_changes/a/now.md`.",
     "files": []},
    {"number": 51, "title": "other", "body": "", "files": ["src/x/y.py"]},
    {"number": 52, "title": "deferred work", "body": "upcoming_changes/a/later.md",
     "files": []},
]


class TestOpenPullRequests:
    """--open-prs FILE / --github: numbers in use and notes being worked on."""

    def test_a_note_that_waits_for_a_decision_is_marked(self, checkout):
        note = checkout / "upcoming_changes/a/now.md"
        text = note.read_text(encoding="utf-8")
        note.write_text(text.replace("status: open", 'status: open\ndecision: "Which one stays?"'), encoding="utf-8")
        report = orient["state"](checkout)
        assert [n["decision"] for n in report["open_notes"]] == ["", "Which one stays?", ""]
        assert "  upcoming_changes/a/now.md (waits for a decision)\n" in orient["render"](report)

    def test_a_byte_that_is_no_text_stops_nothing(self, checkout):
        note = checkout / "upcoming_changes/a/now.md"
        note.write_bytes(note.read_bytes() + b"caf\xe9\n")
        assert "upcoming_changes/a/now.md" in [n["path"] for n in orient["state"](checkout)["open_notes"]]

    def test_default_output_has_no_pull_request_fields(self, checkout):
        report = orient["state"](checkout)
        assert all(set(n) == {"path", "title", "status", "deferred", "decision"}
                   for n in report["open_notes"])
        assert "open_prs" not in report

    def test_open_numbers_raise_the_derived_number(self, checkout):
        report = orient["state"](checkout, "auto", open_prs=_PRS)
        assert (report["pr"], report["pr_source"]) == ("53", "derived")
        assert report["open_prs"] == [50, 51, 52]

    def test_the_highest_used_number_wins(self, checkout):
        report = orient["state"](checkout, "auto", open_prs=[], highest=70)
        assert report["pr"] == "71"
        low = orient["state"](checkout, "auto", open_prs=[], highest=5)
        assert low["pr"] == "43"  # fragments 41, 42 still count

    def test_claimed_and_busy_notes_are_marked(self, checkout):
        _busy_note(checkout)
        report = orient["state"](checkout, "auto", open_prs=_PRS)
        notes = {n["path"]: n for n in report["open_notes"]}
        assert notes["upcoming_changes/a/now.md"]["claimed_by"] == [50]
        assert notes["upcoming_changes/b/busy.md"]["busy_with"] == [51]
        # A deferred note is not offered, so it is not marked either.
        assert notes["upcoming_changes/a/later.md"]["claimed_by"] == []
        text = orient["render"](report)
        assert "  upcoming_changes/a/now.md (claimed #50)\n" in text
        assert "  upcoming_changes/b/busy.md (busy #51)\n" in text
        assert "  upcoming_changes/a/later.md (deferred)\n" in text
        assert "open pull requests: #50, #51, #52\n" in text

    def test_a_pull_request_from_outside_marks_no_note(self, checkout, capsys):
        """Its number is used all the same, so the next one is counted after it."""
        import json

        _busy_note(checkout)
        path = _open_prs(checkout, [{**one, "author_association": who} for one, who in zip(_PRS, ("NONE", "MEMBER", "NONE"))])
        assert orient["main"](["--pr", "auto", "--open-prs", str(path), "--root", str(checkout), "--json"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert (report["pr"], report["open_prs"]) == ("53", [50, 51, 52])
        marks = {n["path"]: (n["claimed_by"], n["busy_with"]) for n in report["open_notes"]}
        assert marks["upcoming_changes/a/now.md"] == ([], [])
        assert marks["upcoming_changes/b/busy.md"] == ([], [51])

    def test_an_open_fixed_number_does_not_warn(self, checkout):
        report = orient["state"](checkout, "41", open_prs=[{**_PRS[0], "number": 41},
                                                           _PRS[1]])
        assert report["warnings"] == []
        stale = orient["state"](checkout, "40", open_prs=_PRS[1:2])
        assert any("pull request 40 is below" in w for w in stale["warnings"])

    def test_main_reads_an_open_prs_file(self, checkout, capsys):
        path = _open_prs(checkout, _PRS)
        assert orient["main"](["--pr", "auto", "--open-prs", str(path),
                               "--root", str(checkout), "--json"]) == 0
        import json

        assert json.loads(capsys.readouterr().out)["pr"] == "53"

    @pytest.mark.parametrize("text", ["{", '{"number": 1}', '[{"title": "x"}]',
                                      '[{"number": "7", "title": "", "body": "",'
                                      ' "files": []}]', "5",
                                      '[{"number": -3}]',
                                      '[{"number": 7, "files": "a.py"}]',
                                      '[{"number": 7, "author_association": 1}]'])
    def test_a_malformed_open_prs_file_is_refused(self, checkout, capsys, text):
        path = checkout / "open-prs.json"
        path.write_text(text, encoding="utf-8")
        assert orient["main"](["--open-prs", str(path), "--root", str(checkout)]) == 2
        assert "orient: --open-prs" in capsys.readouterr().err

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX fake gh script")
    def test_github_uses_gh_and_the_highest_used_number(
        self, checkout, tmp_path_factory, monkeypatch, capsys
    ):
        import json

        bin_dir = tmp_path_factory.mktemp("bin")
        log = bin_dir / "calls.log"
        answers = {
            "issues?": [{"number": 60}],
            "pulls?state=open": [[{"number": 55, "title": "t",
                                   "body": "upcoming_changes/a/now.md"}]],
            "/files": [[{"filename": "a.py"}]],
        }
        script = bin_dir / "gh"
        script.write_text(
            f"#!{sys.executable}\nimport json, sys\n"
            f"open({str(log)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
            f"answers = {answers!r}\n"
            "end = sys.argv[-1]\n"
            "print(json.dumps(next(v for k, v in answers.items() if k in end)))\n",
            encoding="utf-8",
        )
        script.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        code = orient["main"](["--pr", "auto", "--github", "--repo", "o/r",
                               "--root", str(checkout), "--json"])
        assert code == 0
        report = json.loads(capsys.readouterr().out)
        assert (report["pr"], report["open_prs"]) == ("61", [55])
        calls = log.read_text(encoding="utf-8").splitlines()
        assert calls[0] == ("api repos/o/r/issues?state=all&sort=created"
                            "&direction=desc&per_page=1")
        assert "--paginate" not in calls[0]

    def test_github_without_gh_is_refused(self, checkout, monkeypatch, capsys):
        monkeypatch.setenv("PATH", "")
        assert orient["main"](["--github", "--root", str(checkout)]) == 2
        assert "needs the gh command" in capsys.readouterr().err


def _trees(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    for root in (old, new):
        (root / "pkg").mkdir(parents=True)
    (old / "pkg/keep.txt").write_text("same\n", encoding="utf-8")
    (new / "pkg/keep.txt").write_text("same\n", encoding="utf-8")
    (old / "pkg/edit.txt").write_text("before\n", encoding="utf-8")
    (new / "pkg/edit.txt").write_text("after\n", encoding="utf-8")
    (old / "pkg/gone.txt").write_text("delete me\n", encoding="utf-8")
    body = "a long enough body to be detected as the same file\n" * 5
    (old / "pkg/moved_from.txt").write_text(body, encoding="utf-8")
    (new / "pkg/moved_to.txt").write_text(body, encoding="utf-8")
    (new / "pkg/new.bin").write_bytes(bytes(range(256)))
    (new / "pkg/__pycache__").mkdir()
    (new / "pkg/__pycache__/x.pyc").write_bytes(b"cache")
    return old, new


@needs_git
class TestDeliver:
    def test_delivers_adds_edits_deletes_renames_and_binaries(self, tmp_path):
        old, new = _trees(tmp_path)
        report = deliver["deliver"](old, new, "round", tmp_path / "out")
        assert report["removed"] == ["pkg/gone.txt", "pkg/moved_from.txt"]
        assert set(report["status"]) == {"A", "D", "M", "R"}
        names = zipfile.ZipFile(report["zip"]).namelist()
        assert names == [
            "REMOVED_FILES.txt",
            "pkg/edit.txt",
            "pkg/moved_to.txt",
            "pkg/new.bin",
        ]

    def test_outputs_are_byte_identical_on_a_second_run(self, tmp_path):
        old, new = _trees(tmp_path)
        one = deliver["deliver"](old, new, "r", tmp_path / "a")
        two = deliver["deliver"](old, new, "r", tmp_path / "b")
        for key in ("patch", "zip"):
            assert Path(one[key]).read_bytes() == Path(two[key]).read_bytes()

    def test_equal_trees_are_refused(self, tmp_path):
        old, _ = _trees(tmp_path)
        with pytest.raises(deliver["DeliveryError"], match="equal"):
            deliver["deliver"](old, old, "r", tmp_path / "out")

    def test_trailing_whitespace_is_refused(self, tmp_path):
        old, new = _trees(tmp_path)
        (new / "pkg/edit.txt").write_text("after   \n", encoding="utf-8")
        with pytest.raises(deliver["DeliveryError"], match="apply"):
            deliver["deliver"](old, new, "r", tmp_path / "out")

    def test_the_trees_are_left_untouched(self, tmp_path):
        old, new = _trees(tmp_path)
        before = deliver["tree_differences"](old, new)
        deliver["deliver"](old, new, "r", tmp_path / "out")
        assert deliver["tree_differences"](old, new) == before
        assert (new / "pkg/__pycache__/x.pyc").is_file()
