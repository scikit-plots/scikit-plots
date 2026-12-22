"""Tests for ``check_note_links.py``: descriptions agree with the change."""

from __future__ import annotations

import json
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"
tool = runpy.run_path(str(TOOLS / "check_note_links.py"))
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")

A = "upcoming_changes/tools/ci/a.md"
B = "upcoming_changes/scikitplot/corpus/b.md"


@pytest.fixture
def root(tmp_path):
    for path in (A, B, "upcoming_changes/README.md"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("---\nstatus: open\n---\n", encoding="utf-8")
    return tmp_path


def run(root, body, changes):
    links, problems = tool["parse_links"](body)
    return links, problems + tool["check"](links, tool["parse_changes"](changes), root)


class TestParseLinks:
    def test_forms_accepted(self):
        body = (
            f"Text.\n\nCloses note: {A}\n- narrows NOTE: `{B}`\r\n"
            f"* Closes note:   {A}  \n"
        )
        assert tool["parse_links"](body) == ({B: "narrows", A: "closes"}, [])

    def test_mentions_without_the_keyword_are_not_links(self):
        assert tool["parse_links"](f"See {A}; this closes the note {B}.") == ({}, [])

    @pytest.mark.parametrize(
        "path",
        ["", "upcoming_changes/README.md", "upcoming_changes/TEMPLATE.md",
         "docs/a.md", "upcoming_changes/a.txt", f"{A} and {B}", "upcoming_changes/"],
    )
    def test_a_line_without_one_note_is_a_problem(self, path):
        links, problems = tool["parse_links"](f"Closes note: {path}\n")
        assert links == {}
        assert len(problems) == 1 and "not a note under upcoming_changes/" in problems[0]

    def test_closed_and_narrowed_is_a_problem(self):
        _, problems = tool["parse_links"](f"Closes note: {A}\nNarrows note: {A}\n")
        assert problems == [f"{A} is both closed and narrowed; choose one"]


class TestParseChanges:
    def test_nul_and_tab_forms_agree(self):
        nul = f"M\0{A}\0D\0{B}\0R087\0x.py\0y.py\0C100\0p\0q\0T\0t\0A\0n\0"
        tab = f"M\t{A}\nD\t{B}\nR087\tx.py\ty.py\nC100\tp\tq\nT\tt\nA\tn\n"
        expected = {A: "M", B: "D", "x.py": "D", "y.py": "A", "q": "A", "t": "M", "n": "A"}
        assert tool["parse_changes"](nul) == tool["parse_changes"](tab) == dict(
            sorted(expected.items())
        )

    @pytest.mark.parametrize("text", ["X\0a\0", "R100\0only-one\0", "Mx\0a\0", "M\0"])
    def test_unreadable_entries_are_refused(self, text):
        with pytest.raises(ValueError, match="unreadable change entry"):
            tool["parse_changes"](text)

    def test_empty_change(self):
        assert tool["parse_changes"]("") == {}


class TestCheck:
    def test_closed_and_deleted_passes(self, root):
        (root / A).unlink()
        assert run(root, f"Closes note: {A}", f"D\0{A}\0") == ({A: "closes"}, [])

    @pytest.mark.parametrize(("changes", "found"), [("", "does not touch it"),
                                                    (f"M\0{A}\0", "keeps it")])
    def test_closed_but_kept_fails(self, root, changes, found):
        _, problems = run(root, f"Closes note: {A}", changes)
        assert problems == [f"Closes note: {A}: the pull request {found}; delete it"]

    def test_narrowed_and_edited_passes(self, root):
        assert run(root, f"Narrows note: {B}", f"M\0{B}\0")[1] == []

    @pytest.mark.parametrize("changes", ["", f"D\0{B}\0", f"A\0{B}\0"])
    def test_narrowed_but_not_edited_fails(self, root, changes):
        if changes.startswith("D"):
            (root / B).unlink()
        _, problems = run(root, f"Narrows note: {B}", changes)
        assert any("must edit the note and keep it" in p for p in problems)

    def test_a_missing_narrowed_note_is_named(self, root):
        missing = "upcoming_changes/tools/ci/typo.md"
        assert run(root, f"Narrows note: {missing}", "")[1] == [
            f"Narrows note: {missing}: no such note"
        ]

    def test_a_deleted_note_needs_a_closes_line(self, root):
        _, problems = run(root, "", f"D\0{A}\0D\0upcoming_changes/README.md\0D\0x.md\0")
        assert problems == [
            f"{A} is deleted: add 'Closes note: {A}' to the description"
        ]

    def test_a_renamed_note_is_neither_closed_nor_narrowed(self, root):
        new = "upcoming_changes/tools/ci/a2.md"
        _, problems = run(root, f"Narrows note: {new}", f"R100\0{A}\0{new}\0")
        assert f"{A} is deleted: add 'Closes note: {A}' to the description" in problems
        assert any(p.startswith(f"Narrows note: {new}:") for p in problems)


class TestMain:
    def test_event_file_and_exit_codes(self, root, capsys):
        event = root / "event.json"
        event.write_text(json.dumps({"pull_request": {"body": f"Closes note: {A}"}}))
        changes = root / "changes.txt"
        changes.write_text(f"D\t{A}\n")
        argv = ["--event", str(event), "--changes", str(changes), "--root", str(root)]
        assert tool["main"](argv) == 0
        assert capsys.readouterr().out == f"closed: {A}\nnarrowed: (none)\n"
        changes.write_text("")
        assert tool["main"](argv + ["--json"]) == 1
        report = json.loads(capsys.readouterr().out)
        assert report["problems"] == [
            f"Closes note: {A}: the pull request does not touch it; delete it"
        ]

    def test_an_empty_body_is_no_link(self, root):
        event = root / "event.json"
        event.write_text(json.dumps({"pull_request": {"body": None}}))
        changes = root / "changes.txt"
        changes.write_text("")
        assert tool["main"](["--event", str(event), "--changes", str(changes)]) == 0

    @pytest.mark.parametrize("content", ["{", "[]", '{"push": {}}'])
    def test_bad_event_is_refused(self, root, capsys, content):
        event = root / "event.json"
        event.write_text(content)
        changes = root / "changes.txt"
        changes.write_text("")
        assert tool["main"](["--event", str(event), "--changes", str(changes)]) == 2
        assert capsys.readouterr().err.startswith("check_note_links: ")

    @needs_git
    def test_git_diff_reads_the_change(self, root, capsys):
        def git(*args):
            subprocess.run(["git", "-C", str(root), "-c", "user.name=t",
                            "-c", "user.email=t@t", *args],
                           check=True, capture_output=True)

        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "base")
        git("rm", "-q", A)
        (root / B).write_text("---\nstatus: open\n---\nnarrowed\n", encoding="utf-8")
        git("commit", "-q", "-am", "change")
        body = root / "body.md"
        body.write_text(f"Closes note: {A}\nNarrows note: {B}\n")
        argv = ["--body-file", str(body), "--git-diff", "HEAD^1", "--root", str(root)]
        assert tool["main"](argv) == 0
        body.write_text(f"Narrows note: {B}\n")
        assert tool["main"](argv) == 1
        assert "is deleted: add 'Closes note:" in capsys.readouterr().out

    def test_git_diff_of_an_unknown_revision_is_refused(self, root, capsys):
        body = root / "body.md"
        body.write_text("")
        code = tool["main"](["--body-file", str(body), "--git-diff", "no-such-rev",
                             "--root", str(root)])
        assert code == 2
        assert "check_note_links: " in capsys.readouterr().err


class TestUnnamedRemovals:
    """A pull request says so when it removes protected files, or many."""

    W = ".github/workflows/a.yml"

    @staticmethod
    def problems(body, *removed):
        return tool["unnamed_removals"](body, dict.fromkeys(removed, "D"))

    def test_an_unnamed_workflow_is_a_problem(self):
        (one,) = self.problems("Tidy up.", self.W, "docs/a.md")
        assert "Removes: .github/workflows/a.yml" in one

    @pytest.mark.parametrize("line", ["Removes: {}", "- removes: `{}`", "* REMOVES:  {} \r"])
    def test_a_named_one_is_not(self, line):
        assert self.problems("Why\n" + line.format(self.W) + "\nmore", self.W) == []
        assert self.problems(line.format(".github/workflows/"), self.W) == []

    @pytest.mark.parametrize("name", [".github/workflows", ".github/workflows/b.yml", "", "."])
    def test_a_folder_needs_its_slash_and_another_file_does_not_count(self, name):
        assert len(self.problems(f"Removes: {name}", self.W)) == 1

    def test_changed_and_added_files_are_not_removed(self):
        assert tool["unnamed_removals"]("", {self.W: "M", ".github/b.yml": "A"}) == []

    def test_many_files_are_named_by_folder(self):
        many = [f"old/{number}.py" for number in range(51)]
        assert self.problems("", *many[:50]) == []
        assert "51 files" in self.problems("", *many)[0]
        assert self.problems("Removes: old/", *many) == []

    @needs_git
    def test_the_branch_of_2026_12_22_is_refused(self, tmp_path):
        """A test branch without workflows was merged as pull request 1318."""
        def git(*args):
            subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                           check=True, capture_output=True)

        workflows = tmp_path / ".github/workflows"
        workflows.mkdir(parents=True)
        for name in "ab":
            (workflows / f"{name}.yml").write_text(name, encoding="utf-8")
        git("init", "-q")
        git("add", "-A")
        git("commit", "-qm", "all")
        (workflows / "a.yml").unlink()
        (workflows / "b.yml").unlink()
        (workflows / "try.yml").write_text("try", encoding="utf-8")
        git("add", "-A")
        git("commit", "-qm", "experiment")
        body = tmp_path / "body.md"
        body.write_text("Claims: none\n", encoding="utf-8")
        call = ["--body-file", str(body), "--git-diff", "HEAD^1", "--root", str(tmp_path)]
        assert tool["main"](call) == 1
        body.write_text("Removes: .github/workflows/\n", encoding="utf-8")
        assert tool["main"](call) == 0
