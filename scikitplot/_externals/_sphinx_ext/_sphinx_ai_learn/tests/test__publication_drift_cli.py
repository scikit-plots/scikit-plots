"""What changed since a draft was generated: revisions from git objects, drift lists.

Most tests build a small git repository of canonical JSON, so they run in the
library checkout too. The last test compares :func:`content_revision` with the
loader on the documentation site's real tree, and skips where there is none.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

import _learn_site
from _sphinx_ext._sphinx_ai_learn import _publication_drift_cli as drift_cli
from _sphinx_ext._sphinx_ai_learn._materialize import (
    content_revision,
    load_content_tree,
)

PREFIX = "docs/learn-ai"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _record(subject_id, title="Title"):
    return {"contract": "learn.record.v2", "record": {"id": subject_id, "title": title}}


def _section(subject_id, section_id, body):
    return {
        "contract": "learn.section.v1",
        "record_id": subject_id,
        "section": {"id": section_id, "title": section_id, "body": body},
    }


def _feedback(rating):
    return {"contract": "learn.generation-feedback.v1", "rating": rating}


class Repo:
    """A git repository whose commits are dicts of content files."""

    def __init__(self, path):
        self.path = path
        self._git("init", "-q", "-b", "main")

    def _git(self, *args):
        return subprocess.run(
            [
                "git",
                "-C",
                str(self.path),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                *args,
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def write(self, files, message="change", *, raw=None):
        for rel, value in files.items():
            target = self.path / PREFIX / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if value is None:
                target.unlink()
            else:
                target.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        for rel, text in (raw or {}).items():
            target = self.path / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        self._git("add", "-A")
        self._git("commit", "-q", "--allow-empty", "-m", message)
        return self._git("rev-parse", "HEAD")


def _revision_at(repo, commit="HEAD"):
    return content_revision(drift_cli.files_at(repo.path, commit, PREFIX))


@pytest.fixture
def repo(tmp_path):
    repo = Repo(tmp_path)
    repo.write(
        {
            "topics/a/index.json": _record("topic-a"),
            "topics/a/summary.json": _section("topic-a", "summary", "first"),
            "index.json": {"contract": "learn.page.v1", "title": "Home"},
        },
        "base",
    )
    return repo


# --- revisions from git objects ----------------------------------------------------


def test_files_at_reads_only_the_prefixs_json(repo):
    repo.write(
        {},
        "outside",
        raw={"README.md": "x", "docs/other/x.json": "{}", f"{PREFIX}/n.txt": "x"},
    )
    files = drift_cli.files_at(repo.path, "HEAD", PREFIX)
    assert sorted(files) == [
        "index.json",
        "topics/a/index.json",
        "topics/a/summary.json",
    ]
    assert json.loads(files["topics/a/summary.json"])["section"]["body"] == "first"


def test_revision_ignores_formatting_feedback_and_hidden_files(repo):
    base = _revision_at(repo)
    # Same content, other formatting: the revision is of canonical JSON.
    path = repo.path / PREFIX / "index.json"
    path.write_text('{"title":"Home","contract":"learn.page.v1"}', encoding="utf-8")
    repo.write({}, "reformat")
    assert _revision_at(repo) == base
    # Community feedback never moves the revision; hidden files are ignored.
    repo.write(
        {"topics/a/feedback/x.json": _feedback(1), ".hidden/y.json": {"a": 1}}, "fb"
    )
    assert _revision_at(repo) == base
    # Content does.
    repo.write({"topics/a/summary.json": _section("topic-a", "summary", "second")})
    assert _revision_at(repo) != base


def test_revision_refuses_json_the_loader_refuses():
    with pytest.raises(Exception, match="invalid JSON"):
        content_revision({"x.json": b'{"a": 1, "a": 2}'})


# --- drift ---------------------------------------------------------------------------


def test_drift_lists_the_records_and_sections_changed_since_the_base(repo):
    base = _revision_at(repo)
    base_commit = repo._git("rev-parse", "HEAD")
    repo.write({"topics/a/summary.json": _section("topic-a", "summary", "second")})
    repo.write(
        {
            "topics/b/index.json": _record("topic-b"),
            "topics/b/summary.json": _section("topic-b", "summary", "new"),
        }
    )
    repo.write({"topics/a/feedback/x.json": _feedback(-1)}, "feedback only")
    doc = drift_cli.drift(repo.path, PREFIX, base)
    assert (doc["found"], doc["base_commit"], doc["commits_searched"]) == (
        True,
        base_commit,
        4,
    )
    assert doc["subjects"] == ["topic-a", "topic-b"]
    assert {
        (c["subject_id"], c["section_id"], c["status"]) for c in doc["changes"]
    } == {
        ("topic-a", "summary", "changed"),
        ("topic-b", None, "added"),
        ("topic-b", "summary", "added"),
    }
    text = drift_cli.markdown(doc)
    assert "`topic-a`: summary (changed)" in text
    assert "`topic-b`: record (added), summary (added)" in text
    assert base_commit[:12] in text


def test_a_deleted_section_is_listed(repo):
    base = _revision_at(repo)
    repo.write({"topics/a/summary.json": None}, "delete")
    (change,) = drift_cli.drift(repo.path, PREFIX, base)["changes"]
    assert (change["subject_id"], change["section_id"], change["status"]) == (
        "topic-a",
        "summary",
        "deleted",
    )


def test_no_drift_when_the_catalog_has_not_moved(repo):
    doc = drift_cli.drift(repo.path, PREFIX, _revision_at(repo))
    assert doc["found"] and doc["changes"] == [] and doc["commits_searched"] == 0
    assert "None: the catalog is still at" in drift_cli.markdown(doc)


def test_an_unknown_revision_is_reported_not_guessed(repo):
    doc = drift_cli.drift(repo.path, PREFIX, "tree-" + "0" * 16)
    assert (doc["found"], doc["base_commit"], doc["changes"]) == (False, None, [])
    assert "was not found in the last 1 content commits" in drift_cli.markdown(doc)


def test_the_search_stops_at_max_commits(repo):
    base = _revision_at(repo)
    for n in range(3):
        repo.write({"topics/a/summary.json": _section("topic-a", "summary", str(n))})
    assert not drift_cli.drift(repo.path, PREFIX, base, max_commits=2)["found"]
    assert drift_cli.drift(repo.path, PREFIX, base, max_commits=4)["found"]


def test_a_commit_with_broken_json_is_skipped_not_fatal(repo):
    base = _revision_at(repo)
    repo.write({}, "broken", raw={f"{PREFIX}/topics/a/summary.json": "{not json"})
    repo.write({"topics/a/summary.json": _section("topic-a", "summary", "fixed")})
    assert drift_cli.drift(repo.path, PREFIX, base)["found"]


@pytest.mark.parametrize(
    ("prefix", "revision", "message"),
    [
        ("../docs", "tree-" + "0" * 16, "--prefix"),
        ("docs/../outside", "tree-" + "0" * 16, "--prefix"),
        ("/abs", "tree-" + "0" * 16, "--prefix"),
        ("docs/learn-ai/", "tree-" + "0" * 16, "--prefix"),
        (PREFIX, "tree-abc", "--base-revision"),
    ],
)
def test_unsafe_arguments_are_refused(repo, prefix, revision, message):
    with pytest.raises(drift_cli.DriftError, match=message):
        drift_cli.drift(repo.path, prefix, revision)


def test_command_line_prints_markdown_or_json_and_fails_cleanly(repo, capsys):
    base = _revision_at(repo)
    args = ["--repo", str(repo.path), "--prefix", PREFIX, "--base-revision", base]
    assert drift_cli.main([*args, "--markdown"]) == 0
    assert capsys.readouterr().out.startswith("### Catalog changes")
    assert drift_cli.main([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["contract"] == drift_cli.DRIFT_CONTRACT
    assert (
        drift_cli.main(
            ["--repo", str(repo.path), "--prefix", "..", "--base-revision", base]
        )
        == 1
    )
    assert "error: --prefix" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        drift_cli.main([*args, "--max-commits", "0"])


# --- the documentation site's real tree ----------------------------------------------


def test_content_revision_equals_the_loaders_revision_on_the_real_tree():
    root = _learn_site.content_root()
    files = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*.json")
    }
    assert content_revision(files) == load_content_tree(root).catalog["revision"]
