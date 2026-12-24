"""Tests of ``feedback_backup.py`` against real Git repositories in a folder."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "feedback_backup", ROOT / "tools/maint_tools/feedback_backup.py"
)
backup = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = backup
_SPEC.loader.exec_module(backup)
WORKFLOW = (ROOT / ".github/workflows/ci_feedback_backup.yml").read_text(encoding="utf-8")


class Forge:
    """The five platforms as folders; ``put`` writes a commit into one."""

    def __init__(self, folder):
        self.folder = folder

    def git(self, *args, cwd=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        for who in ("AUTHOR", "COMMITTER"):
            env[f"GIT_{who}_NAME"], env[f"GIT_{who}_EMAIL"] = "a", "a@example.invalid"
        done = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, check=True)
        return done.stdout.decode()

    def path(self, place):
        platform, _, repository = place.partition(":")
        return self.folder / platform / repository

    def make(self, place):
        path = self.path(place)
        if not path.exists():
            self.git("init", "--quiet", "--bare", str(path))
            self.git("symbolic-ref", "HEAD", "refs/heads/main", cwd=path)
        return path

    def put(self, place, files, gone=()):
        path, work = self.make(place), self.folder / "work" / place.replace(":", "/")
        if not work.exists():
            self.git("clone", "--quiet", str(path), str(work))
            self.git("symbolic-ref", "HEAD", "refs/heads/main", cwd=work)
        for name, text in files.items():
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            (work / name).write_text(text, encoding="utf-8")
        for name in gone:
            (work / name).unlink()
        self.git("add", "--all", cwd=work)
        self.git("commit", "--quiet", "-m", "x", cwd=work)
        self.git("push", "--quiet", "origin", "main", cwd=work)

    def read(self, place):
        path = self.path(place)
        names = self.git("ls-tree", "-r", "--name-only", "-z", "main", cwd=path).split("\0")
        return {n: self.git("show", f"main:{n}", cwd=path) for n in names if n}

    def commits(self, place):
        return len(self.git("rev-list", "main", cwd=self.path(place)).split())


@pytest.fixture
def forge(tmp_path, monkeypatch):
    monkeypatch.setattr(backup, "PROTOCOLS", "file")
    monkeypatch.setattr(
        backup,
        "PLATFORMS",
        {n: ((tmp_path / n).as_uri() + "/{}", "user") for n in backup.PLATFORMS},
    )
    for name in [n for n in os.environ if n.startswith("BACKUP_")]:
        monkeypatch.delenv(name)
    return Forge(tmp_path)


def call(*args, capsys=None):
    code = backup.main(["run", *args])
    return (code, capsys.readouterr()) if capsys else code


@pytest.mark.parametrize(("source", "target"), list(product(backup.PLATFORMS, repeat=2)))
def test_every_platform_copies_to_every_platform(forge, source, target):
    forge.put(f"{source}:lab/course-feedback", {"a/1.json": "one"})
    forge.make(f"{target}:lab/course-feedback-backup")
    assert call("--from", f"{source}:lab/course-feedback", "--to", target) == 0
    assert forge.read(f"{target}:lab/course-feedback-backup") == {
        f"other/{source}/lab/course-feedback/a/1.json": "one"
    }


@pytest.mark.parametrize(
    ("text", "kind", "expected"),
    [
        ("github", "feedback", "github:lab/course-feedback@main"),
        ("github", "feedback-backup", "github:lab/course-feedback-backup@main"),
        ("gitlab:people", "feedback-backup", "gitlab:people/course-feedback-backup@main"),
        ("codeberg:x/y-backup@old", "feedback-backup", "codeberg:x/y-backup@old"),
        ("gitlab:a/b/c-backup", "feedback-backup", "gitlab:a/b/c-backup@main"),
    ],
)
def test_a_name_follows_from_the_site(text, kind, expected):
    assert str(backup.name_place(text, "lab/course", kind)) == expected


@pytest.mark.parametrize(
    "text",
    ["", "svn", "github:", "github:a/b/c", "github:../x", "github:a/b@../c", "github:-a/b",
     "https://github.com/a/b", "github:a/b.git", "github:a/b@x.lock", "github:a/b;id", "github:a/b\n"],
)  # fmt: skip
def test_a_wrong_name_is_refused(text):
    if text.endswith("\n"):  # Space around the words is no error.
        assert str(backup.name_place(text)) == "github:a/b@main"
    else:
        with pytest.raises(backup.RequestError):
            backup.name_place(text, "lab/course")


@pytest.mark.parametrize("name", ["lab/course", "lab/course-feedback", "lab/x-backup-old", "lab/x-backups"])
def test_a_main_place_is_never_a_backup(name):
    with pytest.raises(backup.RequestError, match="ends in -backup"):
        backup.name_target(f"github:{name}", "lab/course")


def test_a_site_keeps_answers_in_its_docs_or_in_a_repository_of_their_own(forge, tmp_path, capsys):
    root = tmp_path / "root"
    (root / ".github/ci").mkdir(parents=True)
    (root / backup.CONFIG).write_text(
        json.dumps(
            {
                "contract": backup.CONTRACT,
                "sites": {
                    "course": {
                        "site": "github:lab/course",
                        "stores": {
                            "page-feedback": {"files": ["docs/_feedback/**"]},
                            "learn-ratings": {"from": "github", "files": ["ratings/*.json"]},
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    inside, own = backup.read_config(root / backup.CONFIG)["course"]
    assert str(inside.place) == "github:lab/course@main"
    assert str(own.place) == "github:lab/course-feedback@main"
    forge.put("github:lab/course", {"docs/_feedback/dev/1.json": "1", "docs/index.rst": "text"})
    forge.put("github:lab/course-feedback", {"ratings/2.json": "2", "README.md": "text"})
    forge.make("gitlab:lab/course-feedback-backup")
    target = backup.name_target("gitlab", inside.site)
    rows = backup.run([(inside, [target]), (own, [target])])
    assert [row.get("error") for row in rows] == [None, None]
    assert set(forge.read("gitlab:lab/course-feedback-backup")) == {
        "page-feedback/github/lab/course/docs/_feedback/dev/1.json",
        "learn-ratings/github/lab/course-feedback/ratings/2.json",
    }


MAIN, COPY = "github:lab/course-feedback", "huggingface:lab/course-feedback-backup"
ARGS = ("--from", MAIN, "--to", "huggingface")
BASE = "other/github/lab/course-feedback/"


def test_a_second_run_writes_nothing_and_a_third_only_what_is_new(forge):
    forge.put(MAIN, {"1": "a"})
    forge.make(COPY)
    assert call(*ARGS) == 0
    assert call(*ARGS) == 0
    assert forge.commits(COPY) == 1
    forge.put(MAIN, {"1": "b", "2": "c"})
    assert call(*ARGS) == 0
    assert forge.commits(COPY) == 2
    assert forge.read(COPY) == {BASE + "1": "b", BASE + "2": "c"}


def test_what_the_source_lost_stays_until_somebody_says_replace(forge, capsys):
    forge.put(MAIN, {"1": "keep", "2": "taken back"})
    forge.make(COPY)
    call(*ARGS)
    forge.put(COPY, {"assistant/x": "of another store"})
    forge.put(MAIN, {}, gone=["2"])
    assert call(*ARGS) == 0
    assert BASE + "2" in forge.read(COPY)
    assert "| 1 | 0 | 0 | 1 | ok |" in capsys.readouterr().out
    assert call(*ARGS, "--replace") == 0
    assert forge.read(COPY) == {BASE + "1": "keep", "assistant/x": "of another store"}
    assert "taken back" not in forge.git("log", "-p", "main", cwd=forge.path(COPY))


def test_an_emptied_source_never_empties_the_backup(forge, capsys):
    forge.put(MAIN, {"1": "a", "README": "r"})
    forge.make(COPY)
    call(*ARGS, "--files", "1")
    forge.put(MAIN, {}, gone=["1"])
    assert call(*ARGS, "--files", "1") == 0
    assert call(*ARGS, "--files", "1", "--replace") == 1
    assert "would empty the backup" in capsys.readouterr().out
    assert forge.read(COPY) == {BASE + "1": "a"}


def test_a_dry_run_writes_nothing(forge, capsys):
    forge.put(MAIN, {"1": "a"})
    path = forge.make(COPY)
    code, said = call(*ARGS, "--dry-run", capsys=capsys)
    assert code == 0
    assert "| 1 | 1 | 0 | 0 | ok |" in said.out
    assert forge.git("for-each-ref", cwd=path) == ""


def test_one_backup_that_fails_does_not_stop_the_other(forge, capsys):
    forge.put(MAIN, {"1": "a"})
    forge.make(COPY)
    code, said = call("--from", MAIN, "--to", "gitlab", "--to", "huggingface", capsys=capsys)
    assert code == 1
    assert said.out.count("FAILED") == 1
    assert forge.read(COPY) == {BASE + "1": "a"}


def test_a_link_and_a_file_outside_git_are_not_copied_in_silence(forge, capsys):
    forge.make(COPY)
    forge.put(MAIN, {"big": "version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n"})
    code, said = call(*ARGS, capsys=capsys)
    assert code == 1
    assert "kept outside Git" in said.out
    (forge.folder / "work/github/lab/course-feedback/big").unlink()
    (forge.folder / "work/github/lab/course-feedback/link").symlink_to("/etc/hostname")
    forge.put(MAIN, {})
    code, said = call(*ARGS, capsys=capsys)
    assert code == 1
    assert "is a link" in said.out


@pytest.mark.parametrize(
    ("args", "said"),
    [
        ((), "BACKUP_TO"),
        (("--to", "github", "--site", "nobody"), "no site"),
        (("--to", "github", "--store", "nothing"), "no store"),
        (("--to", "github", "--files", "x"), "--files needs --from"),
        (("--to", "github:lab/a-backup", "--from", "github:lab/a-backup"), "into itself"),
    ],
)
def test_a_wrong_request_starts_nothing(args, said, monkeypatch, capsys):
    monkeypatch.delenv("BACKUP_TO", raising=False)
    monkeypatch.setattr(backup, "_git", lambda *a, **k: pytest.fail("Git was started"))
    code, out = call(*args, capsys=capsys)
    assert code == 2
    assert said in out.err


def test_the_key_is_sent_to_its_repository_only_and_never_shown(monkeypatch):
    seen = {}

    def fake(command, **options):
        seen.update(command=command, env=options["env"])
        return subprocess.CompletedProcess(command, 1, b"", b"no: S3CRET")

    monkeypatch.setenv("BACKUP_GITLAB_KEY", "S3CRET")
    monkeypatch.setattr(backup.subprocess, "run", fake)
    place = backup.name_place("gitlab:lab/x-backup")
    with pytest.raises(backup.BackupError) as error:
        backup._git("push", "x", key=backup._key(place), place=place)
    assert "S3CRET" not in str(error.value)
    assert "S3CRET" not in " ".join(seen["command"])
    assert "BACKUP_GITLAB_KEY" not in seen["env"]
    names = [v for k, v in seen["env"].items() if k.startswith("GIT_CONFIG_KEY_")]
    assert "http.https://gitlab.com/lab/x-backup.git.extraHeader" in names
    assert seen["env"]["GIT_ALLOW_PROTOCOL"] == "https"


def test_a_backup_needs_a_key(monkeypatch, tmp_path):
    monkeypatch.delenv("BACKUP_GITHUB_KEY", raising=False)
    source = backup.Source("lab/x", "other", backup.name_place("github:lab/x"), ("**",))
    with pytest.raises(backup.BackupError, match="BACKUP_GITHUB_KEY is not set"):
        backup.copy(source, {"a": b""}, backup.name_place("github:lab/x-backup"), tmp_path)


def test_a_copy_of_a_template_is_its_own_site(forge, tmp_path, monkeypatch, capsys):
    path = tmp_path / "list.json"
    store = {"page-feedback": {"files": ["docs/_feedback/**"]}}
    path.write_text(
        json.dumps({"contract": backup.CONTRACT, "sites": {"site": {"stores": store}}}),
        encoding="utf-8",
    )
    command = ["--config", str(path), "run", "--to", "github"]
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    assert backup.main(command) == 2
    assert "GITHUB_REPOSITORY" in capsys.readouterr().err
    monkeypatch.setenv("GITHUB_REPOSITORY", "ada/my-course")
    forge.put("github:ada/my-course", {"docs/_feedback/1.json": "1"})
    forge.make("github:ada/my-course-feedback-backup")
    assert backup.main(command) == 0
    assert list(forge.read("github:ada/my-course-feedback-backup")) == [
        "page-feedback/github/ada/my-course/docs/_feedback/1.json"
    ]


def test_the_workflow_offers_what_the_helper_knows():
    sites = backup.read_config()
    options = [m.split(", ") for m in re.findall(r"options: \[(.*)\]", WORKFLOW)]
    stores = {row.store for rows in sites.values() for row in rows}
    assert options[0] == ["all", *sites]
    assert set(options[1]) == {"all", *stores}
    assert options[2] == ["stores", *backup.PLATFORMS]
    assert options[3] == ["preset", *backup.PLATFORMS]
    for name in backup.PLATFORMS:
        assert f"BACKUP_{name.upper()}_KEY: ${{{{ secrets." in WORKFLOW
        assert f"BACKUP_{name.upper()}_READ_KEY: ${{{{ secrets." in WORKFLOW


def test_the_night_runs_only_when_it_is_switched_on():
    assert "vars.FEEDBACK_BACKUP_NIGHTLY == 'true'" in WORKFLOW
    script = WORKFLOW.split("run: |")[1]
    assert "${{" not in script, "an input reaches the shell as text of the script"
