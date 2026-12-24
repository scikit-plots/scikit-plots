#!/usr/bin/env python3
r"""
Copy the approved answers of readers to a second repository, on any platform.

Why this exists
---------------
Three extensions store what readers give: the AI Assistant (a dataset), page
feedback and the ratings of AI Learn (folders of a repository). After a
maintainer approved an answer it exists in that one place. When the place is
emptied by mistake, or its platform is away, nothing brings it back.

What it does
------------
It reads the chosen files of each source with Git and writes them to the
backup under ``<store>/<platform>/<owner>/<name>/<path>``. New and changed
files are added in one commit. **A file that is gone at the source stays in
the backup**, because a mistake looks the same. ``--replace`` removes such
files for good: it writes a new history without them (for an answer that a
reader took back).

Names
-----
They follow from the site, as for media (``STORAGE.md``). A site at
``github:lab/course`` keeps its answers

* in its own docs, for example ``docs/source/_feedback``, or
* in a repository of their own, ``lab/course-feedback``.

The backup is ``lab/course-feedback-backup`` in both cases. A place is one word
or more: ``github`` (the name follows from the site), ``github:people``
(another owner), ``github:people/answers-backup`` (any name), each with
``@branch`` behind it when it is not ``main``. Platforms: ``github``,
``huggingface`` (a dataset), ``gitlab``, ``bitbucket``, ``codeberg``. Any of
them can be the source and any the backup. The name of a backup must end in
``-backup`` or ``-backup-2``, so no typing error can write over a main place.

Keys
----
``BACKUP_GITHUB_KEY``, ``BACKUP_HUGGINGFACE_KEY``, ``BACKUP_GITLAB_KEY``,
``BACKUP_BITBUCKET_KEY``, ``BACKUP_CODEBERG_KEY`` write to the backup. A
private source needs a key that reads it, ``BACKUP_GITHUB_READ_KEY`` and so
on; a public one is read without a key.

Another repository
------------------
The file needs nothing else of this one: copy it with a list of its own and
name the list with ``--config``. A site without the word ``"site"`` is the
repository in which the workflow runs (``GITHUB_REPOSITORY``), so the list of a
template is right in every copy of it.

Commands
--------
::

    python tools/maint_tools/feedback_backup.py list
    python tools/maint_tools/feedback_backup.py run --to github --dry-run
    python tools/maint_tools/feedback_backup.py run --site learn --store page-feedback --to gitlab
    python tools/maint_tools/feedback_backup.py run --from github:lab/course-feedback --to huggingface

``--to`` may be repeated and defaults to the words of ``BACKUP_TO``. Exit
code: 0 when every copy is complete, 1 when one failed (the others still run),
2 when the request itself is wrong. Only the standard library and Git >= 2.26.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ".github/ci/feedback_backup.json"
CONTRACT = "ci.feedback-backup.v1"
#: Address of a repository, and the user name that goes with a key.
PLATFORMS = {
    "github": ("https://github.com/{}.git", "x-access-token"),
    "huggingface": ("https://huggingface.co/datasets/{}", "x-token-auth"),
    "gitlab": ("https://gitlab.com/{}.git", "oauth2"),
    "bitbucket": ("https://bitbucket.org/{}.git", "x-token-auth"),
    "codeberg": ("https://codeberg.org/{}.git", "x-token-auth"),
}
#: Git may use nothing else; the tests add ``file``.
PROTOCOLS = "https"
_PLACE = re.compile(
    r"(?P<platform>[a-z]+)(?::(?P<repository>[A-Za-z0-9][\w.-]*(?:/[A-Za-z0-9][\w.-]*)*))?"
    r"(?:@(?P<branch>[A-Za-z0-9][\w./-]*))?",
    re.ASCII,
)
_BACKUP_NAME = re.compile(r"-backup(?:-[0-9]+)?$")
_LFS = b"version https://git-lfs.github.com/spec/"
_AUTHOR = ("scikit-plots feedback backup", "anonymous@contributor.invalid")


class BackupError(RuntimeError):
    """One copy cannot be made; the message says why and names no key."""


class RequestError(ValueError):
    """The request or the configuration is wrong; nothing was started."""


class Place(NamedTuple):
    """A branch of a repository on a platform."""

    platform: str
    repository: str
    branch: str

    def __str__(self):
        return f"{self.platform}:{self.repository}@{self.branch}"


class Source(NamedTuple):
    """The files of one place that belong to one store of a site."""

    site: str
    store: str
    place: Place
    files: tuple


def name_place(text, site="", kind="feedback"):
    """
    Read the words of a place; what they leave out follows from the site.

    Parameters
    ----------
    text : str
        ``github``, ``github:people``, ``github:people/answers`` and each of
        them with ``@branch``.
    site : str, default=""
        ``owner/name`` of the repository of the site.
    kind : str, default="feedback"
        What stands behind the name of the site: ``lab/course-feedback``.

    Returns
    -------
    Place

    Raises
    ------
    RequestError
        If the words do not name a repository on a known platform.

    Examples
    --------
    >>> str(name_place("github", site="lab/course"))
    'github:lab/course-feedback@main'
    >>> str(name_place("gitlab:people", site="lab/course", kind="feedback-backup"))
    'gitlab:people/course-feedback-backup@main'
    """
    match = _PLACE.fullmatch(text.strip())
    if not match or match["platform"] not in PLATFORMS:
        raise RequestError(
            f"{text!r} is no place. Write a platform, or platform:owner/name. "
            f"Platforms: {', '.join(PLATFORMS)}."
        )
    repository, branch = match["repository"] or "", match["branch"] or "main"
    if "/" not in repository:
        owner, _, name = site.rpartition("/")
        if not name:
            raise RequestError(f"{text!r}: write the owner and the name as well.")
        repository = f"{repository or owner}/{name}-{kind}"
    if match["platform"] != "gitlab" and repository.count("/") != 1:
        raise RequestError(f"{text!r}: only GitLab has groups inside groups.")
    if repository.endswith(".git") or ".." in branch or branch.endswith(("/", ".lock")):
        raise RequestError(f"{text!r} is no name of a repository and a branch.")
    return Place(match["platform"], repository, branch)


def name_target(text, site):
    """Read the place of a backup; its name must say that it is one."""
    place = name_place(text, site, "feedback-backup")
    if not _BACKUP_NAME.search(place.repository):
        raise RequestError(
            f"{place} is refused: the name of a backup ends in -backup or -backup-2, "
            "so that nothing can be written over a main place."
        )
    return place


def pattern(text):
    """
    Turn ``docs/**/feedback/**`` into a regular expression for a whole path.

    ``**`` stands for any folders, ``*`` for a part of one name.
    """
    out, index = "", 0
    while index < len(text):
        if text.startswith("**/", index):
            out, index = out + "(?:[^/]+/)*", index + 3
        elif text.startswith("**", index):
            out, index = out + ".+", index + 2
        elif text[index] == "*":
            out, index = out + "[^/]*", index + 1
        else:
            out, index = out + re.escape(text[index]), index + 1
    return re.compile(out)


def _here():
    """Return the repository in which the workflow runs."""
    repository = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if not repository:
        raise RequestError(
            'a site without "site" is the repository of the workflow: set '
            "GITHUB_REPOSITORY, for example lab/course"
        )
    return f"github:{repository}"


def read_config(path=ROOT / CONFIG):
    """
    Read the stores of every site.

    Parameters
    ----------
    path : pathlib.Path, optional
        The list; by default that of this repository.

    Returns
    -------
    dict of str to list of Source

    Raises
    ------
    RequestError
        If the file has another form.
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw["contract"] != CONTRACT:
            raise RequestError(f"{path}: the contract is not {CONTRACT}")
        sites = {}
        for name, row in raw["sites"].items():
            home = name_place(row["site"] if "site" in row else _here())
            sites[name] = [
                _source(
                    home.repository,
                    store,
                    name_place(rule["from"], home.repository) if "from" in rule else home,
                    rule["files"],
                )
                for store, rule in row["stores"].items()
            ]
    except (OSError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
        raise RequestError(f"{path} cannot be read: {error!r}") from error
    return sites


def _source(site, store, place, files):
    if not re.fullmatch(r"[a-z][a-z-]*", store):
        raise RequestError(f"{store!r} is no plain name of a store")
    if isinstance(files, str) or not files or not all(
        isinstance(row, str) and row.strip() for row in files
    ):
        raise RequestError(f"{store}: name the files, for example docs/_feedback/**")
    return Source(site, store, place, tuple(files))


def _key(place, reads=False):
    return os.environ.get(
        f"BACKUP_{place.platform.upper()}_{'READ_' if reads else ''}KEY", ""
    ).strip()


def _git(*args, cwd=None, key="", place=None, data=None):
    """Run Git without a prompt, a helper or the settings of this machine."""
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("GIT_", "BACKUP_"))
    }
    env.update(
        GIT_TERMINAL_PROMPT="0",
        GIT_ALLOW_PROTOCOL=PROTOCOLS,
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_LFS_SKIP_SMUDGE="1",
        LC_ALL="C",
    )
    # Settings of a call, not of a file: a key is never written to the disk.
    settings = [
        ("core.autocrlf", "false"),
        ("core.hooksPath", os.devnull),
        ("credential.helper", ""),
        ("http.followRedirects", "false"),
        ("user.name", _AUTHOR[0]),
        ("user.email", _AUTHOR[1]),
    ]
    if key:
        address, user = PLATFORMS[place.platform]
        secret = base64.b64encode(f"{user}:{key}".encode()).decode()
        settings.append(
            (
                f"http.{address.format(place.repository)}.extraHeader",
                f"Authorization: Basic {secret}",
            )
        )
    env["GIT_CONFIG_COUNT"] = str(len(settings))
    for number, (name, value) in enumerate(settings):
        env[f"GIT_CONFIG_KEY_{number}"], env[f"GIT_CONFIG_VALUE_{number}"] = name, value
    done = subprocess.run(
        ["git", *args], cwd=cwd, env=env, input=data, capture_output=True, check=False
    )
    if done.returncode:
        said = done.stderr.decode("utf-8", "replace").strip().splitlines()
        text = "; ".join(said[-3:]) or f"exit code {done.returncode}"
        if key:
            text = text.replace(key, "***")
        raise BackupError(f"git {args[0]}: {text}")
    return done.stdout


def _address(place):
    return PLATFORMS[place.platform][0].format(place.repository)


def _tip(place, key):
    """Return the commit of the branch, or an empty text when there is none."""
    out = _git("ls-remote", _address(place), f"refs/heads/{place.branch}", key=key, place=place)
    return out.decode("ascii", "replace").split("\t")[0].strip()


def read_source(source, folder):
    """
    Fetch the files of one source.

    Parameters
    ----------
    source : Source
    folder : pathlib.Path
        An empty folder for the clone.

    Returns
    -------
    dict of str to bytes
        Path in the source and content.

    Raises
    ------
    BackupError
        If the place cannot be read, or a file is a link or kept outside Git.
    """
    place, key = source.place, _key(source.place, reads=True)
    _git(
        "clone", "--quiet", "--depth=1", "--single-branch", "--no-tags", "--no-checkout",
        "--filter=blob:none", f"--branch={place.branch}", "--", _address(place), str(folder),
        key=key, place=place,
    )  # fmt: skip
    wanted = [pattern(row) for row in source.files]
    names = []
    for row in _git("ls-tree", "-r", "-z", "HEAD", cwd=folder).split(b"\0"):
        if not row:
            continue
        head, _, raw = row.partition(b"\t")
        name = raw.decode("utf-8", "surrogateescape")
        if not any(rule.fullmatch(name) for rule in wanted):
            continue
        if not head.startswith((b"100644 ", b"100755 ")):
            raise BackupError(f"{name!r} is a link, not a file")
        names.append(name)
    if not names:
        return {}
    _git(
        "checkout", "--quiet", "HEAD", "--pathspec-from-file=-", "--pathspec-file-nul",
        cwd=folder, key=key, place=place,
        data=b"\0".join(b":(literal)" + os.fsencode(name) for name in names),
    )  # fmt: skip
    files = {name: (folder / name).read_bytes() for name in names}
    outside = [name for name, content in files.items() if content.startswith(_LFS)]
    if outside:
        raise BackupError(
            f"{len(outside)} file(s) are kept outside Git (LFS), such as {outside[0]!r}. "
            "This job copies texts; large files go with _media_cli copy."
        )
    return files


def _open_target(place, folder, key):
    """Clone the backup, or begin it when it is empty; return its last commit."""
    tip = _tip(place, key)
    if tip:
        _git(
            "clone", "--quiet", "--depth=1", "--single-branch", "--no-tags",
            f"--branch={place.branch}", "--", _address(place), str(folder),
            key=key, place=place,
        )  # fmt: skip
    else:
        _git("init", "--quiet", str(folder))
        _git("symbolic-ref", "HEAD", f"refs/heads/{place.branch}", cwd=folder)
    return tip


def copy(source, files, target, folder, replace=False, dry_run=False):
    """
    Bring the files of one source into one backup.

    Parameters
    ----------
    source : Source
    files : dict of str to bytes
        What `read_source` returned.
    target : Place
    folder : pathlib.Path
        An empty folder for the clone of the backup.
    replace : bool, default=False
        Remove what the source does not have any more, and the history with it.
    dry_run : bool, default=False
        Compare only.

    Returns
    -------
    dict
        Numbers of ``new``, ``changed`` and ``gone`` files.

    Raises
    ------
    BackupError
        If the backup cannot be read or written.
    """
    key = _key(target)
    if not key and "https" in PROTOCOLS.split(":"):
        raise BackupError(f"the key BACKUP_{target.platform.upper()}_KEY is not set")
    if replace and not files:
        raise BackupError("the source has no such file; --replace would empty the backup")
    tip = _open_target(target, folder, key)
    base = f"{source.store}/{source.place.platform}/{source.place.repository}/"
    there = {
        os.fsdecode(row)
        for row in _git("ls-files", "-z", cwd=folder).split(b"\0")
        if row and os.fsdecode(row).startswith(base)
    }
    new, changed = [], []
    for name, content in sorted(files.items()):
        path = folder / (base + name)
        if base + name not in there:
            new.append(name)
        elif path.is_symlink() or path.read_bytes() != content:
            changed.append(name)
    gone = sorted(there - {base + name for name in files})
    result = {"new": len(new), "changed": len(changed), "gone": len(gone)}
    if dry_run or not (new or changed or (replace and gone)):
        return result
    for name in new + changed:
        path = folder / (base + name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            path.unlink()
        path.write_bytes(files[name])
    if replace:
        for name in gone:
            (folder / name).unlink()
        # A history that never had the file: a removed text stays readable in an old commit.
        _git("checkout", "--quiet", "--orphan", "backup-without-what-is-gone", cwd=folder)
    _git("add", "--all", "--force", cwd=folder)
    _git(
        "commit", "--quiet", "--allow-empty",
        f"--message=Copy {source.store} of {source.place}: {len(new)} new, {len(changed)} changed",
        cwd=folder,
    )  # fmt: skip
    branch = f"refs/heads/{target.branch}"
    lease = [f"--force-with-lease={branch}:{tip}"] if replace else []
    _git(
        "push", "--quiet", *lease, _address(target), f"HEAD:{branch}",
        cwd=folder, key=key, place=target,
    )  # fmt: skip
    return result


def run(jobs, replace=False, dry_run=False):
    """
    Copy every source to its backups; one that fails does not stop the others.

    Parameters
    ----------
    jobs : list of tuple of (Source, list of Place)
    replace, dry_run : bool, default=False
        See `copy`.

    Returns
    -------
    list of dict
        ``store``, ``source``, ``target``, and the numbers of `copy` or ``error``.
    """
    rows = []
    for source, targets in jobs:
        with tempfile.TemporaryDirectory(prefix="backup-") as space:
            files, error = {}, ""
            try:
                files = read_source(source, Path(space) / "source")
            except BackupError as problem:
                error = f"reading: {problem}"
            for number, target in enumerate(targets):
                row = {"store": source.store, "source": str(source.place), "target": str(target)}
                try:
                    if error:
                        raise BackupError(error)
                    row["files"] = len(files)
                    row.update(copy(source, files, target, Path(space) / f"target-{number}", replace, dry_run))
                except BackupError as problem:
                    row["error"] = str(problem)
                rows.append(row)
    return rows


def table(rows, dry_run=False):
    """Say in Markdown what happened, for the page of the run."""
    out = ["# Feedback backup" + (" (dry run: nothing was written)" if dry_run else ""), ""]
    out += ["| Store | From | To | Files | New | Changed | Only in the backup | |", "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        numbers = [str(row.get(name, "")) for name in ("files", "new", "changed", "gone")]
        said = "FAILED: " + row["error"].replace("|", "/").replace("\n", " ") if "error" in row else "ok"
        out.append("| " + " | ".join([row["store"], row["source"], row["target"], *numbers, said]) + " |")
    return "\n".join(out)


def chosen(args):
    """Return each source that a request names, with its backups."""
    sites = read_config(args.config)
    if args.source:
        place = name_place(args.source, next((r[0].site for n, r in sites.items() if n == args.site), ""))
        # lab/course-feedback belongs to the site lab/course.
        site = re.sub(r"-feedback$", "", place.repository)
        store = args.store if args.store != "all" else "other"
        sources = [_source(site, store, place, args.files or ["**"])]
    elif args.files:
        raise RequestError("--files needs --from")
    elif args.site != "all" and args.site not in sites:
        raise RequestError(f"no site {args.site!r}: {', '.join(sites)}")
    else:
        rows = [r for name, group in sites.items() if args.site in ("all", name) for r in group]
        sources = [r for r in rows if args.store in ("all", r.store)]
        if not sources:
            known = sorted({r.store for r in rows})
            raise RequestError(f"no store {args.store!r} here: {', '.join(known)}")
    words = args.to or os.environ.get("BACKUP_TO", "").split()
    if not words:
        raise RequestError("name a backup with --to or BACKUP_TO, for example github")
    jobs = []
    for source in sources:
        targets = list(dict.fromkeys(name_target(word, source.site) for word in words))
        if any(row[:2] == source.place[:2] for row in targets):
            raise RequestError(f"{source.place} would be copied into itself")
        jobs.append((source, targets))
    return jobs


def main(argv=None):
    """Run the command line; see the text at the top."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / CONFIG, help="another list of sites and stores")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the sites and their stores")
    runs = commands.add_parser("run", help="copy")
    runs.add_argument("--site", default="all", help="a site of the configuration, or all")
    runs.add_argument("--store", default="all", help="a store of the configuration, or all")
    runs.add_argument("--from", dest="source", default="", help="another place instead of the stores")
    runs.add_argument("--files", action="append", default=[], help="pattern inside --from; may be repeated")
    runs.add_argument("--to", action="append", default=[], help="platform or place of a backup; may be repeated")
    runs.add_argument("--replace", action="store_true", help="remove for good what the source does not have")
    runs.add_argument("--dry-run", action="store_true", help="compare only")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            for name, sources in read_config(args.config).items():
                for source in sources:
                    print(f"{name:25} {source.store:14} {source.place}  {' '.join(source.files)}")
            return 0
        jobs = chosen(args)
    except RequestError as error:
        print(f"feedback backup: {error}", file=sys.stderr)
        return 2
    rows = run(jobs, args.replace, args.dry_run)
    print(table(rows, args.dry_run))
    return int(any("error" in row for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
