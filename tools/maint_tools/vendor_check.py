#!/usr/bin/env python3
"""
Check vendored copies before and after an upgrade: upstream, reproducibility, Python floor.

Why this exists
---------------
``tools/Makefile`` vendors external projects (array-api-compat, array-api-extra,
NumCpp, seaborn, astropy) with ``maint_tools/vendor_repo.sh``, and
``verify_vendor.py`` checks a ``vendor.lock.json`` against its tree. Three
questions come before every upgrade and neither answers them:

1. What has upstream released since the pinned commit? (``upstream``)
2. Does the Makefile target, run at the pinned ref, give back exactly the
   tree in ``HEAD``? Every other difference is a hand edit that the upgrade
   would silently drop. (``repro``)
3. Does the copy still parse, and import, on the Python versions scikit-plots
   declares, when upstream raised its own floor? (``floor``)

Usage
-----
::

    python -B tools/maint_tools/vendor_check.py upstream [--root DIR] [--json]
    python -B tools/maint_tools/vendor_check.py repro TARGET [--make-dir tools] [--keep DIR] [--json]
    python -B tools/maint_tools/vendor_check.py floor DIR [--feature 3.8]
        [--python PY --path P --import MODULE ...] [--json]
    python -B tools/maint_tools/vendor_check.py tidy DIR [--dry-run] [--json]
    python -B tools/maint_tools/vendor_check.py hash DIR [--readme NAME]
    python -B tools/maint_tools/vendor_check.py patch DIR PATCHDIR [--check]
    python -B tools/maint_tools/vendor_check.py selfimports [--root DIR] [--json]

``upstream`` reads every ``vendor.lock.json`` under ``--root`` (default
``scikitplot``) and asks the repository (``git ls-remote``) for its newest
stable tag (no ``rc``, ``dev``, ``a``/``b`` or ``alpha``/``beta``) and its
default branch head. ``repro`` checks out ``HEAD`` into a temporary git
worktree, runs ``make TARGET`` in its ``--make-dir``, and lists what
changed: noise (line endings, trailing whitespace, a final newline, file
modes, ``vendor.lock.json`` and ``README.md`` or ``VENDOR.md``) apart from content changes,
deletions and additions. Exit 1 when a content change, deletion or
addition remains. ``floor`` parses every ``.py`` file under ``DIR`` with
``ast.parse(..., feature_version=X.Y)`` and, for each ``--import``, imports
the module in ``--python`` with ``--path`` first on ``sys.path``. Exit 1 on
any failure. ``tidy`` applies, in place, the three text rules this
repository's pre-commit hooks enforce and an upstream may break: a Unicode
replacement character (U+FFFD, what is left of bytes that were not UTF-8)
becomes a space, no line ends in spaces or tabs, and a non-empty text file
ends with exactly one newline.
A Makefile target runs it before ``vendor_repo.sh --update-hash``, so the
lock is taken over the tree that will be committed. ``hash`` prints the
tree hash every ``vendor.lock.json`` records (:func:`tree_hash`, mode
:data:`TREE_MODE`); ``vendor_repo.sh`` and ``verify_vendor.py`` call it.
``patch`` applies every ``*.patch`` file of ``PATCHDIR`` to ``DIR``, in
name order, with ``git apply`` (paths relative to ``DIR``): the changes
scikit-plots makes to a vendored copy are files a Makefile target applies
after vendoring, never hand edits. A patch that no longer applies (the
upstream code changed) stops the target and is named (exit 1); ``--check``
only tests that every patch applies. A ``remove.txt`` in ``PATCHDIR`` lists
upstream paths (one per line, relative to ``DIR``) that scikit-plots does
not ship; they are removed first, and a listed path that is missing stops
the target.
``selfimports`` finds, in every vendored copy (a folder holding a
``vendor.lock.json`` under ``--root``, default ``scikitplot``), imports that
still name the upstream package absolutely (``import seaborn``,
``from seaborn.utils import x``), lazy and ``TYPE_CHECKING`` ones included,
and literal module names passed to ``setup_extension``, ``import_module``,
``__import__`` or ``find_spec``. With ``--root`` inside the checkout the
reported paths stay checkout-relative, so one tree can be checked alone (a
Makefile target does, after vendoring).
Such an import uses the *installed* upstream, or fails without it, so the
copy is not self-contained (the vendored seaborn had 92). The upstream name
is the lock's ``import_name`` when set, else the folder name without leading
underscores. Sites listed in :data:`ACKNOWLEDGED_SELF_IMPORTS` (with a
reason) are allowed; exit 1 on any other site, or on an acknowledged site
that no longer exists (the list only shrinks).

Notes
-----
**User notes.** ``repro`` runs the Makefile, which downloads from the
network and writes into the temporary worktree only; ``--keep DIR`` moves
the worktree there for inspection instead of removing it. Run it on the
target as it stands *before* changing its ref: what it reports is what the
upgrade would lose (an ``__init__.py`` the project added, a fixed
docstring).

``--feature`` can only lower the grammar of the interpreter running the
check (``ast.parse`` ignores a newer one): run it on the newest Python.

**Developer notes.** Standard library only; no import of ``scikitplot``
(lesson CI-12). Python 3.8 and newer. The pure parts (:func:`stable_tags`,
:func:`classify`, :func:`parse_floor`) are tested without network or build
in ``tests/test_vendor_check.py``.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

#: Files a vendoring run always rewrites: never reported as a hand edit.
#: Files the vendoring writes: the lock and its provenance README (``VENDOR.md``
#: where the folder keeps its own README.md, named in the lock as ``"readme"``).
GENERATED = ("vendor.lock.json", "README.md", "VENDOR.md")
#: Name of the tree hash algorithm written into ``vendor.lock.json``.
TREE_MODE = "sha256-tree-v1"
#: Never part of a vendored tree's hash: written by the vendoring itself, or
#: by running the code (Python byte code).
_HASH_SKIP_FILES = ("vendor.lock.json", ".gitignore")
_HASH_SKIP_DIRS = ("__pycache__", ".git")
_UNSTABLE = re.compile(r"(rc|dev|alpha|beta|a\d|b\d|pre)", re.IGNORECASE)
#: Absolute self-imports a vendored copy keeps on purpose:
#: ``(tree relative to the repository, file relative to the tree, module) -> reason``.
ACKNOWLEDGED_SELF_IMPORTS: dict = {
    # (tree, file, module): reason. Empty since 2026-12-06: astropy's
    # utils/data.py override imports ``astropy.config.paths`` relatively.
}


def repo_root(start=None) -> Path:
    """The checkout root: the nearest parent holding ``scikitplot/`` and ``tools/``."""
    here = Path(start or __file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "scikitplot").is_dir() and (candidate / "tools").is_dir():
            return candidate
    raise SystemExit("vendor_check: no checkout root above " + str(here))


def _version_key(tag: str):
    """Sort key for a release tag: its numbers in order (``v0.11.5`` -> (0, 11, 5))."""
    return tuple(int(n) for n in re.findall(r"\d+", tag))


def stable_tags(tags) -> list:
    """
    Release tags without pre-release markers, oldest first.

    Parameters
    ----------
    tags : iterable of str
        Tag names (``refs/tags/`` already removed; peeled ``^{}`` entries
        are dropped).

    Returns
    -------
    list of str
        Tags that contain a digit and no pre-release marker, sorted by
        their numbers.
    """
    keep = {
        t for t in tags
        if not t.endswith("^{}") and re.search(r"\d", t) and not _UNSTABLE.search(t)
        and not t.startswith(("debian/", "sprint"))
    }
    return sorted(keep, key=lambda t: (_version_key(t), t))


def _ls_remote(url: str):
    done = subprocess.run(
        ["git", "ls-remote", "--tags", "--refs", url],
        capture_output=True, text=True, timeout=300, check=False,
    )
    head = subprocess.run(
        ["git", "ls-remote", url, "HEAD"], capture_output=True, text=True, timeout=300, check=False
    )
    if done.returncode or head.returncode:
        raise RuntimeError((done.stderr or head.stderr).strip() or f"git ls-remote {url} failed")
    tags = [line.split("refs/tags/", 1)[1] for line in done.stdout.splitlines() if "refs/tags/" in line]
    return tags, (head.stdout.split() or [""])[0]


def upstream(root: Path, ls_remote=_ls_remote) -> list:
    """
    Pinned and upstream state of every vendored copy under ``root``.

    Returns
    -------
    list of dict
        One per ``vendor.lock.json``, sorted by path: ``path``, ``repository``,
        ``pinned`` (the lock's ``version``), ``commit``, ``latest_release``,
        ``default_head``, ``pinned_is_latest_release`` and ``error``.
    """
    rows = []
    for lock in sorted(root.rglob("vendor.lock.json")):
        data = json.loads(lock.read_text(encoding="utf-8"))
        row = {
            "path": lock.parent.as_posix(),
            "repository": data.get("repository"),
            "pinned": data.get("version"),
            "commit": data.get("commit_hash"),
            "latest_release": None,
            "default_head": None,
            "pinned_is_latest_release": None,
            "error": None,
        }
        try:
            tags, head = ls_remote(data["repository"])
            stable = stable_tags(tags)
            row["latest_release"] = stable[-1] if stable else None
            row["default_head"] = head
            row["pinned_is_latest_release"] = row["latest_release"] == row["pinned"]
        except (RuntimeError, KeyError, subprocess.TimeoutExpired) as exc:
            row["error"] = str(exc)
        rows.append(row)
    return rows


def _normalise(data: bytes) -> bytes:
    """Content with line endings, trailing whitespace and final newlines removed."""
    lines = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n")
    return b"\n".join(line.rstrip() for line in lines).rstrip(b"\n")


def classify(changes) -> dict:
    """
    Split a vendoring run's changes into noise and hand edits.

    Parameters
    ----------
    changes : iterable of (str, str, bytes or None, bytes or None)
        ``(status, path, before, after)``: ``status`` is ``"M"``, ``"D"`` or
        ``"A"``; ``before`` / ``after`` the file's bytes (``None`` when absent).

    Returns
    -------
    dict
        ``noise``, ``modified``, ``deleted`` and ``added``: sorted paths.
        A modification is noise when the path is a :data:`GENERATED` file or
        both sides are equal after :func:`_normalise`.
    """
    out = {"noise": [], "modified": [], "deleted": [], "added": []}
    for status, path, before, after in changes:
        if Path(path).name in GENERATED:
            out["noise"].append(path)
        elif status == "D":
            out["deleted"].append(path)
        elif status == "A":
            out["added"].append(path)
        elif before is not None and after is not None and _normalise(before) == _normalise(after):
            out["noise"].append(path)
        else:
            out["modified"].append(path)
    return {k: sorted(v) for k, v in out.items()}


def _git(cwd: Path, *args, check=True):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=check)


def repro(root: Path, target: str, make_dir="tools", keep=None, timeout=3600) -> dict:
    """
    Run ``make TARGET`` on a clean worktree of ``HEAD`` and classify what changed.

    Returns
    -------
    dict
        ``target``, ``exit`` (make's status), ``log_tail`` and the lists of
        :func:`classify`.
    """
    tmp = Path(tempfile.mkdtemp(prefix="vendor-repro-"))
    work = tmp / "tree"
    _git(root, "worktree", "add", "--detach", str(work), "HEAD")
    try:
        done = subprocess.run(
            ["make", target], cwd=work / make_dir, capture_output=True, text=True,
            timeout=timeout, check=False,
        )
        status = _git(work, "status", "--porcelain", "--untracked-files=all", "-z").stdout
        changes = []
        for entry in filter(None, status.split(b"\0")):
            code, path = entry[:2].decode().strip(), entry[3:].decode()
            kind = "D" if "D" in code else "A" if code == "??" else "M"
            before = None if kind == "A" else _git(work, "show", f"HEAD:{path}").stdout
            after = None if kind == "D" else (work / path).read_bytes()
            changes.append((kind, path, before, after))
        result = {"target": target, "exit": done.returncode,
                  "log_tail": (done.stdout + done.stderr)[-3000:], **classify(changes)}
    finally:
        if keep:
            shutil.copytree(work, keep, ignore=shutil.ignore_patterns(".git"))
        _git(root, "worktree", "remove", "--force", str(work), check=False)
        shutil.rmtree(tmp, ignore_errors=True)
    return result


def parse_floor(directory: Path, feature=(3, 8)) -> list:
    """
    Files under ``directory`` that do not parse at a Python feature version.

    Returns
    -------
    list of str
        ``"relative/path.py:LINE message"``, sorted; empty when all parse.
    """
    bad = []
    for path in sorted(directory.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            ast.parse(path.read_bytes(), filename=str(path), feature_version=feature)
        except SyntaxError as exc:
            bad.append(f"{path.relative_to(directory).as_posix()}:{exc.lineno} {exc.msg}")
    return bad


#: Where the table of typing names newer than the floor lives (one source).
REWRITER = Path(__file__).resolve().parents[2] / "scikitplot" / "_build_utils" / "fix_submodule_import_v2.py"


def floor_typing_names() -> dict:
    """
    Return ``FLOOR_TYPING_NAMES`` from the import rewriter, read without importing it.

    The table is a literal dict in the rewriter's source, so it is read with
    :func:`ast.literal_eval`; neither the rewriter nor ``scikitplot`` is
    imported.
    """
    tree = ast.parse(REWRITER.read_text(encoding="utf-8"))
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else (
            node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
        )
        if isinstance(target, ast.Name) and target.id == "FLOOR_TYPING_NAMES":
            return ast.literal_eval(node.value)
    raise ValueError(f"{REWRITER}: no FLOOR_TYPING_NAMES literal")


def typing_floor(directory: Path, names=None) -> list:
    """
    Module-level imports of typing names newer than the floor, made at runtime.

    Parameters
    ----------
    directory : Path
        A vendored copy.
    names : dict, optional
        Qualified name -> first release (default :func:`floor_typing_names`).

    Returns
    -------
    list of str
        ``"relative/path.py:LINE module.name (needs RELEASE)"``, sorted. An
        import inside ``if TYPE_CHECKING:`` or ``try:`` is not reported: the
        first never runs, the second has a fallback.

    Notes
    -----
    Developer note
        The parse check accepts ``from typing import Self`` on 3.8 (it is
        grammar, not a name lookup), so a copy could pass ``floor`` and still
        fail to import there. This check closes that gap without an old
        interpreter; ``import_rewriter --guard-typing`` fixes what it finds
        when the name is annotation-only.
    """
    names = floor_typing_names() if names is None else names
    found = []
    for path in sorted(directory.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_bytes(), filename=str(path))
        except SyntaxError:
            continue  # reported by parse_floor
        for node in tree.body:  # module level only: if/try bodies are not walked
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for alias in node.names:
                    qualified = f"{node.module}.{alias.name}"
                    if qualified in names:
                        found.append(
                            f"{path.relative_to(directory).as_posix()}:{node.lineno} "
                            f"{qualified} (needs {names[qualified]})"
                        )
    return found


def import_floor(python: str, path: str, modules) -> dict:
    """Import each module in ``python`` with ``path`` first on ``sys.path``: ``module -> error or None``."""
    out = {}
    for module in modules:
        code = f"import sys; sys.path.insert(0, {path!r}); import {module}"
        done = subprocess.run([python, "-I", "-c", code], capture_output=True, text=True, check=False)
        tail = done.stderr.strip().splitlines()
        out[module] = None if done.returncode == 0 else (tail[-1] if tail else f"exit {done.returncode}")
    return out


def tidy_bytes(data: bytes):
    """
    Apply :func:`tidy`'s rules to one file's bytes.

    Returns
    -------
    bytes or None
        The tidied bytes, or ``None`` when the file is binary (a NUL byte)
        or not UTF-8 (left for a person to look at).
    """
    if b"\0" in data:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    text = text.replace("\ufffd", " ")
    stripped = []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        stripped.append(body.rstrip(" \t") + line[len(body):])
    text = "".join(stripped)
    if text.strip("\r\n"):
        newline = "\r\n" if text.rstrip("\r\n") != text and text.endswith("\r\n") else "\n"
        text = text.rstrip("\r\n") + newline
    return text.encode("utf-8")


def tidy(directory: Path, dry_run=False) -> dict:
    """
    Make every text file under ``directory`` pass the repository's text hooks.

    Returns
    -------
    dict
        ``changed`` (sorted relative paths) and ``skipped`` (binary or not
        UTF-8, sorted).
    """
    out = {"changed": [], "skipped": []}
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = path.relative_to(directory).as_posix()
        if ".git" in path.relative_to(directory).parts:
            continue
        data = path.read_bytes()
        fixed = tidy_bytes(data)
        if fixed is None:
            out["skipped"].append(rel)
        elif fixed != data:
            out["changed"].append(rel)
            if not dry_run:
                path.write_bytes(fixed)
    return out


def patch_files(patch_dir: Path) -> list:
    """
    Return the ``*.patch`` files under ``patch_dir``, subfolders included, in apply order.

    The order is that of each file's path relative to ``patch_dir`` (POSIX
    form, compared as text), so ``graph.patch`` and the numbered parts of a
    large file in a folder (``layered/01-shapes.patch``,
    ``layered/02-styles.patch``) apply in a fixed, readable sequence.
    """
    patch_dir = Path(patch_dir)
    return sorted(patch_dir.rglob("*.patch"), key=lambda p: p.relative_to(patch_dir).as_posix())


#: In a patch folder: upstream paths (relative to the vendored folder) that
#: scikit-plots does not ship, one per line; ``#`` starts a comment.
REMOVE_LIST = "remove.txt"


def removals(patch_dir: Path) -> list:
    """
    Read :data:`REMOVE_LIST` of ``patch_dir`` (``[]`` when it is absent).

    Returns
    -------
    list of str
        POSIX paths relative to the vendored folder, in file order.

    Raises
    ------
    RuntimeError
        For an absolute path, a ``..`` part, an empty part or a repeated
        entry: each entry must name a path inside the vendored folder once.
    """
    path = Path(patch_dir) / REMOVE_LIST
    if not path.is_file():
        return []
    entries = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        entry = raw.split("#", 1)[0].strip()
        if not entry:
            continue
        parts = entry.split("/")
        if entry.startswith("/") or "\\" in entry or any(part in ("", ".", "..") for part in parts):
            raise RuntimeError(f"{REMOVE_LIST}:{number}: {entry!r} is not a plain relative path")
        if entry in entries:
            raise RuntimeError(f"{REMOVE_LIST}:{number}: {entry!r} is listed twice")
        entries.append(entry)
    return entries


def apply_patches(directory: Path, patch_dir: Path, check: bool = False) -> list:
    """
    Remove :data:`REMOVE_LIST` paths, then apply the ``*.patch`` files, in path order.

    Parameters
    ----------
    directory : pathlib.Path
        The vendored folder (patch paths are relative to it).
    patch_dir : pathlib.Path
        Folder of unified diffs (``git diff --relative`` in ``directory``).
    check : bool, optional
        Only test that each patch applies; change nothing.

    Returns
    -------
    list of str
        ``remove.txt`` first when it lists paths, then each patch's path
        relative to ``patch_dir`` (POSIX form), in the order applied
        (:func:`patch_files`).

    Raises
    ------
    RuntimeError
        Naming a listed path that does not exist (upstream moved it), or
        the first patch that does not apply, with git's message.

    Notes
    -----
    A removal is a list entry, not a deletion patch: a deletion patch
    repeats every removed line (sphinx_llm's ``tests/`` is 2,800) and must
    change whenever upstream edits a file scikit-plots drops anyway.
    Removals run first, so a patch never touches a removed path.
    """
    directory = Path(directory)
    applied = []
    listed = removals(patch_dir)
    for entry in listed:
        target = directory / entry
        if not (target.is_file() or target.is_dir()) or target.is_symlink():
            raise RuntimeError(f"{REMOVE_LIST}: {entry} is not in {directory} (upstream moved it?)")
    if listed:
        if not check:
            for entry in listed:
                target = directory / entry
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
        applied.append(REMOVE_LIST)
    for patch in patch_files(patch_dir):
        name = patch.relative_to(patch_dir).as_posix()
        done = git_apply(directory, patch, "--check" if check else None)
        if done.returncode:
            raise RuntimeError(f"{name} does not apply to {directory}: {done.stderr.strip()}")
        if not check and git_apply(directory, patch, "--reverse", "--check").returncode:
            # git exits 0 having changed nothing when a path is outside its
            # reach: the patch must now be in the tree, or it was not applied.
            raise RuntimeError(f"{name} reported applied but is not in {directory}")
        applied.append(name)
    return applied


def reverse_patches(directory: Path, patch_dir: Path) -> list:
    """
    Take the patches under ``patch_dir`` back out of ``directory``, last first.

    Used on a copy, it shows that a vendored tree carries its patches: parts
    that change one file in sequence reverse only in reverse order.
    :data:`REMOVE_LIST` paths are not restored (their content is not kept).

    Returns
    -------
    list of str
        The patches reversed, in the order reversed.

    Raises
    ------
    RuntimeError
        Naming the first patch that does not reverse.
    """
    patch_dir = Path(patch_dir)
    reversed_ = []
    for patch in reversed(patch_files(patch_dir)):
        name = patch.relative_to(patch_dir).as_posix()
        done = git_apply(directory, patch, "--reverse")
        if done.returncode:
            raise RuntimeError(f"{name} does not reverse in {directory}: {done.stderr.strip()}")
        reversed_.append(name)
    return reversed_


def git_apply(directory: Path, patch: Path, *flags):
    """
    Run ``git apply`` on ``directory`` as a plain folder, never as part of a repository.

    Inside a repository, ``git apply`` reads patch paths from the
    repository's top and silently skips those outside the current folder.
    ``GIT_CEILING_DIRECTORIES`` set to the folder's parent stops git from
    finding the enclosing repository, so the paths are relative to
    ``directory`` wherever it is.
    """
    directory = Path(directory).resolve()
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(directory.parent))
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)
    args = ["git", "apply", "--whitespace=nowarn", *(f for f in flags if f), str(Path(patch).resolve())]
    return subprocess.run(args, cwd=directory, env=env, capture_output=True, text=True, check=False)


def tree_hash(directory: Path, readme: str = "README.md") -> str:
    """
    The portable hash of a vendored tree (mode :data:`TREE_MODE`).

    Parameters
    ----------
    directory : pathlib.Path
        The vendored folder.
    readme : str, optional
        Its generated README's name, left out like ``vendor.lock.json``.

    Returns
    -------
    str
        SHA-256 hex digest over, for each file in byte order of its
        POSIX path relative to ``directory``: the path, a NUL byte, the
        SHA-256 of its content and a newline. Text content (no NUL byte) is
        hashed with CRLF and lone CR as LF, as git stores it.

    Notes
    -----
    **Developer notes.** The same tree gives the same hash in any folder, on
    any platform and locale, through a Windows checkout's CRLF, and after
    the tests left ``__pycache__`` behind; the hash of the earlier
    ``bash-sha256sum`` mode embedded the folder's absolute path and the
    locale's sort order.
    """
    directory = Path(directory)
    skip_files = set(_HASH_SKIP_FILES) | {readme}
    entries = []
    for path in directory.rglob("*"):
        rel = path.relative_to(directory)
        if not path.is_file() or path.name in skip_files or path.suffix == ".pyc":
            continue
        if any(part in _HASH_SKIP_DIRS for part in rel.parts[:-1]):
            continue
        data = path.read_bytes()
        if b"\0" not in data:
            data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        entries.append((rel.as_posix().encode("utf-8"), hashlib.sha256(data).hexdigest()))
    outer = hashlib.sha256()
    for rel, digest in sorted(entries):
        outer.update(rel + b"\0" + digest.encode("ascii") + b"\n")
    return outer.hexdigest()


def _import_name(tree: Path) -> str:
    """Upstream import name of a vendored tree (lock ``import_name`` or folder)."""
    try:
        lock = json.loads((tree / "vendor.lock.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        lock = {}
    return str(lock.get("import_name") or tree.name.lstrip("_"))


#: Calls whose first argument names a module to import: a string the import
#: statements do not show (``app.setup_extension("sphinx_llm.summary")``
#: loads the *installed* sphinx_llm).
_MODULE_NAME_CALLS = frozenset({"setup_extension", "import_module", "__import__", "find_spec"})


def _call_name(node: ast.Call) -> str:
    """``f`` for ``f(...)`` and ``x.f(...)``; ``""`` otherwise."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def self_imports(root: Path, repo: Path | None = None) -> dict:
    """
    Find absolute imports of a vendored copy's own upstream package.

    Parameters
    ----------
    root : Path
        Folder searched for ``vendor.lock.json`` files.
    repo : Path or None, default=None
        Base for the reported tree paths and for
        :data:`ACKNOWLEDGED_SELF_IMPORTS`; ``None`` uses ``root.parent``.

    Returns
    -------
    dict
        ``trees`` (tree -> import name), ``found`` (unacknowledged
        ``tree/file:line module``), ``acknowledged`` (allowed sites seen) and
        ``stale`` (acknowledged sites no longer present), each sorted.

    Notes
    -----
    Every ``import``/``from`` node is visited (``ast.walk``), so imports in
    functions, ``try`` blocks and ``if TYPE_CHECKING:`` are all reported, and
    so is a literal module name passed to ``setup_extension``,
    ``import_module``, ``__import__`` or ``find_spec``. A file that does not
    parse is reported as ``tree/file: unparsable``.
    """
    repo = repo or root.parent
    trees, found, seen = {}, [], set()
    for lock in sorted(root.rglob("vendor.lock.json")):
        tree = lock.parent
        rel_tree = tree.relative_to(repo).as_posix()
        name = _import_name(tree)
        trees[rel_tree] = name
        for path in sorted(tree.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(tree).as_posix()
            try:
                nodes = ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            except (SyntaxError, UnicodeDecodeError, ValueError):
                found.append(f"{rel_tree}/{rel}: unparsable")
                continue
            for node in nodes:
                if isinstance(node, ast.Import):
                    modules = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    modules = [node.module or ""]
                elif isinstance(node, ast.Call) and _call_name(node) in _MODULE_NAME_CALLS:
                    first = node.args[0] if node.args else None
                    if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                        continue
                    modules = [first.value]
                else:
                    continue
                for module in modules:
                    if module != name and not module.startswith(name + "."):
                        continue
                    key = (rel_tree, rel, module)
                    if key in ACKNOWLEDGED_SELF_IMPORTS:
                        seen.add(key)
                    else:
                        found.append(f"{rel_tree}/{rel}:{node.lineno} {module}")
    stale = sorted(
        f"{t}/{f} {m}" for (t, f, m) in ACKNOWLEDGED_SELF_IMPORTS
        if (t, f, m) not in seen and t in trees
    )
    return {
        "trees": trees,
        "found": sorted(found),
        "acknowledged": sorted(f"{t}/{f} {m}" for (t, f, m) in seen),
        "stale": stale,
    }


def _parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0].strip())
    sub = parser.add_subparsers(dest="command", required=True)
    up = sub.add_parser("upstream", help="pinned vs upstream for every vendor.lock.json")
    up.add_argument("--root", type=Path, default=None)
    up.add_argument("--json", action="store_true")
    rp = sub.add_parser("repro", help="does `make TARGET` give back HEAD's tree?")
    rp.add_argument("target")
    rp.add_argument("--make-dir", default="tools")
    rp.add_argument("--keep", type=Path, default=None)
    rp.add_argument("--json", action="store_true")
    fl = sub.add_parser("floor", help="parse (and import) a vendored copy on a Python floor")
    fl.add_argument("directory", type=Path)
    fl.add_argument("--feature", default="3.8", metavar="X.Y")
    fl.add_argument("--python", default=None)
    fl.add_argument("--path", default=None, help="prepended to sys.path for --import")
    fl.add_argument("--import", dest="imports", action="append", default=[], metavar="MODULE")
    fl.add_argument("--json", action="store_true")
    td = sub.add_parser("tidy", help="apply the repository's text rules to a vendored tree")
    td.add_argument("directory", type=Path)
    td.add_argument("--dry-run", action="store_true")
    td.add_argument("--json", action="store_true")
    hs = sub.add_parser("hash", help="print the portable tree hash of a vendored folder")
    hs.add_argument("directory", type=Path)
    hs.add_argument("--readme", default="README.md")
    pt = sub.add_parser("patch", help="apply scikit-plots' patches to a vendored folder")
    pt.add_argument("directory", type=Path)
    pt.add_argument("patch_dir", type=Path)
    pt.add_argument("--check", action="store_true")
    si = sub.add_parser("selfimports", help="absolute imports of a vendored copy's own upstream")
    si.add_argument("--root", type=Path, default=None)
    si.add_argument("--json", action="store_true")
    return parser


def main(argv=None) -> int:
    """Command line; see the module docstring. Returns the exit status."""
    args = _parser().parse_args(argv)
    if args.command == "upstream":
        root = repo_root()
        rows = upstream(args.root or root / "scikitplot")
        if args.json:
            print(json.dumps(rows, indent=1, sort_keys=True))
        else:
            for r in rows:
                state = r["error"] or (
                    "latest release" if r["pinned_is_latest_release"]
                    else f"latest release {r['latest_release']}, default head {(r['default_head'] or '')[:12]}"
                )
                path = Path(r["path"])
                shown = path.relative_to(root).as_posix() if root in path.parents else r["path"]
                print(f"{shown}: pinned {r['pinned']} -> {state}")
        return 1 if any(r["error"] for r in rows) else 0
    if args.command == "repro":
        result = repro(repo_root(), args.target, args.make_dir, args.keep)
        if args.json:
            print(json.dumps(result, indent=1, sort_keys=True))
        else:
            print(f"make {result['target']}: exit {result['exit']}")
            for key in ("modified", "deleted", "added"):
                for path in result[key]:
                    print(f"{key}: {path}")
            print(f"noise: {len(result['noise'])} files")
        lost = result["modified"] or result["deleted"] or result["added"]
        return 1 if result["exit"] or lost else 0
    if args.command == "selfimports":
        if args.root is None:
            repo = repo_root()
            result = self_imports(repo / "scikitplot", repo=repo)
        else:
            # Inside the checkout, paths stay checkout-relative so that
            # ACKNOWLEDGED_SELF_IMPORTS matches when one tree is checked.
            root = args.root.resolve()
            try:
                repo = repo_root(root)
            except SystemExit:
                repo = root.parent
            result = self_imports(root, repo=repo)
        if args.json:
            print(json.dumps(result, indent=1, sort_keys=True))
        else:
            print(f"selfimports: {len(result['trees'])} vendored trees, "
                  f"{len(result['found'])} found, {len(result['acknowledged'])} acknowledged, "
                  f"{len(result['stale'])} stale")
            for line in result["found"]:
                print(f"  found: {line}")
            for line in result["stale"]:
                print(f"  stale (remove from ACKNOWLEDGED_SELF_IMPORTS): {line}")
        return 1 if result["found"] or result["stale"] else 0
    if args.command == "patch":
        try:
            names = apply_patches(args.directory, args.patch_dir, check=args.check)
        except RuntimeError as exc:
            print(f"vendor_check patch: {exc}", file=sys.stderr)
            return 1
        verb = "apply" if args.check else "applied"
        print(f"patch: {len(names)} {verb}: {', '.join(names) or '(none)'}")
        return 0
    if args.command == "hash":
        if not args.directory.is_dir():
            raise SystemExit(f"vendor_check hash: {args.directory} is not a folder")
        print(f"{TREE_MODE} {tree_hash(args.directory, args.readme)}")
        return 0
    if args.command == "tidy":
        result = tidy(args.directory, dry_run=args.dry_run)
        if args.json:
            print(json.dumps(result, indent=1, sort_keys=True))
        else:
            verb = "would change" if args.dry_run else "changed"
            print(f"tidy: {len(result['changed'])} file(s) {verb}, {len(result['skipped'])} skipped")
            for rel in result["changed"]:
                print(f"  {rel}")
        return 0
    feature = tuple(int(n) for n in args.feature.split("."))
    result = {
        "parse_failures": parse_floor(args.directory, feature),
        "typing_floor": typing_floor(args.directory),
        "imports": {},
    }
    if args.imports:
        if not args.python:
            raise SystemExit("vendor_check floor: --import needs --python")
        result["imports"] = import_floor(args.python, str(args.path or "."), args.imports)
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
    else:
        print(f"parse {args.feature}: {len(result['parse_failures'])} failures")
        for line in result["parse_failures"]:
            print("  " + line)
        print(f"typing names newer than the floor, imported at runtime: {len(result['typing_floor'])}")
        for line in result["typing_floor"]:
            print("  " + line)
        for module, error in sorted(result["imports"].items()):
            print(f"import {module}: {'ok' if error is None else error}")
    failed = result["parse_failures"] or result["typing_floor"] or any(result["imports"].values())
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
