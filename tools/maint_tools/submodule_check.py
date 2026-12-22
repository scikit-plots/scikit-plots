#!/usr/bin/env python3
"""
Test one independent submodule without the full build, and mutation-check it.

Why this exists
---------------
``scikitplot`` has compiled extensions, so an interpreter without them built
(an old CPython, a fresh image, a chat workspace) cannot import the whole
library. Most submodules import nothing else from it, so their test suite
runs under an empty ``scikitplot/__init__.py``: a *stand-in parent* (it
holds only the attributes the copied code imports from ``scikitplot``
itself, such as ``__version__``, each bound as the real ``__init__.py``
binds it: a literal, or a re-export of a copied member). On top
of that, a mutation check proves a pull request's tests guard what it claims:
each listed edit to the source must make the suite fail.

Usage
-----
::

    python -B tools/maint_tools/submodule_check.py standin PKG DEST
        [--with OTHER ...] [--with-auto] [--checkout] [--run PYTHON]
        [--warnings-as-errors] [--json]
        [-- PYTEST_ARG ...]

    python -B tools/maint_tools/submodule_check.py mutate SPEC.json
        [--python PYTHON] [--workdir DIR] [--memory-mib N] [--json]

    python -B tools/maint_tools/submodule_check.py specs

    python -B tools/maint_tools/submodule_check.py lanes LANES.json
        (--matrix | --plan | --requirements --lane X.Y | --run PYTHON --lane X.Y)
        [--workdir DIR] [--only PKG ...] [--json]

``standin`` rebuilds ``DEST`` with ``scikitplot/PKG`` (and every ``--with``
package or module) under a stand-in parent. What the package imports from the
rest of ``scikitplot`` when it is imported is read from its source
(:func:`needed_with`); a name not given is refused with the ``--with`` to add,
or added by ``--with-auto``. ``--checkout`` links the repository folders
beside the package (:data:`CHECKOUT_PLANES`) into ``DEST``, so tests that read
the checkout run instead of skipping. with ``--run`` it runs
``PYTHON -I -m pytest scikitplot/PKG/tests`` there, and the exit status is
pytest's.

``lanes`` reads a lane file (see :func:`load_lanes`; the committed one is
``tools/maint_tools/numpy_floor_lanes.json``): for each Python, the oldest
NumPy it can install, and the submodules whose stand-in suites must pass
there. ``--matrix`` prints the CI matrix, ``--requirements`` a lane's
install pins, ``--plan`` what each lane runs (and fails when a submodule with
tests is neither run nor left out, see :func:`unaccounted`), and ``--run`` checks that the
interpreter and its NumPy are the lane's, then runs each suite. Exit status:
0 when every suite passes, 1 when one fails, 2 when the file or the
interpreter is unusable.

``specs`` runs no test: it checks that every committed spec still quotes code
that is there exactly once (:func:`stale_specs`). A pre-commit hook runs it.

``mutate`` reads a spec (see :func:`load_spec`), runs the unmutated suite
once (it must pass, or nothing is concluded), then each mutation in a fresh
stand-in. Exit status: 0 when every mutation is killed, 1 when one survives,
2 when the spec or the baseline is unusable. A test that skips kills
nothing, so when a mutant survives and the baseline skipped tests (a missing
optional dependency, say), the output says so (``baseline_skipped`` with
``--json``): rerun with a ``--python`` that has the dependencies before
calling the test weak.

Spec format
-----------
::

    {
      "package": "rank_bm25",
      "with": [],
      "pytest_args": ["-x", "-q"],
      "memory_mib": 8000,
      "mutations": [
        {"label": "...", "file": "_adaptive.py", "old": "...", "new": "..."}
      ]
    }

``file`` is relative to ``scikitplot/<package>``; ``old`` must occur in it
exactly once, so a spec that no longer matches the source fails loudly
instead of testing nothing. ``with``, ``pytest_args``, ``memory_mib``,
``warnings_as_errors`` and ``test_paths`` are optional; ``--memory-mib``
overrides the spec's value. ``test_paths`` lists what pytest runs, relative
to ``scikitplot/<package>`` (default ``["tests"]``): a package whose tests
sit deeper, such as ``_externals``, names them
(``["_sphinx_ext/_sphinx_ai_assistant/tests/_utils"]``). A path that is not
in the stand-in is an error, not an empty run.

A maintenance tool is not a package: its tests find it by relative path and
often find the checkout by its ``scikitplot/``, ``maintenances/`` and
``plugins/`` folders. For one, give ``tests`` instead of ``package``::

    {
      "tests": ["maintenances/_repo/_maintenance/tests/test_orient_deliver.py"],
      "pytest_args": ["-x", "-q"],
      "mutations": [
        {"label": "...", "file": "maintenances/_repo/_maintenance/tools/orient.py",
         "old": "...", "new": "..."}
      ]
    }

Then ``tests`` and ``file`` are relative to the checkout root. The checkout
is copied once (:func:`copy_checkout`: the files ``git ls-files`` lists,
tracked and untracked but not ignored), each mutation edits one file of the
copy and puts it back, and pytest runs without the root ``pytest.ini``
(``-c`` the null device) and without writing bytecode. ``with`` and
``warnings_as_errors`` apply to packages only.

Code that needs compiled extensions (most of ``scikitplot``: ``api``,
``metrics``, ...) cannot run from a copy or a stand-in, which have none. For
it, add ``"against": "installed"`` to a ``tests`` spec, build and install the
branch, and pass that interpreter as ``--python``: the mutations then edit
the installed files and pytest runs the installed copies of ``tests`` (the
wheel ships them), from a folder outside the checkout. Every named file must
first equal its checkout copy byte for byte, or the run stops with "rebuild
and reinstall" (:func:`_mutate_installed`)::

    {
      "against": "installed",
      "tests": ["scikitplot/api/decomposition/tests/test__projection.py"],
      "mutations": [
        {"label": "...", "file": "scikitplot/api/decomposition/_projection.py",
         "old": "...", "new": "..."}
      ]
    }

Notes
-----
**User notes.** Committed specs live in ``tools/maint_tools/mutations/``;
rerun one after changing the code it covers. Run with an interpreter that has
a regular install of scikit-plots (a wheel) or none: an editable install's
import hook answers for ``scikitplot`` before the copy, so a run whose tests
lie under ``scikitplot/`` is refused up front with that reason
(:func:`refuse_editable`), instead of failing with an import-path mismatch
or testing the checkout while every mutation survives. A survived mutation means a
test is missing, or the edit does not change behaviour (then drop it from
the spec, with the reason in the commit). In a lane file every exception
(a package's lowest Python, a deselected test, a lane's extra pin) carries
its reason, usually a ledger note, so it is removed when the cause is.

**Developer notes.** Standard library only; no import of ``scikitplot``.
Python 3.8 and newer. ``DEST`` is rebuilt from scratch on every run, and only
a directory carrying the marker file :data:`MARKER` (or an empty or absent
one) is ever deleted, so a mistyped path cannot remove unrelated files.
``--memory-mib`` caps each pytest process's address space (POSIX
``RLIMIT_AS``), for mutations that remove a memory bound.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

#: Marker file identifying a directory this tool created.
MARKER = ".scikitplot-standin"
#: Repository folders a test may read beside the package (the maintenance
#: plane, the vendored libraries, the plugins, the docs, the tools). Without
#: them such a test skips itself, and a stand-in run reports green for a test
#: CI then fails. Folders only: a linked ``pyproject.toml`` would change the
#: pytest settings the stand-in runs under.
CHECKOUT_PLANES = ("maintenances", "libs", "plugins", "docs", "tools")
#: Lines of pytest output kept when a run fails.
_TAIL_LINES = 40
#: ``pytest.ini`` written for ``warnings_as_errors``.
PYTEST_INI_ERRORS = "[pytest]\nfilterwarnings = error\n"
_PACKAGE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: The distribution whose editable install claims the import name ``scikitplot``.
DISTRIBUTION = "scikit-plots"
#: Prints the ``url`` of an editable install of ``sys.argv[1]`` (PEP 610
#: ``direct_url.json``), or null, as JSON. Reads metadata only: importing
#: the package would let an editable finder rebuild it.
_EDITABLE_PROBE = (
    "import json, sys\n"
    "from importlib import metadata\n"
    "url = None\n"
    "try:\n"
    "    text = metadata.distribution(sys.argv[1]).read_text('direct_url.json')\n"
    "except metadata.PackageNotFoundError:\n"
    "    text = None\n"
    "if text:\n"
    "    try:\n"
    "        data = json.loads(text)\n"
    "    except ValueError:\n"
    "        data = {}\n"
    "    info = data.get('dir_info') if isinstance(data, dict) else None\n"
    "    if isinstance(info, dict) and info.get('editable') is True:\n"
    "        url = data.get('url') or ''\n"
    "print(json.dumps(url))\n"
)
_IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc")


def repo_root(start: Path | None = None) -> Path:
    """
    Return the checkout root: the nearest parent holding ``scikitplot/__init__.py``.

    Parameters
    ----------
    start : Path, optional
        Where to start; this file's folder when omitted.

    Returns
    -------
    Path
        The checkout root.

    Raises
    ------
    SystemExit
        If no parent holds the package.
    """
    here = (start or Path(__file__)).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "scikitplot" / "__init__.py").is_file():
            return candidate
    raise SystemExit("submodule_check: could not locate the repository root")


def _require_package(root: Path, name: str, *, module_ok: bool = False) -> Path:
    """
    Return ``scikitplot/<name>`` (a package), or ``scikitplot/<name>.py``.

    A single module is accepted only when ``module_ok``: the package under
    test must be a package, but what it needs beside it may be one file (the
    core's ``_distributions.py``, say).
    """
    if not _PACKAGE.fullmatch(name):
        raise ValueError(f"package name must be an identifier, got {name!r}")
    path = root / "scikitplot" / name
    if (path / "__init__.py").is_file():
        return path
    module = root / "scikitplot" / f"{name}.py"
    if module_ok and module.is_file():
        return module
    kind = "a package or a module" if module_ok else "a package"
    raise ValueError(f"scikitplot/{name} is not {kind} in {root}")


_DEFERRED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _is_type_checking(node) -> bool:
    """Whether ``node`` is ``if TYPE_CHECKING:`` (or ``typing.TYPE_CHECKING``)."""
    if not isinstance(node, ast.If):
        return False
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _import_time_nodes(tree):
    """Yield the import statements a module runs when it is imported."""
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, _DEFERRED) or _is_type_checking(node):
            continue  # runs only when called, or never
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        stack.extend(ast.iter_child_nodes(node))


def _is_member(root: Path, name: str) -> bool:
    """Whether ``scikitplot/<name>`` is a package or ``scikitplot/<name>.py`` a module."""
    base = root / "scikitplot" / name
    return (base / "__init__.py").is_file() or base.with_suffix(".py").is_file()


def _parent_refs(root: Path, name: str):
    """
    What ``name`` takes from the rest of ``scikitplot`` when it is imported.

    Returns
    -------
    tuple of (set of str, set of str)
        The members (packages or modules under ``scikitplot/``) and the
        attributes of ``scikitplot`` itself (``__version__``, say) that a
        file of ``name``, its tests included, imports at import time.

    Notes
    -----
    **Developer.** ``from <parent> import x`` (relative, reaching
    ``scikitplot``, or ``from scikitplot import x``) names a member when
    ``scikitplot/x`` is a package or a module, and otherwise an attribute set
    by ``scikitplot/__init__.py``. Every other form names a member, existing
    or not: :func:`needed_with` refuses one that does not exist.
    """
    base = root / "scikitplot" / name
    files = sorted(base.rglob("*.py")) if base.is_dir() else [base.with_suffix(".py")]
    members, attributes = set(), set()
    for path in files:
        depth = len(path.relative_to(root / "scikitplot").parts) - 1
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in _import_time_nodes(tree):
            names_from_parent = []
            if isinstance(node, ast.ImportFrom) and node.level > depth:
                if node.level != depth + 1:
                    continue  # above scikitplot itself: not this checkout's code
                if node.module:
                    members.add(node.module.split(".")[0])
                else:
                    names_from_parent = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                module = node.module or ""
                if module.startswith("scikitplot."):
                    members.add(module.split(".")[1])
                elif module == "scikitplot":
                    names_from_parent = [alias.name for alias in node.names]
            elif isinstance(node, ast.Import):
                members.update(
                    alias.name.split(".")[1]
                    for alias in node.names
                    if alias.name.startswith("scikitplot.")
                )
            for item in names_from_parent:
                (members if _is_member(root, item) else attributes).add(item)
    members.discard(name)
    return members, attributes


def parent_imports(root: Path, name: str) -> set:
    """
    Names under ``scikitplot/`` that ``name`` imports when it is imported.

    Parameters
    ----------
    root : Path
        Checkout root.
    name : str
        A package or a single module under ``scikitplot/``.

    Returns
    -------
    set of str
        Each ``scikitplot.<x>`` (``x`` not ``name`` itself) that a file of
        ``name``, its tests included, imports at import time: relative
        imports reaching above ``name``, and absolute ``scikitplot.<x>``.
        Attributes of ``scikitplot`` itself are not listed
        (:func:`root_attributes`).

    Notes
    -----
    **Developer.** Read from the source with :mod:`ast`; nothing is imported
    or run. An import inside a function or a lambda, or under
    ``if TYPE_CHECKING:``, is left out: it does not run when the package is
    imported, so a stand-in does not need it. Class bodies and top-level
    ``try``/``if`` blocks do run, so their imports count.
    """
    return _parent_refs(root, name)[0]


def root_attributes(root: Path, name: str) -> set:
    """
    Attributes of ``scikitplot`` itself that ``name`` imports when imported.

    Returns
    -------
    set of str
        Names in ``from .. import x`` or ``from scikitplot import x`` that
        are not a package or a module under ``scikitplot/`` (``__version__``,
        say): the stand-in parent must define them (:func:`build`,
        :func:`root_definitions`).
    """
    return _parent_refs(root, name)[1]


def root_definitions(root: Path) -> dict:
    """
    What ``scikitplot/__init__.py`` binds at its top level, statement by statement.

    Returns
    -------
    dict
        ``name -> (line, member)``: ``line`` is a Python statement that binds
        ``name`` in a stand-in parent, and ``member`` the package or module
        under ``scikitplot/`` it imports (``None`` for a literal). Two forms
        count: ``name = <literal>`` (``line`` repeats the value) and
        ``from .x import y [as name]`` or ``from . import x [as name]``
        (``line`` repeats the import). A later binding wins, as at run time;
        a later binding of any other form removes the name.

    Notes
    -----
    **Developer.** Only unconditional top-level statements are read: one
    under ``try``/``if`` may not run, so it is not copied. Nothing is
    imported or evaluated beyond :func:`ast.literal_eval`.
    """
    path = root / "scikitplot" / "__init__.py"
    if not path.is_file():
        return {}
    found = {}
    for node in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    found.pop(target.id, None)
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    value = ast.literal_eval(node.value)
                except ValueError:
                    continue  # not a literal: the name stays unbound here
                found[node.targets[0].id] = (f"{node.targets[0].id} = {value!r}", None)
        elif isinstance(node, ast.ImportFrom) and node.level == 1:
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                member = node.module.split(".")[0] if node.module else alias.name
                suffix = f" as {alias.asname}" if alias.asname else ""
                found[bound] = (f"from .{node.module or ''} import {alias.name}{suffix}", member)
    return found


def needed_with(root: Path, package: str, extra=()) -> list:
    """
    Every name ``package`` and ``extra`` need beside them, transitively.

    Returns
    -------
    list of str
        Sorted names not already given, each a package or a module under
        ``scikitplot/``.
    """
    given = {package, *extra}
    pending, needed = sorted(given), set()
    definitions = root_definitions(root)
    while pending:
        current = pending.pop()
        members, attributes = _parent_refs(root, current)
        members |= {
            definitions[a][1]
            for a in attributes
            if a in definitions and definitions[a][1] is not None
        }
        for name in sorted(members):
            if name not in given and name not in needed:
                _require_package(root, name, module_ok=True)
                needed.add(name)
                pending.append(name)
    return sorted(needed)


def build(
    dest: Path,
    package: str,
    *,
    root: Path,
    extra=(),
    warnings_as_errors=False,
    auto_with=False,
    checkout=False,
) -> Path:
    """
    Rebuild a stand-in parent at ``dest`` holding ``package`` and ``extra``.

    Parameters
    ----------
    dest : Path
        Target: absent, empty, or an earlier stand-in (carrying :data:`MARKER`).
    package : str
        The package under ``scikitplot/`` to test.
    root : Path
        Checkout root to copy from.
    extra : iterable of str, optional
        Further packages, or single modules (``name`` for
        ``scikitplot/name.py``), under ``scikitplot/`` the package needs.
    warnings_as_errors : bool, optional
        Write a ``pytest.ini`` that turns every warning into an error.
    auto_with : bool, optional
        Add every name :func:`needed_with` finds instead of refusing.
    checkout : bool, optional
        Link each :data:`CHECKOUT_PLANES` folder of ``root`` into ``dest``
        (:func:`link_checkout`).

    Returns
    -------
    Path
        ``dest``.

    Raises
    ------
    ValueError
        If a name is not a package, ``dest`` holds files this tool did not
        create, or the copied code imports an attribute of ``scikitplot``
        that ``scikitplot/__init__.py`` does not bind to a literal or a
        re-export (:func:`root_attributes`, :func:`root_definitions`).
    """
    sources = [_require_package(root, package)]
    sources += [_require_package(root, name, module_ok=True) for name in extra]
    missing = needed_with(root, package, extra)
    if missing and not auto_with:
        flags = " ".join(f"--with {name}" for name in missing)
        raise ValueError(
            f"scikitplot/{package} needs {', '.join('scikitplot.' + m for m in missing)} "
            f"when it is imported; add {flags} (or --with-auto)"
        )
    sources += [_require_package(root, name, module_ok=True) for name in missing]
    attributes = sorted(
        set().union(*(root_attributes(root, name) for name in [package, *extra, *missing]))
    )
    definitions = root_definitions(root)
    unmet = [name for name in attributes if name not in definitions]
    if unmet:
        raise ValueError(
            f"scikitplot/{package} imports {', '.join('scikitplot.' + n for n in unmet)} "
            "at import time, which scikitplot/__init__.py does not bind to a literal "
            "or a re-export: a stand-in parent cannot provide it"
        )
    dest = Path(dest)
    if dest.exists():
        if not dest.is_dir():
            raise ValueError(f"{dest} exists and is not a directory")
        if any(dest.iterdir()) and not (dest / MARKER).is_file():
            raise ValueError(
                f"{dest} is not empty and was not created by this tool "
                f"(no {MARKER}); refusing to delete it"
            )
        shutil.rmtree(dest)
    parent = dest / "scikitplot"
    parent.mkdir(parents=True)
    (dest / MARKER).write_text("stand-in parent; safe to delete\n", encoding="utf-8")
    (parent / "__init__.py").write_text(
        "".join(f"{definitions[name][0]}\n" for name in attributes), encoding="utf-8"
    )
    if warnings_as_errors:
        (dest / "pytest.ini").write_text(PYTEST_INI_ERRORS, encoding="utf-8")
    for source in sources:
        if source.is_dir():
            shutil.copytree(source, parent / source.name, ignore=_IGNORE)
        else:
            shutil.copy2(source, parent / source.name)
    if checkout:
        link_checkout(dest, root=root)
    return dest


def link_checkout(dest: Path, *, root: Path) -> list:
    """
    Link the repository folders beside the package into a stand-in.

    Parameters
    ----------
    dest : Path
        A stand-in built by :func:`build`.
    root : Path
        Checkout root the folders are linked from.

    Returns
    -------
    list of str
        The :data:`CHECKOUT_PLANES` names linked, in order; a folder the
        checkout does not have is left out.

    Raises
    ------
    ValueError
        If ``dest`` is not a stand-in, or the system refuses a symlink.

    Notes
    -----
    **User notes.** Tests that read the repository (records, rules, docs)
    look for ``maintenances/`` beside ``scikitplot/`` and skip when it is not
    there. Link the folders to run them, as a checkout in CI does.

    **Developer notes.** The folders are symlinked, not copied: they are large,
    the tests only read them, and a link always shows the current files. Only
    the package is copied, so a mutation still changes the copy alone.
    :func:`build` removes an earlier stand-in with :func:`shutil.rmtree`, which
    unlinks a symlink without following it, so a rebuild never touches the
    linked folders.
    """
    dest = Path(dest)
    if not (dest / MARKER).is_file():
        raise ValueError(f"{dest} is not a stand-in (no {MARKER})")
    linked = []
    for name in CHECKOUT_PLANES:
        source = Path(root) / name
        if not source.is_dir():
            continue
        try:
            (dest / name).symlink_to(source.resolve(), target_is_directory=True)
        except OSError as exc:
            raise ValueError(f"cannot link {source} into {dest}: {exc}") from exc
        linked.append(name)
    return linked


def _limit(memory_mib):
    """Return a ``preexec_fn`` capping the address space, or ``None``."""
    if not memory_mib:
        return None
    import resource  # noqa: PLC0415 - POSIX only, used only when asked

    cap = int(memory_mib) * 1024 * 1024

    def apply():  # pragma: no cover - runs in the child
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    return apply


def run_tests(dest: Path, package, *, python: str, args=(), memory_mib=None, targets=None,
              test_paths=("tests",)):
    """
    Run ``package``'s tests in the stand-in at ``dest``.

    Parameters
    ----------
    dest : Path
        A stand-in built by :func:`build`.
    package : str
        The package whose tests are run.
    python : str
        Interpreter with pytest installed.
    args : sequence of str, optional
        Extra pytest arguments.
    memory_mib : int or None, optional
        Address-space cap per run (POSIX).
    targets : sequence of str, optional
        Test paths relative to ``dest`` to run instead of ``package``'s
        folder (a checkout copy, :func:`copy_checkout`). The root
        ``pytest.ini`` is then not read and no bytecode is written.
    test_paths : sequence of str, optional
        What to run, relative to ``scikitplot/<package>`` in the stand-in;
        ignored with ``targets``.

    Returns
    -------
    dict
        ``{"status": int, "summary": str, "tail": list of str}``: pytest's
        exit status, the last line it printed (its last error line when it
        printed nothing, as for a collection error), and, when it failed, its
        last :data:`_TAIL_LINES` lines of output.

    Raises
    ------
    ValueError
        If a test path is not a plain relative path or is not in the stand-in
        (pytest would collect nothing, or another folder, and still exit).
    """
    if targets is None:
        paths = _package_tests(package, test_paths)
        missing = [path for path in paths if not (Path(dest) / path).exists()]
        if missing:
            raise ValueError(f"no such test path in the stand-in: {missing}")
        command = [
            python, "-I", "-m", "pytest", "-p", "no:cacheprovider",
            f"--rootdir={dest}", *paths, *args,
        ]  # fmt: skip
    else:
        # -B, not PYTHONDONTWRITEBYTECODE: -I ignores PYTHON* variables.
        command = [
            python, "-I", "-B", "-m", "pytest", "-p", "no:cacheprovider",
            "-c", os.devnull, f"--rootdir={dest}", *targets, *args,
        ]  # fmt: skip
    done = subprocess.run(
        command,
        cwd=str(dest),
        capture_output=True,
        text=True,
        preexec_fn=_limit(memory_mib),  # noqa: PLW1509 - only sets a limit
        check=False,
    )
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    errors = [line for line in done.stderr.splitlines() if line.strip()]
    # pytest prints usage errors to stderr, followed by context lines
    # ("rootdir: ..."), so the informative line is the last one naming an error.
    flagged = [line for line in errors if "error" in line.lower()]
    summary = lines[-1] if lines else (flagged or errors or [""])[-1]
    tail = (lines + errors)[-_TAIL_LINES:] if done.returncode else []
    return {"status": done.returncode, "summary": summary, "tail": tail}


def editable_install(python: str, distribution: str = DISTRIBUTION):
    """
    Return where ``python`` has ``distribution`` installed in editable mode.

    Parameters
    ----------
    python : str
        Interpreter to ask.
    distribution : str, optional
        Distribution name; :data:`DISTRIBUTION` by default.

    Returns
    -------
    str or None
        The install's ``url`` from its PEP 610 ``direct_url.json`` (``""``
        when it names none) for an editable install; ``None`` for a regular
        install or none.

    Raises
    ------
    ValueError
        If ``python`` cannot be run or its answer is not the probe's.

    Notes
    -----
    **Developer.** The probe (:data:`_EDITABLE_PROBE`) runs isolated
    (``-I``) and reads metadata only, never importing the package: a
    meson-python editable finder rebuilds on import.
    """
    try:
        done = subprocess.run(
            [python, "-I", "-c", _EDITABLE_PROBE, distribution],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
    except OSError as exc:
        raise ValueError(f"cannot run {python}: {exc}") from None
    answered, url = done.returncode == 0, None
    if answered:
        try:
            url = json.loads(done.stdout)
        except ValueError:
            answered = False
    if not answered or not (url is None or isinstance(url, str)):
        detail = (done.stderr.strip().splitlines() or [""])[-1]
        raise ValueError(f"cannot ask {python} about {distribution}: {detail}")
    return url


def refuse_editable(python: str, targets, *, option: str = "--python") -> None:
    """
    Refuse a run whose tests would import the checkout instead of the copy.

    Parameters
    ----------
    python : str
        Interpreter that will run pytest.
    targets : sequence of str
        Test paths relative to the copy's root.
    option : str, optional
        The command-line option that chooses ``python``, for the message.

    Raises
    ------
    ValueError
        If a target lies under ``scikitplot/`` and ``python`` has
        :data:`DISTRIBUTION` installed in editable mode.

    Notes
    -----
    **User.** An editable install's import hook answers for ``scikitplot``
    before any path entry, so tests under ``scikitplot/`` in the copy would
    import the checkout: the baseline fails with an import-path mismatch,
    or, worse, every mutation survives. Run with an interpreter that has a
    regular install (a wheel) or none. A maintenance tool's tests outside
    ``scikitplot/`` load their tool by path and are not affected.
    """
    if not any(target == "scikitplot" or target.startswith("scikitplot/") for target in targets):
        return
    url = editable_install(python)
    if url is not None:
        raise ValueError(
            f"{python} has {DISTRIBUTION} installed in editable mode ({url or 'no url'}); "
            "its import hook answers for 'scikitplot' before the copy, so the tests "
            "would run the checkout, not the mutated copy. Pass "
            f"{option} with an interpreter that has a regular install (a wheel) or none"
        )


def _package_tests(package: str, test_paths) -> list:
    """Return ``scikitplot/<package>/<path>`` for each of ``test_paths``, checked."""
    if isinstance(test_paths, str) or not test_paths:
        raise ValueError(f"'test_paths' must be a non-empty list of paths, got {test_paths!r}")
    return [
        f"scikitplot/{package}/{_relative(path, 'each of test_paths')}"
        for path in test_paths
    ]


def _relative(value, what: str) -> str:
    """Return ``value`` if it is a plain relative POSIX path, else raise."""
    parts = value.split("/") if isinstance(value, str) else []
    if not parts or not value or value.startswith("/") or "\\" in value or any(
        part in ("", ".", "..") for part in parts
    ):
        raise ValueError(f"{what} must be a relative path inside the checkout: {value!r}")
    return value


def copy_checkout(root: Path, dest: Path) -> Path:
    """
    Copy the checkout's working files to ``dest``, rebuilding it.

    Parameters
    ----------
    root : Path
        Checkout root (a git work tree).
    dest : Path
        Target: absent, empty, or an earlier copy (carrying :data:`MARKER`).

    Returns
    -------
    Path
        ``dest``.

    Raises
    ------
    ValueError
        If git is missing or fails, or ``dest`` holds files this tool did not
        write.

    Notes
    -----
    **Developer notes.** The files are those ``git ls-files -z -c -o
    --exclude-standard`` lists: tracked and untracked, without ignored build
    output, ``__pycache__`` or ``.git``, so the copy is the working state a
    test sees, uncommitted edits included. A tracked file deleted from the
    work tree is skipped; symbolic links are copied as links.
    """
    git = shutil.which("git")
    if git is None:
        raise ValueError("a 'tests' spec needs git to list the checkout's files")
    done = subprocess.run(  # noqa: S603 - fixed arguments, no shell
        [git, "-C", str(root), "ls-files", "-z", "-c", "-o", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise ValueError(f"git ls-files failed in {root}: {done.stderr.strip()}")
    dest = Path(dest)
    if dest.exists():
        if not dest.is_dir():
            raise ValueError(f"{dest} exists and is not a directory")
        if any(dest.iterdir()) and not (dest / MARKER).is_file():
            raise ValueError(
                f"{dest} is not empty and was not created by this tool "
                f"(no {MARKER}); refusing to delete it"
            )
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    (dest / MARKER).write_text("checkout copy; safe to delete\n", encoding="utf-8")
    for rel in sorted(set(filter(None, done.stdout.split("\0")))):
        source = Path(root) / rel
        if not (source.is_file() or source.is_symlink()):
            continue
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest / rel, follow_symlinks=False)
    return dest


def load_spec(path: Path) -> dict:
    """
    Read and validate a mutation spec.

    Parameters
    ----------
    path : Path
        JSON file in the format of the module docstring.

    Returns
    -------
    dict
        The spec, with ``with`` and ``pytest_args`` defaulted.

    Raises
    ------
    ValueError
        If the file cannot be read or parsed, a key is missing or has the
        wrong type, or labels repeat.
    """
    try:
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read spec {path}: {exc}") from None
    if not isinstance(spec, dict) or ("package" in spec) == ("tests" in spec):
        raise ValueError("spec needs exactly one of 'package' (a string) or 'tests'")
    if "package" in spec and not isinstance(spec["package"], str):
        raise ValueError("spec needs a string 'package'")
    if "tests" in spec:
        tests = spec["tests"]
        if not isinstance(tests, list) or not tests:
            raise ValueError("'tests' must be a non-empty list of paths")
        for one in tests:
            _relative(one, "each of 'tests'")
        if spec.get("with") or spec.get("warnings_as_errors") or "test_paths" in spec:
            raise ValueError(
                "'with', 'warnings_as_errors' and 'test_paths' apply to a 'package' spec only"
            )
    else:
        _package_tests(spec["package"], spec.setdefault("test_paths", ["tests"]))
    against = spec.setdefault("against", "checkout")
    if against not in AGAINST:
        raise ValueError(f"'against' must be one of {sorted(AGAINST)}, got {against!r}")
    if against == "installed":
        if "tests" not in spec:
            raise ValueError("'against': 'installed' applies to a 'tests' spec only")
        outside = [
            path
            for path in [*spec["tests"], *(m.get("file", "") for m in spec.get("mutations") or [])]
            if not str(path).startswith("scikitplot/")
        ]
        if outside:
            raise ValueError(
                f"'against': 'installed' mutates and runs files of the installed package "
                f"only; these are not under scikitplot/: {outside}"
            )
    spec.setdefault("with", [])
    spec.setdefault("pytest_args", ["-x", "-q"])
    spec.setdefault("memory_mib", None)
    spec.setdefault("warnings_as_errors", False)
    if not isinstance(spec["warnings_as_errors"], bool):
        raise ValueError("'warnings_as_errors' must be a bool")
    memory = spec["memory_mib"]
    if memory is not None and (isinstance(memory, bool) or not isinstance(memory, int) or memory <= 0):
        raise ValueError(f"'memory_mib' must be a positive integer, got {memory!r}")
    mutations = spec.get("mutations")
    if not isinstance(mutations, list) or not mutations:
        raise ValueError("spec needs a non-empty list 'mutations'")
    labels = set()
    for item in mutations:
        keys = ("label", "file", "old", "new")
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in keys):
            raise ValueError(f"each mutation needs string {keys}: {item!r}")
        if item["label"] in labels:
            raise ValueError(f"mutation label repeats: {item['label']!r}")
        if "tests" in spec:
            _relative(item["file"], f"mutation {item['label']!r} 'file'")
        labels.add(item["label"])
    return spec


def stale_specs(root: Path, folder: Path | None = None) -> list[str]:
    """
    Name the mutation specs that no longer fit the code they quote.

    Parameters
    ----------
    root : Path
        The checkout.
    folder : Path, optional
        Where the specs are; ``tools/maint_tools/mutations`` by default.

    Returns
    -------
    list of str
        One line for each spec that cannot be read, test file that is gone,
        or quoted text that is not in its file exactly once. Empty when every
        spec can run.

    Notes
    -----
    Runs no test, so it is fast enough for every push. A spec goes stale when
    somebody edits the code it quotes, mostly without knowing the spec.
    """
    found = []
    for path in sorted((folder or root / "tools" / "maint_tools" / "mutations").glob("*.json")):
        try:
            spec = load_spec(path)
        except ValueError as exc:
            found.append(f"{path.name}: {exc}")
            continue
        base = root if "tests" in spec else root / "scikitplot" / spec["package"]
        found += [f"{path.name}: no test {one}" for one in spec.get("tests", []) if not (root / one).is_file()]
        for item in spec["mutations"]:
            try:
                times = (base / item["file"]).read_text(encoding="utf-8").count(item["old"])
            except OSError:
                found.append(f"{path.name}: {item['label']!r}: no file {item['file']}")
                continue
            if times != 1:
                found.append(
                    f"{path.name}: {item['label']!r}: its 'old' text is {times} times in "
                    f"{item['file']}, not once; quote the code as it is now"
                )
    return found


_SKIPPED = re.compile(r"\b(\d+) skipped\b")


def skipped_in(summary: str) -> int:
    """
    Return how many tests a pytest summary line reports as skipped.

    Parameters
    ----------
    summary : str
        pytest's last line, for example ``"40 passed, 3 skipped in 1.2s"``.

    Returns
    -------
    int
        The skipped count, ``0`` when the line names none.

    Notes
    -----
    A test that skips (``pytest.importorskip``, a missing server) kills no
    mutant, so a mutant only it would catch is reported as a survivor. The
    count in the baseline is what tells a weak test from a missing optional
    dependency.
    """
    found = _SKIPPED.search(summary or "")
    return int(found.group(1)) if found else 0


def mutate(spec: dict, *, root: Path, python: str, workdir: Path, memory_mib=None):
    """
    Run the baseline and every mutation of ``spec``.

    Parameters
    ----------
    spec : dict
        A spec from :func:`load_spec`.
    root : Path
        Checkout root.
    python : str
        Interpreter with pytest installed.
    workdir : Path
        Where the stand-ins are built (each one is rebuilt in place).
    memory_mib : int or None, optional
        Address-space cap per run.

    Returns
    -------
    dict
        ``{"baseline": {...}, "results": [{"label", "killed", "summary"}]}``.

    Raises
    ------
    ValueError
        If the baseline fails, a mutation's ``old`` does not occur exactly
        once in its file, or ``python`` has an editable install that would
        import the checkout instead of the copy (:func:`refuse_editable`).
    """
    if spec.get("against") == "installed":
        return _mutate_installed(spec, root=root, python=python, workdir=workdir,
                                 memory_mib=memory_mib)
    if "tests" in spec:
        return _mutate_tool(spec, root=root, python=python, workdir=workdir,
                            memory_mib=memory_mib)
    package = spec["package"]
    test_paths = spec.get("test_paths", ["tests"])
    refuse_editable(python, _package_tests(package, test_paths))
    dest = Path(workdir) / "standin"
    build(
        dest,
        package,
        root=root,
        extra=spec["with"],
        warnings_as_errors=spec["warnings_as_errors"],
    )
    args = spec["pytest_args"]
    baseline = run_tests(dest, package, python=python, args=args, memory_mib=memory_mib,
                         test_paths=test_paths)
    if baseline["status"] != 0:
        raise ValueError(f"the unmutated suite does not pass: {baseline['summary']}")
    results = []
    for item in spec["mutations"]:
        build(
            dest,
            package,
            root=root,
            extra=spec["with"],
            warnings_as_errors=spec["warnings_as_errors"],
        )
        target = dest / "scikitplot" / package / item["file"]
        text = target.read_text(encoding="utf-8")
        count = text.count(item["old"])
        if count != 1:
            raise ValueError(
                f"mutation {item['label']!r}: 'old' occurs {count} times in "
                f"{item['file']}; it must occur exactly once"
            )
        target.write_text(text.replace(item["old"], item["new"]), encoding="utf-8")
        run = run_tests(dest, package, python=python, args=args, memory_mib=memory_mib,
                        test_paths=test_paths)
        results.append(
            {"label": item["label"], "killed": run["status"] != 0, "summary": run["summary"]}
        )
    return {"baseline": baseline, "results": results}


def _mutate_tool(spec: dict, *, root: Path, python: str, workdir: Path, memory_mib=None):
    """Run a ``tests`` spec in one checkout copy (see :func:`mutate`)."""
    refuse_editable(python, spec["tests"])
    dest = copy_checkout(root, Path(workdir) / "checkout")
    targets, args = spec["tests"], spec["pytest_args"]
    texts = {}
    for item in spec["mutations"]:
        target = dest / item["file"]
        if not target.is_file():
            raise ValueError(f"mutation {item['label']!r}: no file {item['file']}")
        text = texts.setdefault(item["file"], target.read_text(encoding="utf-8"))
        count = text.count(item["old"])
        if count != 1:
            raise ValueError(
                f"mutation {item['label']!r}: 'old' occurs {count} times in "
                f"{item['file']}; it must occur exactly once"
            )
    baseline = run_tests(dest, None, python=python, args=args, memory_mib=memory_mib,
                         targets=targets)
    if baseline["status"] != 0:
        raise ValueError(f"the unmutated suite does not pass: {baseline['summary']}")
    results = []
    for item in spec["mutations"]:
        target, text = dest / item["file"], texts[item["file"]]
        target.write_text(text.replace(item["old"], item["new"]), encoding="utf-8")
        try:
            run = run_tests(dest, None, python=python, args=args, memory_mib=memory_mib,
                            targets=targets)
        finally:
            target.write_text(text, encoding="utf-8")
        results.append(
            {"label": item["label"], "killed": run["status"] != 0, "summary": run["summary"]}
        )
    return {"baseline": baseline, "results": results}



#: Where a spec's tests run and its mutations land: a copy of the checkout
#: (the default) or the files of an installed build (``"installed"``).
AGAINST = frozenset({"checkout", "installed"})
#: Prints, as JSON, the folders the top-level package is found in, without
#: importing it (``find_spec`` of a top-level name runs none of its code).
_FIND_PACKAGE = (
    "import importlib.util, json, sys\n"
    "spec = importlib.util.find_spec(sys.argv[1])\n"
    "print(json.dumps(list(spec.submodule_search_locations or []) if spec else []))\n"
)


def installed_root(python: str, root: Path, *, package: str = "scikitplot") -> Path:
    """
    Return the folder that holds ``python``'s regular install of ``package``.

    Parameters
    ----------
    python : str
        The interpreter whose install is used.
    root : Path
        The checkout, which the install must not be.
    package : str, optional
        The top-level package.

    Returns
    -------
    Path
        The folder containing ``package/`` (``site-packages``, usually).

    Raises
    ------
    ValueError
        If ``python`` has no install of ``package``, has an editable one, or
        finds it in the checkout itself.

    Notes
    -----
    The lookup runs under ``-I`` in a fresh temporary folder, so neither the
    working directory nor ``PYTHONPATH`` can make the checkout look installed.
    """
    refuse_editable(python, [f"{package}/"])
    with tempfile.TemporaryDirectory(prefix="submodule-check-find-") as neutral:
        done = subprocess.run(
            [python, "-I", "-c", _FIND_PACKAGE, package],
            cwd=neutral, capture_output=True, text=True, check=False,
        )  # fmt: skip
    try:
        folders = json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else []
    except (ValueError, IndexError):
        folders = []
    if len(folders) != 1:
        raise ValueError(
            f"{python} has no regular install of {package} (found {folders or 'none'}); "
            "'against': 'installed' needs a built wheel or a non-editable install"
        )
    found = Path(folders[0]).resolve()
    if found == (Path(root) / package).resolve():
        raise ValueError(f"{python} finds {package} in the checkout itself, not an install")
    return found.parent


def _mutate_installed(spec: dict, *, root: Path, python: str, workdir: Path,
                      memory_mib=None, site: Path | None = None):
    """
    Run an ``"against": "installed"`` spec on an installed build (see :func:`mutate`).

    Parameters
    ----------
    spec : dict
        A ``tests`` spec from :func:`load_spec`.
    root : Path
        The checkout: every named file of the install must equal its copy here.
    python : str
        Interpreter with the regular install and pytest.
    workdir : Path
        An empty folder outside the checkout: the runs' working directory.
    memory_mib : int or None, optional
        Address-space cap per run.
    site : Path, optional
        The install's folder; found from ``python`` by default
        (:func:`installed_root`). Given in tests.

    Returns
    -------
    dict
        As :func:`mutate`.

    Raises
    ------
    ValueError
        If a named file is missing from the install or differs from the
        checkout (the build is stale, or an earlier run was interrupted), a
        mutation's ``old`` does not occur exactly once, or the baseline fails.

    Notes
    -----
    **User notes.** For code that needs compiled extensions (most of
    ``scikitplot``), which a checkout copy or a stand-in does not have: build
    and install the branch, then run the spec with that interpreter. The
    wheel ships the ``tests/`` folders, so the installed copy of each test
    runs against the installed code.

    **Developer notes.** Each mutated file is restored in a ``finally`` block
    and checked byte for byte afterwards; the comparison with the checkout
    before the baseline also catches a file a killed run left mutated. pytest
    runs with ``-I -B``: nothing from the working directory or the
    environment is imported, and no bytecode is written into the install.
    """
    site = Path(site) if site is not None else installed_root(python, root)
    names = sorted({*spec["tests"], *(item["file"] for item in spec["mutations"])})
    stale = []
    for name in names:
        built, source = site / name, Path(root) / name
        if not built.is_file():
            stale.append(f"{name} (not installed)")
        elif not source.is_file() or built.read_bytes() != source.read_bytes():
            stale.append(name)
    if stale:
        raise ValueError(
            "the install does not match the checkout; rebuild and reinstall it first: "
            + ", ".join(stale)
        )
    texts = {}
    for item in spec["mutations"]:
        text = texts.setdefault(item["file"], (site / item["file"]).read_text(encoding="utf-8"))
        count = text.count(item["old"])
        if count != 1:
            raise ValueError(
                f"mutation {item['label']!r}: 'old' occurs {count} times in "
                f"{item['file']}; it must occur exactly once"
            )
    dest = Path(workdir) / "installed-run"
    dest.mkdir(parents=True, exist_ok=True)
    targets = [str(site / name) for name in spec["tests"]]
    args = spec["pytest_args"]
    baseline = run_tests(dest, None, python=python, args=args, memory_mib=memory_mib,
                         targets=targets)
    if baseline["status"] != 0:
        raise ValueError(f"the unmutated suite does not pass: {baseline['summary']}")
    results = []
    for item in spec["mutations"]:
        target, text = site / item["file"], texts[item["file"]]
        original = target.read_bytes()
        target.write_text(text.replace(item["old"], item["new"]), encoding="utf-8")
        try:
            run = run_tests(dest, None, python=python, args=args, memory_mib=memory_mib,
                            targets=targets)
        finally:
            target.write_bytes(original)
        results.append(
            {"label": item["label"], "killed": run["status"] != 0, "summary": run["summary"]}
        )
    return {"baseline": baseline, "results": results}

#: A lane's Python ("3.10") and its pinned NumPy release ("1.21.2").
_LANE = re.compile(r"[0-9]+\.[0-9]+")
_RELEASE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
#: The name at the start of a requirement line.
_REQUIREMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_LANE_FILE_KEYS = frozenset({"format", "about", "requires", "lanes", "packages", "left_out"})
_LANE_KEYS = frozenset({"numpy", "requires", "runner", "why"})
#: The CI runner of a lane that names none.
DEFAULT_RUNNER = "ubuntu-latest"
_PACKAGE_KEYS = frozenset({"python", "with", "deselect", "why"})
#: Reports the interpreter's ``X.Y`` and NumPy version (or null), as JSON.
_PROBE = (
    "import json, sys\n"
    "try:\n"
    "    import numpy\n"
    "    found = numpy.__version__\n"
    "except ImportError:\n"
    "    found = None\n"
    "print(json.dumps(['%d.%d' % sys.version_info[:2], found]))\n"
)


def _lane_key(text: str) -> tuple:
    return tuple(int(part) for part in text.split("."))


def _strings(value, what: str) -> list:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"{what} must be a list of non-empty strings")
    return value


def load_lanes(path: Path) -> dict:
    """
    Read and validate a lane file.

    Parameters
    ----------
    path : Path
        JSON file::

            {
              "format": 1,
              "requires": ["pytest", "scipy", ...],
              "lanes": {"3.10": {"numpy": "1.21.2"},
                        "3.8": {"numpy": "1.20.0", "requires": ["pillow!=10.4.0"],
                                "runner": "ubuntu-24.04", "why": "..."}},
              "packages": {"rank_bm25": {},
                           "utils": {"python": "3.10", "why": "..."},
                           "mcp": {"with": ["corpus"]},
                           "levenshtein": {"deselect": ["scikitplot/levenshtein/tests/t.py::test_x"],
                                           "why": "..."},
                           "feature_selection": {"deselect": {"3.8": ["..."]}, "why": "..."}},
              "left_out": {"impute": "needs the compiled Annoy extension"}
            }

        ``requires`` holds every lane's install lines; NumPy is pinned by
        the lane only. A lane's ``runner`` is its CI runner (default
        :data:`DEFAULT_RUNNER`); an extra pin or a runner needs a ``why``. A package's ``python`` is the lowest lane it runs on;
        ``with`` adds packages to its stand-in; ``deselect`` holds pytest node
        ids, for every lane or per lane. ``left_out`` names the submodules
        with tests that no lane runs, each with its reason.

    Returns
    -------
    dict
        The file, with ``requires`` and ``left_out`` defaulted.

    Raises
    ------
    ValueError
        If the file cannot be read or parsed, a key is unknown, missing or
        has the wrong type, a version is malformed, a lane's extra pin or the
        shared ``requires`` names NumPy, a per-lane ``deselect`` names an
        unknown lane, a node id is outside the package's tests, an exception
        has no ``why``, or a package is both run and left out.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read lane file {path}: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError("a lane file is a JSON object")
    unknown = sorted(set(data) - _LANE_FILE_KEYS)
    if unknown:
        raise ValueError(f"unknown lane-file keys: {unknown}")
    if data.get("format") != 1:
        raise ValueError(f"'format' must be 1, got {data.get('format')!r}")
    data.setdefault("requires", [])
    data.setdefault("left_out", {})

    def no_numpy(lines, what):
        for line in _strings(lines, what):
            match = _REQUIREMENT.match(line)
            if match is None:
                raise ValueError(f"{what}: not a requirement: {line!r}")
            if match.group(0).lower().replace("_", "-") == "numpy":
                raise ValueError(f"{what}: NumPy is pinned by each lane, not here: {line!r}")

    no_numpy(data["requires"], "'requires'")
    lanes = data.get("lanes")
    if not isinstance(lanes, dict) or not lanes:
        raise ValueError("'lanes' must be a non-empty object")
    for lane, entry in lanes.items():
        if not _LANE.fullmatch(lane):
            raise ValueError(f"lane {lane!r} is not a Python version X.Y")
        if not isinstance(entry, dict) or set(entry) - _LANE_KEYS:
            raise ValueError(f"lane {lane}: keys must be among {sorted(_LANE_KEYS)}")
        if not isinstance(entry.get("numpy"), str) or not _RELEASE.fullmatch(entry["numpy"]):
            raise ValueError(f"lane {lane}: 'numpy' must be a release X.Y.Z")
        if "requires" in entry:
            no_numpy(entry["requires"], f"lane {lane} 'requires'")
        if "runner" in entry and (not isinstance(entry["runner"], str) or not entry["runner"]):
            raise ValueError(f"lane {lane}: 'runner' must be a non-empty string")
        if ("requires" in entry or "runner" in entry) and not (isinstance(entry.get("why"), str) and entry["why"]):
            raise ValueError(f"lane {lane}: an extra pin or a runner needs a 'why'")
    packages = data.get("packages")
    if not isinstance(packages, dict) or not packages:
        raise ValueError("'packages' must be a non-empty object")
    for name, spec in packages.items():
        if not _PACKAGE.fullmatch(name):
            raise ValueError(f"package name {name!r} is not an identifier")
        if not isinstance(spec, dict) or set(spec) - _PACKAGE_KEYS:
            raise ValueError(f"package {name}: keys must be among {sorted(_PACKAGE_KEYS)}")
        if "python" in spec and (not isinstance(spec["python"], str) or not _LANE.fullmatch(spec["python"])):
            raise ValueError(f"package {name}: 'python' must be X.Y")
        _strings(spec.get("with", []), f"package {name} 'with'")
        deselect = spec.get("deselect", [])
        per_lane = deselect if isinstance(deselect, dict) else {"": deselect}
        for lane, ids in per_lane.items():
            if lane and lane not in lanes:
                raise ValueError(f"package {name}: 'deselect' names unknown lane {lane!r}")
            for node in _strings(ids, f"package {name} 'deselect'"):
                if not node.startswith(f"scikitplot/{name}/tests/") or "::" not in node:
                    raise ValueError(f"package {name}: {node!r} is not a test of scikitplot/{name}/tests")
        if ("python" in spec or "deselect" in spec) and not (isinstance(spec.get("why"), str) and spec["why"]):
            raise ValueError(f"package {name}: 'python' or 'deselect' needs a 'why'")
    left_out = data["left_out"]
    if not isinstance(left_out, dict) or not all(isinstance(v, str) and v for v in left_out.values()):
        raise ValueError("'left_out' maps a package to its reason")
    both = sorted(set(left_out) & set(packages))
    if both:
        raise ValueError(f"both run and left out: {both}")
    return data


def unaccounted(lanes: dict, root: Path) -> dict:
    """
    Compare the lane file with the checkout's submodules that have tests.

    Returns
    -------
    dict
        ``{"missing": [...], "gone": [...]}``: submodules with a ``tests``
        folder that the file neither runs nor leaves out, and names in the
        file that are no longer such a submodule. Both empty when they agree.

    Notes
    -----
    Developer note: this keeps the lanes complete by construction: a new
    submodule fails ``--plan`` (run in CI) until it is run or left out with a
    reason, and a removed one until its entry goes too.
    """
    present = {path.parent.name for path in (Path(root) / "scikitplot").glob("*/tests") if path.is_dir()}
    named = set(lanes["packages"]) | set(lanes["left_out"])
    return {"missing": sorted(present - named), "gone": sorted(named - present)}


def _lane_entry(lanes: dict, lane) -> dict:
    if lane not in lanes["lanes"]:
        raise ValueError(f"no lane {lane!r}; the lanes are {sorted(lanes['lanes'], key=_lane_key)}")
    return lanes["lanes"][lane]


def lane_matrix(lanes: dict) -> dict:
    """Return the GitHub Actions matrix ``{"include": [{"python", "numpy", "runner"}]}``, oldest first.

    A lane's ``runner`` defaults to :data:`DEFAULT_RUNNER`; a lane names one
    when that runner has no build of its Python (``setup-python`` has no 3.8
    or 3.9 for Ubuntu 26.04).
    """
    order = sorted(lanes["lanes"], key=_lane_key)
    return {
        "include": [
            {
                "python": lane,
                "numpy": lanes["lanes"][lane]["numpy"],
                "runner": lanes["lanes"][lane].get("runner", DEFAULT_RUNNER),
            }
            for lane in order
        ]
    }


def lane_requirements(lanes: dict, lane: str) -> list:
    """Return the install lines of ``lane``: its NumPy pin, then the shared and the lane's own."""
    entry = _lane_entry(lanes, lane)
    return [f"numpy=={entry['numpy']}", *lanes["requires"], *entry.get("requires", [])]


def lane_plan(lanes: dict, lane: str) -> list:
    """
    Return what ``lane`` runs, one entry per package in name order.

    Returns
    -------
    list of dict
        ``{"package", "runs", "with", "deselect", "why"}``; ``runs`` is False
        below the package's lowest Python.
    """
    _lane_entry(lanes, lane)
    plan = []
    for name in sorted(lanes["packages"]):
        spec = lanes["packages"][name]
        deselect = spec.get("deselect", [])
        if isinstance(deselect, dict):
            deselect = deselect.get(lane, [])
        lowest = spec.get("python")
        plan.append(
            {
                "package": name,
                "runs": lowest is None or _lane_key(lane) >= _lane_key(lowest),
                "with": list(spec.get("with", [])),
                "deselect": list(deselect),
                "why": spec.get("why", ""),
            }
        )
    return plan


def probe(python: str) -> dict:
    """Return ``{"python": "X.Y", "numpy": version or None}`` of an interpreter."""
    try:
        done = subprocess.run(
            [python, "-I", "-c", _PROBE], capture_output=True, text=True, check=False
        )
    except OSError as exc:
        raise ValueError(f"cannot run {python}: {exc}") from None
    try:
        found, numpy = json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        raise ValueError(f"cannot run {python}: {done.stderr.strip()[-200:]}") from None
    return {"python": found, "numpy": numpy}


def _stale(root: Path, node: str):
    """Why a deselected node id no longer names a test in ``root``, or None."""
    path, _, test = node.partition("::")
    target = root / path
    if not target.is_file():
        return f"{path} does not exist"
    name = test.split("::")[-1].split("[")[0]
    if not re.search(rf"\bdef {re.escape(name)}\b", target.read_text(encoding="utf-8")):
        return f"{path} has no test {name}"
    return None


def run_lane(lanes: dict, lane: str, *, root: Path, python: str, workdir: Path, only=(), probe=probe):
    """
    Run every stand-in suite ``lane`` holds, after checking the interpreter.

    Parameters
    ----------
    lanes : dict
        A lane file from :func:`load_lanes`.
    lane : str
        The lane, ``"X.Y"``.
    root : Path
        Checkout root.
    python : str
        The lane's interpreter, with its requirements installed.
    workdir : Path
        Where each package's stand-in is built.
    only : sequence of str, optional
        Run these packages only.
    probe : callable, optional
        Returns the interpreter's Python and NumPy versions (see :func:`probe`).

    Returns
    -------
    dict
        ``{"lane", "numpy", "results": [{"package", "status", "summary",
        "tail"}], "failed": [...]}``; ``status`` is None for a package below
        its lowest Python.

    Raises
    ------
    ValueError
        If ``python`` is not the lane's Python, its NumPy is not the lane's,
        ``only`` names a package the file does not run, ``python`` has an
        editable install (:func:`refuse_editable`), or a deselected test no
        longer exists (so a stale exception cannot hide).

    Notes
    -----
    Developer note: the version check is what makes a lane mean something:
    a resolver that silently installs a newer NumPy would otherwise turn the
    oldest-NumPy lane into a second newest-NumPy one, and still pass.
    """
    entry = _lane_entry(lanes, lane)
    found = probe(python)
    if found["python"] != lane:
        raise ValueError(f"{python} is Python {found['python']}, not the {lane} lane")
    if found["numpy"] != entry["numpy"]:
        raise ValueError(
            f"{python} has NumPy {found['numpy']}, the {lane} lane pins {entry['numpy']}; "
            "install the lines of --requirements first"
        )
    unknown = sorted(set(only) - set(lanes["packages"]))
    if unknown:
        raise ValueError(f"not in the lane file: {unknown}")
    refuse_editable(python, ["scikitplot"], option="--run")
    plan = [item for item in lane_plan(lanes, lane) if not only or item["package"] in only]
    stale = [f"{node}: {why}" for item in plan for node in item["deselect"] if (why := _stale(root, node))]
    if stale:
        raise ValueError("stale deselect: " + "; ".join(stale))
    results = []
    for item in plan:
        name = item["package"]
        if not item["runs"]:
            results.append({"package": name, "status": None, "summary": f"skipped: {item['why']}", "tail": []})
            continue
        dest = build(Path(workdir) / name, name, root=root, extra=item["with"], auto_with=True)
        args = ["-q", *(f"--deselect={node}" for node in item["deselect"])]
        run = run_tests(dest, name, python=python, args=args)
        results.append({"package": name, **run})
    failed = [r["package"] for r in results if r["status"] not in (None, 0)]
    return {"lane": lane, "numpy": entry["numpy"], "results": results, "failed": failed}


def _lanes_main(args, root: Path) -> int:
    lanes = load_lanes(args.file)
    if args.matrix:
        print(json.dumps(lane_matrix(lanes), separators=(",", ":")))
        return 0
    if args.lane is None and (args.requirements or args.run):
        raise ValueError("--requirements and --run need --lane X.Y")
    if args.requirements:
        print("\n".join(lane_requirements(lanes, args.lane)))
        return 0
    if args.plan:
        chosen = [args.lane] if args.lane else sorted(lanes["lanes"], key=_lane_key)
        report = {lane: lane_plan(lanes, lane) for lane in chosen}
        gaps = unaccounted(lanes, root)
        if args.json:
            print(json.dumps({"plan": report, "left_out": lanes["left_out"], **gaps}, indent=2))
        else:
            for lane, plan in report.items():
                runs = [i["package"] for i in plan if i["runs"]]
                print(f"{lane} (numpy {lanes['lanes'][lane]['numpy']}): {' '.join(runs)}")
            for key, text in (("missing", "has tests but is neither run nor left out"), ("gone", "is named but has no tests folder")):
                for name in gaps[key]:
                    print(f"scikitplot/{name} {text}", file=sys.stderr)
        return 1 if gaps["missing"] or gaps["gone"] else 0
    with tempfile.TemporaryDirectory(prefix="submodule-lanes-") as scratch:
        report = run_lane(
            lanes, args.lane, root=root, python=args.run,
            workdir=args.workdir or Path(scratch), only=args.only,
        )  # fmt: skip
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for result in report["results"]:
            state = {None: "SKIP", 0: "PASS"}.get(result["status"], "FAIL")
            print(f"{state} {result['package']}: {result['summary']}")
            if state == "FAIL":
                print("\n".join("    " + line for line in result["tail"]))
        print(f"lane {report['lane']} (numpy {report['numpy']}): {len(report['failed'])} failed")
    return 1 if report["failed"] else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    sub = parser.add_subparsers(dest="command", required=True)
    standin = sub.add_parser("standin", help="build a stand-in parent, optionally run tests")
    standin.add_argument("package")
    standin.add_argument("dest", type=Path)
    standin.add_argument("--with", dest="extra", action="append", default=[])
    standin.add_argument("--run", metavar="PYTHON")
    standin.add_argument(
        "--warnings-as-errors",
        action="store_true",
        help="write a pytest.ini turning every warning into an error",
    )
    standin.add_argument(
        "--with-auto",
        action="store_true",
        help="add every package or module the submodule needs at import time",
    )
    standin.add_argument(
        "--tests", action="append", default=[], metavar="PATH",
        help="with --run: a test path under scikitplot/<package> (repeatable; default tests)",
    )
    standin.add_argument(
        "--checkout",
        action="store_true",
        help="link the repository folders beside the package, so tests that read the checkout run",
    )
    standin.add_argument("--json", action="store_true")
    standin.add_argument("pytest_args", nargs="*")
    mut = sub.add_parser("mutate", help="run a mutation spec")
    mut.add_argument("spec", type=Path)
    mut.add_argument("--python", default=sys.executable)
    mut.add_argument("--workdir", type=Path)
    mut.add_argument("--memory-mib", type=int)
    mut.add_argument("--json", action="store_true")
    sub.add_parser("specs", help="check that every mutation spec still quotes the code; runs no test")
    lanes = sub.add_parser("lanes", help="the NumPy-floor lanes of a lane file")
    lanes.add_argument("file", type=Path)
    what = lanes.add_mutually_exclusive_group(required=True)
    what.add_argument("--matrix", action="store_true", help="print the CI matrix as JSON")
    what.add_argument("--plan", action="store_true", help="print what each lane runs")
    what.add_argument("--requirements", action="store_true", help="print a lane's install lines")
    what.add_argument("--run", metavar="PYTHON", help="run a lane's suites with PYTHON")
    lanes.add_argument("--lane", metavar="X.Y")
    lanes.add_argument("--workdir", type=Path)
    lanes.add_argument("--only", action="append", default=[], metavar="PKG")
    lanes.add_argument("--json", action="store_true")
    return parser


def main(argv=None) -> int:
    """Command-line entry point; see the module docstring."""
    args = _parser().parse_args(argv)
    root = repo_root()
    try:
        if args.command == "lanes":
            return _lanes_main(args, root)
        if args.command == "specs":
            stale = stale_specs(root)
            print("\n".join(stale) or "mutation specs: PASS")
            return 1 if stale else 0
        if args.command == "standin":
            dest = build(
                args.dest,
                args.package,
                root=root,
                extra=args.extra,
                warnings_as_errors=args.warnings_as_errors,
                auto_with=args.with_auto,
                checkout=args.checkout,
            )
            report = {"dest": str(dest), "run": None}
            if args.run:
                test_paths = args.tests or ["tests"]
                refuse_editable(args.run, _package_tests(args.package, test_paths),
                                option="--run")
                report["run"] = run_tests(
                    dest, args.package, python=args.run, args=args.pytest_args,
                    test_paths=test_paths,
                )
            if args.json:
                print(json.dumps(report, indent=2))
            elif report["run"] is not None:
                print("\n".join(report["run"]["tail"]) or report["run"]["summary"])
            else:
                print(dest)
            return report["run"]["status"] if report["run"] else 0
        spec = load_spec(args.spec)
        with tempfile.TemporaryDirectory(prefix="submodule-check-") as scratch:
            report = mutate(
                spec,
                root=root,
                python=args.python,
                workdir=args.workdir or Path(scratch),
                memory_mib=args.memory_mib or spec["memory_mib"],
            )
    except ValueError as exc:
        print(f"submodule_check: {exc}", file=sys.stderr)
        return 2
    survived = [r["label"] for r in report["results"] if not r["killed"]]
    skipped = skipped_in(report["baseline"]["summary"])
    if args.json:
        print(json.dumps({**report, "survived": survived, "baseline_skipped": skipped}, indent=2))
    else:
        for result in report["results"]:
            state = "KILLED  " if result["killed"] else "SURVIVED"
            print(f"{state} {result['label']}")
        print(f"{len(report['results']) - len(survived)} killed, {len(survived)} survived")
        if survived and skipped:
            print(
                f"note: the unmutated suite skipped {skipped} test(s); a survivor may be "
                "a mutant only a skipped test kills. Rerun with --python set to an "
                "interpreter that has the suite's optional dependencies.",
                file=sys.stderr,
            )
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
