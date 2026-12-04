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
        [--with OTHER ...] [--with-auto] [--run PYTHON] [--warnings-as-errors] [--json]
        [-- PYTEST_ARG ...]

    python -B tools/maint_tools/submodule_check.py mutate SPEC.json
        [--python PYTHON] [--workdir DIR] [--memory-mib N] [--json]

``standin`` rebuilds ``DEST`` with ``scikitplot/PKG`` (and every ``--with``
package or module) under a stand-in parent. What the package imports from the
rest of ``scikitplot`` when it is imported is read from its source
(:func:`needed_with`); a name not given is refused with the ``--with`` to add,
or added by ``--with-auto``. with ``--run`` it runs
``PYTHON -I -m pytest scikitplot/PKG/tests`` there, and the exit status is
pytest's.

``mutate`` reads a spec (see :func:`load_spec`), runs the unmutated suite
once (it must pass, or nothing is concluded), then each mutation in a fresh
stand-in. Exit status: 0 when every mutation is killed, 1 when one survives,
2 when the spec or the baseline is unusable.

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
instead of testing nothing. ``with``, ``pytest_args``, ``memory_mib`` and
``warnings_as_errors`` are optional; ``--memory-mib`` overrides the spec's value.

Notes
-----
**User notes.** Committed specs live in ``tools/maint_tools/mutations/``;
rerun one after changing the code it covers. A survived mutation means a
test is missing, or the edit does not change behaviour (then drop it from
the spec, with the reason in the commit).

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
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

#: Marker file identifying a directory this tool created.
MARKER = ".scikitplot-standin"
#: Lines of pytest output kept when a run fails.
_TAIL_LINES = 40
#: ``pytest.ini`` written for ``warnings_as_errors``.
PYTEST_INI_ERRORS = "[pytest]\nfilterwarnings = error\n"
_PACKAGE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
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
    return dest


def _limit(memory_mib):
    """Return a ``preexec_fn`` capping the address space, or ``None``."""
    if not memory_mib:
        return None
    import resource  # noqa: PLC0415 - POSIX only, used only when asked

    cap = int(memory_mib) * 1024 * 1024

    def apply():  # pragma: no cover - runs in the child
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    return apply


def run_tests(dest: Path, package: str, *, python: str, args=(), memory_mib=None):
    """
    Run ``package``'s tests in the stand-in at ``dest``.

    Parameters
    ----------
    dest : Path
        A stand-in built by :func:`build`.
    package : str
        The package whose ``tests`` folder is run.
    python : str
        Interpreter with pytest installed.
    args : sequence of str, optional
        Extra pytest arguments.
    memory_mib : int or None, optional
        Address-space cap per run (POSIX).

    Returns
    -------
    dict
        ``{"status": int, "summary": str, "tail": list of str}``: pytest's
        exit status, the last line it printed (its last error line when it
        printed nothing, as for a collection error), and, when it failed, its
        last :data:`_TAIL_LINES` lines of output.
    """
    command = [
        python, "-I", "-m", "pytest", "-p", "no:cacheprovider",
        f"--rootdir={dest}", f"scikitplot/{package}/tests", *args,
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
    if not isinstance(spec, dict) or not isinstance(spec.get("package"), str):
        raise ValueError("spec needs a string 'package'")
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
        labels.add(item["label"])
    return spec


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
        If the baseline fails, or a mutation's ``old`` does not occur exactly
        once in its file.
    """
    package = spec["package"]
    dest = Path(workdir) / "standin"
    build(
        dest,
        package,
        root=root,
        extra=spec["with"],
        warnings_as_errors=spec["warnings_as_errors"],
    )
    args = spec["pytest_args"]
    baseline = run_tests(dest, package, python=python, args=args, memory_mib=memory_mib)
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
        run = run_tests(dest, package, python=python, args=args, memory_mib=memory_mib)
        results.append(
            {"label": item["label"], "killed": run["status"] != 0, "summary": run["summary"]}
        )
    return {"baseline": baseline, "results": results}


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
    standin.add_argument("--json", action="store_true")
    standin.add_argument("pytest_args", nargs="*")
    mut = sub.add_parser("mutate", help="run a mutation spec")
    mut.add_argument("spec", type=Path)
    mut.add_argument("--python", default=sys.executable)
    mut.add_argument("--workdir", type=Path)
    mut.add_argument("--memory-mib", type=int)
    mut.add_argument("--json", action="store_true")
    return parser


def main(argv=None) -> int:
    """Command-line entry point; see the module docstring."""
    args = _parser().parse_args(argv)
    root = repo_root()
    try:
        if args.command == "standin":
            dest = build(
                args.dest,
                args.package,
                root=root,
                extra=args.extra,
                warnings_as_errors=args.warnings_as_errors,
                auto_with=args.with_auto,
            )
            report = {"dest": str(dest), "run": None}
            if args.run:
                report["run"] = run_tests(
                    dest, args.package, python=args.run, args=args.pytest_args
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
    if args.json:
        print(json.dumps({**report, "survived": survived}, indent=2))
    else:
        for result in report["results"]:
            state = "KILLED  " if result["killed"] else "SURVIVED"
            print(f"{state} {result['label']}")
        print(f"{len(report['results']) - len(survived)} killed, {len(survived)} survived")
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
