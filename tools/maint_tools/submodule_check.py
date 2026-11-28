#!/usr/bin/env python3
"""
Test one independent submodule without the full build, and mutation-check it.

Why this exists
---------------
``scikitplot`` has compiled extensions, so an interpreter without them built
(an old CPython, a fresh image, a chat workspace) cannot import the whole
library. Most submodules import nothing else from it, so their test suite
runs under an empty ``scikitplot/__init__.py``: a *stand-in parent*. On top
of that, a mutation check proves a pull request's tests guard what it claims:
each listed edit to the source must make the suite fail.

Usage
-----
::

    python -B tools/maint_tools/submodule_check.py standin PKG DEST
        [--with OTHER ...] [--run PYTHON] [--warnings-as-errors] [--json]
        [-- PYTEST_ARG ...]

    python -B tools/maint_tools/submodule_check.py mutate SPEC.json
        [--python PYTHON] [--workdir DIR] [--memory-mib N] [--json]

``standin`` rebuilds ``DEST`` with ``scikitplot/PKG`` (and every ``--with``
package) under an empty parent; with ``--run`` it runs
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
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

#: Marker file identifying a directory this tool created.
MARKER = ".scikitplot-standin"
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


def build(
    dest: Path, package: str, *, root: Path, extra=(), warnings_as_errors=False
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

    Returns
    -------
    Path
        ``dest``.

    Raises
    ------
    ValueError
        If a name is not a package, or ``dest`` holds files this tool did
        not create.
    """
    sources = [_require_package(root, package)]
    sources += [_require_package(root, name, module_ok=True) for name in extra]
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
    (parent / "__init__.py").write_text("", encoding="utf-8")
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
        ``{"status": int, "summary": str}``: pytest's exit status and the
        last line it printed.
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
    return {"status": done.returncode, "summary": lines[-1] if lines else ""}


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
            )
            report = {"dest": str(dest), "run": None}
            if args.run:
                report["run"] = run_tests(
                    dest, args.package, python=args.run, args=args.pytest_args
                )
            if args.json:
                print(json.dumps(report, indent=2))
            elif report["run"] is not None:
                print(report["run"]["summary"])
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
