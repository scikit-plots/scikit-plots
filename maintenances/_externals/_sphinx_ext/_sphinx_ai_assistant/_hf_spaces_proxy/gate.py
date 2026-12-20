# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Start one release gate or CI runner of the HF Spaces proxy inside its package.

Usage::

    python -I maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/gate.py \
        security.verify_release_gate [ARGS ...]
    python -I .../_hf_spaces_proxy/gate.py ci.run_redis_chaos [ARGS ...]
    python -I .../_hf_spaces_proxy/gate.py --list

The gates under ``security/`` and ``ci/`` import their siblings and the
Space code (``_space``) relatively, so they must run as modules of one
package, ``_hf_spaces_proxy``. This file is the one reviewed place that makes
that possible under ``python -I``.

Notes
-----
**User.** Run from anywhere in a source checkout: the path to this file is
all it needs. The exit status is the gate's own. Only modules of ``security``
and ``ci`` can be started, by a plain dotted name. Outside a checkout (an
installed wheel has no ``maintenances/``) there is nothing to run, and the
bootstrap says so.

**Developer.** The release tooling is maintainer-only, so it lives in the
maintenance plane; the Space runs only the deploy unit in the runtime folder
(``scikitplot/.../_hf_spaces_proxy``). :func:`register` makes one package of
the two: ``_hf_spaces_proxy`` is loaded from the runtime folder's
``__init__.py`` with ``__path__ == [runtime, maintenance]`` (:func:`folders`).
A gate's relative imports therefore keep working wherever the gate is kept,
and ``_space`` is imported once, from the files the Space runs. A module name
present in both folders is refused instead of resolved by order
(:func:`overlap`), so moving a gate can never leave two copies that silently
shadow each other.

The runtime folder is found from what is on disk, never from this file's
depth: it is this folder's mirror under ``scikitplot/`` beside the nearest
``maintenances/`` above it, and it must be a proxy folder
(:func:`runtime_folder`).

Nothing is added to ``sys.path``, so ``-I`` keeps the run hermetic: no
working directory, no ``PYTHONPATH``, no folder whose names could shadow the
standard library. The package is loaded by its path (one
``spec_from_file_location``, an ``entry-point`` entry in
``tools/maint_tools/import_resolution_policy.json``) and the gate runs with
:func:`runpy.run_module`. A sibling that fails to import fails the gate with
its own error; there is no fallback. Inside a test process the gates are
imported by their full ``scikitplot._externals...`` names instead; the two
never meet in one process.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import runpy
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

PACKAGE = "_hf_spaces_proxy"
#: The maintenance folder: this file's own folder.
HERE = Path(__file__).resolve().parent
#: The packages whose modules may be started, and the form of a name.
RUNNABLE_PACKAGES = ("security", "ci")
_NAME = re.compile(r"(?:security|ci)\.[a-z][a-z0-9_]*")
_MAIN = re.compile(r"^if __name__ == [\"']__main__[\"']:", re.MULTILINE)
_USAGE = "usage: python -I gate.py {security,ci}.<module> [ARGS ...] | --list"


def runtime_folder(maintenance: Path = HERE) -> Path:
    """
    Return the runtime proxy folder that mirrors ``maintenance``.

    Parameters
    ----------
    maintenance : Path, optional
        The maintenance folder; this file's folder by default.

    Returns
    -------
    Path
        ``<checkout>/scikitplot/<path of maintenance below maintenances/>``.

    Raises
    ------
    ImportError
        If ``maintenance`` is not below a ``maintenances/`` folder, or its
        mirror is not a proxy folder (no ``__init__.py`` or ``_space/``).
    """
    maintenance = Path(maintenance).resolve()
    plane = next((p for p in maintenance.parents if p.name == "maintenances"), None)
    if plane is None:
        raise ImportError(
            f"{maintenance} is not inside a source checkout (no maintenances/ "
            "folder above it); the release gates run only from one"
        )
    runtime = plane.parent / "scikitplot" / maintenance.relative_to(plane)
    if not (runtime / "__init__.py").is_file() or not (runtime / "_space" / "__init__.py").is_file():
        raise ImportError(f"{runtime} is not the proxy's runtime folder (no __init__.py and _space/)")
    return runtime


def folders(maintenance: Path = HERE) -> list[Path]:
    """
    Return the package's folders, runtime first.

    Parameters
    ----------
    maintenance : Path, optional
        The maintenance folder; this file's folder by default.

    Returns
    -------
    list of Path
        ``[runtime, maintenance]``, the ``__path__`` :func:`register` sets.
    """
    maintenance = Path(maintenance).resolve()
    return [runtime_folder(maintenance), maintenance]


def _importable(folder: Path) -> set[str]:
    """Names a folder provides as modules: ``*.py`` files and regular packages."""
    return {
        child.stem if child.suffix == ".py" else child.name
        for child in folder.iterdir()
        if (child.suffix == ".py" and child.is_file() and child.name != "__init__.py")
        or (child.is_dir() and (child / "__init__.py").is_file())
    }


def overlap(paths: list[Path]) -> list[str]:
    """
    Return the module names more than one of ``paths`` provides.

    Parameters
    ----------
    paths : list of Path
        The package's folders.

    Returns
    -------
    list of str
        Sorted names found in two or more folders; empty when every module of
        the package has exactly one source.
    """
    seen: dict[str, int] = {}
    for folder in paths:
        for name in _importable(folder):
            seen[name] = seen.get(name, 0) + 1
    return sorted(name for name, count in seen.items() if count > 1)


def _module_file(name: str, paths: list[Path]) -> Path | None:
    """The one file that defines ``package.module`` in ``paths``, if any."""
    package, _, module = name.partition(".")
    found = [p / package / f"{module}.py" for p in paths if (p / package / "__init__.py").is_file()]
    found = [path for path in found if path.is_file()]
    return found[0] if len(found) == 1 else None


def runnable(maintenance: Path = HERE) -> list[str]:
    """
    Return the dotted names this bootstrap can start.

    Parameters
    ----------
    maintenance : Path, optional
        The maintenance folder; this file's folder by default.

    Returns
    -------
    list of str
        ``security.<module>`` and ``ci.<module>`` for each module of those
        packages, in either folder, that has a ``__main__`` block: grouped in
        :data:`RUNNABLE_PACKAGES` order, sorted within a package.
    """
    paths = folders(maintenance)
    names = []
    for package in RUNNABLE_PACKAGES:
        stems = set()
        for folder in paths:
            if (folder / package / "__init__.py").is_file():
                stems.update(
                    path.stem
                    for path in sorted((folder / package).glob("[a-z]*.py"))
                    if _MAIN.search(path.read_text(encoding="utf-8"))
                )
        names += [f"{package}.{stem}" for stem in sorted(stems)]
    return names


def register(maintenance: Path = HERE) -> None:
    """
    Make the runtime and maintenance folders importable as :data:`PACKAGE`.

    Parameters
    ----------
    maintenance : Path, optional
        The maintenance folder; this file's folder by default.

    Raises
    ------
    ImportError
        If another module already holds the name, a module name exists in
        both folders, or the package cannot be loaded.
    """
    paths = folders(maintenance)
    held = sys.modules.get(PACKAGE)
    if held is not None:
        current = [Path(p).resolve() for p in getattr(held, "__path__", ())]
        if current != paths:
            raise ImportError(f"{PACKAGE!r} is already imported from {current}, not {paths}")
        return
    twice = overlap(paths)
    if twice:
        raise ImportError(
            f"{', '.join(twice)} exist in both {paths[0]} and {paths[1]}; "
            "a module of the package must have one source"
        )
    spec = importlib.util.spec_from_file_location(
        PACKAGE, paths[0] / "__init__.py", submodule_search_locations=[str(p) for p in paths]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {PACKAGE} from {paths[0]}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[PACKAGE]
        raise


def main(argv=None) -> int:
    """
    Start the named gate with the remaining arguments.

    Parameters
    ----------
    argv : list of str, optional
        ``[name, *args]``; :data:`sys.argv` ``[1:]`` by default.

    Returns
    -------
    int
        ``0`` for ``--list`` or ``--help``, ``2`` for a refused name or a
        folder that is not a checkout, else the gate's own status (it usually
        exits through ``SystemExit``).
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        sys.stdout.write(_USAGE + "\n")
        return 0 if argv else 2
    try:
        names = runnable()
    except ImportError as exc:
        sys.stderr.write(f"gate.py: {exc}\n")
        return 2
    if argv[0] == "--list":
        sys.stdout.write("\n".join(names) + "\n")
        return 0
    name = argv[0]
    if not _NAME.fullmatch(name) or name not in names:
        sys.stderr.write(f"gate.py: not a runnable gate: {name!r}\n{_USAGE}\n")
        return 2
    register()
    path = _module_file(name, folders())
    sys.argv = [str(path), *argv[1:]]
    runpy.run_module(f"{PACKAGE}.{name}", run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
