# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Start one release gate or CI runner of the proxy inside its package.

Usage::

    python -I _hf_spaces_proxy/gate.py security.verify_release_gate [ARGS ...]
    python -I _hf_spaces_proxy/gate.py ci.run_redis_chaos [ARGS ...]
    python -I _hf_spaces_proxy/gate.py --list

The gates under ``security/`` and ``ci/`` import their siblings relatively,
so they must run as modules of a package. This file is the one reviewed
place that makes that possible under ``python -I``.

Notes
-----
**User.** Run from anywhere: the path to this file is all it needs. The exit
status is the gate's own. Only modules of ``security`` and ``ci`` can be
started, by a plain dotted name.

**Developer.** This file registers the folder it lives in as the package
``_hf_spaces_proxy`` by its path (one ``spec_from_file_location``, an
``entry-point`` entry in ``tools/maint_tools/import_resolution_policy.json``)
and runs the gate with :func:`runpy.run_module`. Nothing is added to
``sys.path``, so ``-I`` keeps the run hermetic: no working directory, no
``PYTHONPATH``, no folder whose names could shadow the standard library. A
sibling that fails to import fails the gate with its own error; there is no
fallback. Inside a test process the gates are imported by their full
``scikitplot._externals...`` names instead; the two never meet in one process.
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
HERE = Path(__file__).resolve().parent
#: The packages whose modules may be started, and the form of a name.
RUNNABLE_PACKAGES = ("security", "ci")
_NAME = re.compile(r"(?:security|ci)\.[a-z][a-z0-9_]*")
_USAGE = "usage: python -I gate.py {security,ci}.<module> [ARGS ...] | --list"


def runnable() -> list[str]:
    """
    Return the dotted names this bootstrap can start.

    Returns
    -------
    list of str
        ``security.<module>`` and ``ci.<module>`` for each module of those
        packages that has a ``__main__`` block, sorted.
    """
    names = []
    for package in RUNNABLE_PACKAGES:
        for path in sorted((HERE / package).glob("[a-z]*.py")):
            text = path.read_text(encoding="utf-8")
            if re.search(r"^if __name__ == [\"']__main__[\"']:", text, re.MULTILINE):
                names.append(f"{package}.{path.stem}")
    return names


def register() -> None:
    """
    Make the proxy folder importable as the package :data:`PACKAGE`.

    Raises
    ------
    ImportError
        If another module already holds the name, or the package cannot be
        loaded from this folder.
    """
    held = sys.modules.get(PACKAGE)
    if held is not None:
        paths = [Path(p).resolve() for p in getattr(held, "__path__", ())]
        if paths != [HERE]:
            raise ImportError(
                f"{PACKAGE!r} is already imported from {paths}, not {HERE}"
            )
        return
    spec = importlib.util.spec_from_file_location(
        PACKAGE, HERE / "__init__.py", submodule_search_locations=[str(HERE)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {PACKAGE} from {HERE}")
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
        ``0`` for ``--list`` or ``--help``, ``2`` for a refused name, else
        the gate's own status (it usually exits through ``SystemExit``).
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        sys.stdout.write(_USAGE + "\n")
        return 0 if argv else 2
    if argv[0] == "--list":
        sys.stdout.write("\n".join(runnable()) + "\n")
        return 0
    name = argv[0]
    if not _NAME.fullmatch(name) or name not in runnable():
        sys.stderr.write(f"gate.py: not a runnable gate: {name!r}\n{_USAGE}\n")
        return 2
    register()
    package, _, module = name.partition(".")
    sys.argv = [str(HERE / package / f"{module}.py"), *argv[1:]]
    runpy.run_module(f"{PACKAGE}.{name}", run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
