"""
Build a minimal parent package to test cleanprompt without the full library.

Usage::

    python -B maintenances/cleanprompt/_maintenance/tools/standin.py DEST [--run PYTHON]

Notes
-----
**User notes.** ``scikitplot`` has compiled extensions; an interpreter
without them built (an old CPython, a fresh CI image) cannot import the
whole library. cleanprompt depends on nothing else in it but
``scikitplot._testing`` and the core module ``scikitplot._distributions``,
so this copies those three into ``DEST`` under an
empty ``scikitplot/__init__.py``, with a ``pytest.ini`` that turns warnings
into errors, and with ``--run PYTHON`` runs the package suite there with that
interpreter (for example a Python 3.8 environment with pytest installed).
The same as::

    python -B tools/maint_tools/submodule_check.py standin cleanprompt DEST \
        --with _testing --with _distributions --warnings-as-errors --run PYTHON

**Developer notes.** ``WITH`` must name everything cleanprompt imports from
the rest of ``scikitplot`` when it is imported; the shared builder reads that
from the source and refuses a stand-in that misses one, naming it. A thin
wrapper: building is
``tools/maint_tools/submodule_check.py``'s ``build``, so there is one stand-in
builder in the repository. Idempotent: ``DEST`` is rebuilt from scratch on
every run, and only a directory that builder created (marker
``.scikitplot-standin``) is ever deleted. A directory left by the earlier
cleanprompt-only builder (marker ``.cleanprompt-standin``) is refused like
any other; delete it once by hand. Caches are not copied.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

#: What cleanprompt's suite needs under the empty parent: its test helpers,
#: and the core's ``_distributions.py``, which cleanprompt imports for its
#: install hints (as every partial distribution has it, from the core part).
PACKAGE = "cleanprompt"
WITH = ("_testing", "_distributions")


def _root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "scikitplot" / "cleanprompt" / "_engine.py").is_file():
            return candidate
    msg = "could not locate the repository root"
    raise SystemExit(msg)


_SHARED = {}


def _shared(root: Path):
    """Load ``tools/maint_tools/submodule_check.py`` from the checkout, once."""
    path = (root / "tools" / "maint_tools" / "submodule_check.py").resolve()
    if path not in _SHARED:
        spec = importlib.util.spec_from_file_location("_submodule_check", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _SHARED[path] = module
    return _SHARED[path]


def build(dest: Path, root: Path | None = None) -> Path:
    """
    Rebuild the stand-in parent at ``dest``.

    Parameters
    ----------
    dest : Path
        Target directory: absent, empty, or an earlier stand-in.
    root : Path, optional
        Checkout root; found from this file when omitted.

    Returns
    -------
    Path
        ``dest``.

    Raises
    ------
    SystemExit
        If ``dest`` exists, is not empty and is not an earlier stand-in.
    """
    root = root or _root()
    try:
        return _shared(root).build(
            Path(dest), PACKAGE, root=root, extra=WITH, warnings_as_errors=True
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


def main(argv: list[str] | None = None) -> int:
    """Build the stand-in, and run the suite when ``--run`` is given."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--run", metavar="PYTHON", help="interpreter to run pytest with"
    )
    args = parser.parse_args(argv)
    root = _root()
    dest = build(args.dest.resolve(), root)
    sys.stdout.write(f"stand-in ready: {dest}\n")
    if not args.run:
        return 0
    run = _shared(root).run_tests(dest, PACKAGE, python=args.run, args=["-q"])
    # On failure the tail holds pytest's last lines and its errors; a
    # collection error previously printed an empty line and exit status 4.
    sys.stdout.write("\n".join(run["tail"] or [run["summary"]]) + "\n")
    return run["status"]


if __name__ == "__main__":
    raise SystemExit(main())
