"""
Stable path authorities for the mirrored test tree.

Tests may move within ``tests/`` without changing how they locate runtime or
maintenance files.  Never derive runtime ownership from a test file's parent
count; that makes directory refactors silently change what a test exercises.
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

TESTS_ROOT = Path(__file__).resolve().parent
RUNTIME_ROOT = TESTS_ROOT.parent

# The private extension stack (``_sphinx_ext``) this runtime belongs to.
STACK_ROOT = RUNTIME_ROOT.parent

# Where the stack sits inside a documentation source directory.
_STACK_IN_DOCS_SOURCE = ("scikitplot", "_externals", "_sphinx_ext")


def _find_docs_source_root() -> Path | None:
    """
    Return the documentation source directory that owns this stack, if any.

    The same tree is deployed in two checkouts. In a documentation checkout it
    lives at ``<docs source>/scikitplot/_externals/_sphinx_ext`` beside the
    site's ``conf.py``; in the library checkout it lives at
    ``<repository>/scikitplot/_externals/_sphinx_ext`` and there is no site.
    An ancestor is the docs source only if both facts hold - it has a
    ``conf.py`` and its stack directory is this one - so the answer comes from
    what is on disk, never from how many directories up it is.
    """
    for candidate in STACK_ROOT.parents:
        if not (candidate / "conf.py").is_file():
            continue
        if candidate.joinpath(*_STACK_IN_DOCS_SOURCE).resolve() == STACK_ROOT:
            return candidate
    return None


#: ``None`` in the library checkout. Tests of the site's own configuration
#: skip there, with that reason, and run in the documentation checkout.
DOCS_SOURCE_ROOT = _find_docs_source_root()


#: Why a test that needs the repository plane skips outside a checkout.
NO_CHECKOUT_REASON = (
    "AI-assistant tests that read repository files need a repository/workspace "
    "root containing both 'scikitplot/' and 'maintenances/'; none is an "
    "ancestor of this runtime (an installed package or a documentation checkout)."
)


# Repository root is the nearest ancestor that owns both runtime and
# maintenance planes.  The extracted maintenance workspace uses this layout too.
def _find_repository_root() -> Path:
    """
    Return the checkout that owns both the runtime and the maintenance plane.

    Returns
    -------
    pathlib.Path
        The nearest ancestor of the runtime holding ``scikitplot/`` and
        ``maintenances/``.

    Raises
    ------
    pytest.skip.Exception
        When no ancestor holds both, with :data:`NO_CHECKOUT_REASON`.

    Notes
    -----
    **User notes.** An installed wheel ships these tests without the
    maintenance plane; there the tests that read repository files skip with
    the reason instead of failing collection. A checkout (and an unpacked
    sdist, which carries ``maintenances/``) resolves and runs them, and a
    maintenance file missing from a checkout still fails the test that reads it.

    **Developer notes.** Importing a lazy name (``from ._paths import
    MAINTENANCE_ROOT``) resolves it, so this runs at module import as often as
    inside a test; ``allow_module_level=True`` makes the skip valid in both
    places. The answer comes only from what is on disk, never from the depth
    of this file.
    """
    for candidate in (RUNTIME_ROOT, *RUNTIME_ROOT.parents):
        if (candidate / "scikitplot").is_dir() and (candidate / "maintenances").is_dir():
            return candidate
    pytest.skip(NO_CHECKOUT_REASON, allow_module_level=True)


def _maintenance_root() -> Path:
    return (
        __getattr__("REPOSITORY_ROOT")
        / "maintenances"
        / "_externals"
        / "_sphinx_ext"
        / "_sphinx_ai_assistant"
    )


def _release_bootstrap() -> Path:
    # The proxy's release gates start only through this maintenance file,
    # which joins the runtime proxy folder and its maintenance mirror into one
    # package; a wheel has no maintenance plane and so no release gates.
    return _maintenance_root() / "_hf_spaces_proxy" / "gate.py"


def _skill_root() -> Path:
    # The development skill ships in the scikitplot-dev plugin; the old
    # top-level ``skills/`` folder is gone.
    return (
        __getattr__("REPOSITORY_ROOT")
        / "plugins"
        / "scikitplot-dev"
        / "skills"
        / "scikitplot-sphinx-ai-assistant-dev"
    )


def _inside_part(part: str) -> bool:
    """
    Return whether *part* names something inside a folder on every platform.

    ``Path.is_absolute`` is not enough: on Windows ``"/etc"`` and ``"C:x"`` are
    not absolute, yet joining either leaves the folder (to the drive root, or to
    another drive). A part is refused when either path flavour sees a drive or
    root in it, or when it climbs with ``..``.
    """
    if not isinstance(part, str) or not part:
        return False
    for flavour in (PurePosixPath, PureWindowsPath):
        pure = flavour(part)
        if pure.anchor or ".." in pure.parts:
            return False
    return True


def proxy_guide(*parts: str) -> Path:
    """
    Return a maintainer guide of the HF Spaces proxy.

    Parameters
    ----------
    *parts : str
        The guide's path below the proxy's maintenance folder, for example
        ``("security", "RELEASE_EVIDENCE_GUIDE.md")``.

    Returns
    -------
    pathlib.Path
        ``<maintenance root>/_hf_spaces_proxy/<parts...>``.

    Raises
    ------
    pytest.skip.Exception
        Outside a checkout, with :data:`NO_CHECKOUT_REASON`.
    ValueError
        If no part is given, or a part is absolute or climbs with ``..``.

    Notes
    -----
    **User notes.** The release-gate guides are maintainer documents: they
    live in ``maintenances/``, not in the installed library. A test that reads
    one calls this inside the test, so in a wheel only that test skips while
    the gate's own tests still run.

    **Developer notes.** A missing guide in a checkout is not a skip: reading
    the returned path fails the test.
    """
    if not parts or not all(_inside_part(part) for part in parts):
        raise ValueError(f"proxy_guide needs relative parts inside the folder, got {parts!r}")
    return __getattr__("MAINTENANCE_ROOT") / "_hf_spaces_proxy" / Path(*parts)


# The repository-plane authorities are resolved on first use rather than at
# import. A documentation checkout has no ``maintenances/`` plane; resolving
# eagerly made every test module that imports this file fail there, including
# the ones that only need ``RUNTIME_ROOT``. A test that does need the
# maintenance plane skips with ``NO_CHECKOUT_REASON`` at the point it asks
# (importing the name is asking).
_LAZY = {
    "REPOSITORY_ROOT": _find_repository_root,
    "MAINTENANCE_ROOT": _maintenance_root,
    "RELEASE_BOOTSTRAP": _release_bootstrap,
    "SKILL_ROOT": _skill_root,
}

# Declare the lazily resolved exports for static analyzers such as Flake8.
REPOSITORY_ROOT: Path
MAINTENANCE_ROOT: Path
RELEASE_BOOTSTRAP: Path
SKILL_ROOT: Path


def __getattr__(name: str) -> Path:
    try:
        resolve = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = resolve()
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "DOCS_SOURCE_ROOT",
    "MAINTENANCE_ROOT",
    "NO_CHECKOUT_REASON",
    "RELEASE_BOOTSTRAP",
    "REPOSITORY_ROOT",
    "RUNTIME_ROOT",
    "SKILL_ROOT",
    "STACK_ROOT",
    "TESTS_ROOT",
    "proxy_guide",
]
