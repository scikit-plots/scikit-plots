#!/usr/bin/env python3
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Install the local ``_meson_features`` package into the active meson's
module directory so that ``import('features')`` resolves correctly.

Called from meson.build via:

.. code-block:: meson

    run_command(
        py,
        meson.project_source_root() / 'scikitplot/_build_utils/install_meson_features.py',
        meson.project_source_root() / 'scikitplot/_build_utils/_meson_features',
        check: true,
    )

The destination is always::

    <mesonbuild.modules.__file__>/../features/

Notes
-----
**Why copy into mesonbuild.modules?**

Stock Meson resolves ``import('features')`` via::

    importlib.import_module('mesonbuild.modules.features')

``mesonbuild`` is a *regular* Python package (it has an ``__init__.py``),
not a namespace package (PEP 420).  Python's import system therefore
anchors ``mesonbuild.*`` entirely inside the installed ``mesonbuild/``
directory.  There is no ``MESON_MODULE_PATH``, no plugin path, and no
namespace-package merging that would let a local ``meson_ext/`` directory
shadow a sub-package of an installed regular package.

Consequence: the only way to make ``import('features')`` find our module
is to place it at ``<mesonbuild.modules location>/features/``.  That is
what this script does.

**Idempotency**

The up-to-date check is performed **before** any destructive operation.
``_needs_update`` compares the set of files and every file's bytes in the
source and the destination (bytecode ignored).  Only when the check returns
``True`` is the destination removed and replaced.  Re-running
``meson setup`` is therefore cheap when nothing has changed.

**Atomic replacement**

Copy is performed to a ``<dst>.tmp`` directory first.  Only after the
copy succeeds is the previous destination removed and the temp directory
moved into place via ``shutil.move``.  A failed copy leaves the previous
installation intact.

**Windows compatibility**

Two Windows-specific problems are handled explicitly:

1. ``shutil.rmtree`` raises ``PermissionError`` on read-only files.
   ``shutil.copytree`` uses ``copy2`` by default, which preserves the
   source file's read-only attribute.  Files checked out of git are
   often read-only on Windows.  ``_rmtree`` registers an error handler
   that clears the read-only bit and retries, using ``onexc`` on
   Python >= 3.12 (where ``onerror`` is deprecated) and ``onerror``
   on older versions.

2. ``os.rename`` can fail on Windows immediately after ``shutil.rmtree``
   because Windows file-system handles may still be open asynchronously.
   ``shutil.move`` is used instead; it calls ``os.replace`` internally
   and handles the edge cases that ``os.rename`` does not.

References
----------
- https://github.com/numpy/meson/tree/main-numpymeson-1.11/mesonbuild/modules/features
  (vendored at the commit in ``_meson_features/vendor.lock.json``; ``make mf``)
- https://github.com/mesonbuild/meson/blob/1.5.0/mesonbuild/interpreter/interpreter.py

Examples
--------
Direct invocation (for testing outside meson):

.. code-block:: shell

    python install_meson_features.py path/to/_meson_features
"""

from __future__ import annotations

import ast
import filecmp
import importlib
import os
import shutil
import stat
import sys

#: Dotted package the module is installed as.
_INSTALLED_AS = "mesonbuild.modules.features"


def _rmtree_error_handler(*args: object) -> None:
    """Clear the read-only bit on *path* and retry *func*.

    Compatible with both the legacy ``onerror`` callback signature
    ``(func, path, exc_info)`` used by Python < 3.12 and the new
    ``onexc`` callback signature ``(func, path, exc)`` introduced in
    Python 3.12.  Both signatures pass ``func`` as the first positional
    argument and ``path`` as the second; only the third argument differs,
    and this handler does not need it.

    Parameters
    ----------
    args[0] : callable
        The ``shutil`` internal function that failed (e.g. ``os.unlink``).
    args[1] : str
        The filesystem path that triggered the error.
    args[2] : object
        Either a ``(type, value, traceback)`` tuple (``onerror``) or an
        exception instance (``onexc``).  Unused by this handler.

    Notes
    -----
    Silently ignores a second failure after chmod so that callers do not
    crash when a file is locked by another process.  The outer caller
    will detect the incomplete removal and report a clear error.
    """
    func, path = args[0], args[1]
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def _rmtree(path: str) -> None:
    """Remove *path* recursively, handling read-only files on Windows.

    On POSIX, delegates to ``shutil.rmtree`` directly.  On Windows,
    registers ``_rmtree_error_handler`` so that read-only files are
    made writable before deletion.  Uses ``onexc`` on Python >= 3.12
    and ``onerror`` on older releases.

    Parameters
    ----------
    path : str
        Directory to remove.

    Raises
    ------
    OSError
        If removal still fails after the read-only workaround (e.g. the
        file is locked by another process).
    """
    if sys.platform != "win32":
        shutil.rmtree(path)
        return

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_rmtree_error_handler)
    else:
        shutil.rmtree(path, onerror=_rmtree_error_handler)


def _package_files(root: str) -> dict:
    """
    Return ``{relative path: absolute path}`` of every file under *root*.

    Parameters
    ----------
    root : str
        Directory to walk.

    Returns
    -------
    dict of str to str
        Files at any depth, keyed by their ``/``-separated path relative to
        *root*. ``__pycache__`` directories and ``.pyc``/``.pyo`` files are
        left out: the destination gains them as soon as Meson imports the
        package, and they are not part of what is installed.
    """
    found = {}
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            if name.endswith((".pyc", ".pyo")):
                continue
            full = os.path.join(current, name)
            found[os.path.relpath(full, root).replace(os.sep, "/")] = full
    return found


def _needs_update(src_dir: str, dst_dir: str) -> bool:
    """Return ``True`` unless *dst_dir* holds exactly the files of *src_dir*.

    Parameters
    ----------
    src_dir : str
        Absolute path to the source ``_meson_features`` directory.
    dst_dir : str
        Absolute path to the destination inside ``mesonbuild/modules/``.

    Returns
    -------
    bool
        ``True``  → destination is absent, misses a file, holds a file the
        source does not (left from an earlier version), or any file's bytes
        differ; copy is required.
        ``False`` → the same set of files with identical contents; no copy
        needed.

    Notes
    -----
    Comparison is by content (:func:`filecmp.cmp` with ``shallow=False``),
    not by modification time: a destination edited, or written by another
    checkout, after the source changed is newer and still wrong. Generated
    bytecode is ignored on both sides (see :func:`_package_files`).
    """
    if not os.path.isdir(dst_dir):
        return True
    source = _package_files(src_dir)
    installed = _package_files(dst_dir)
    if set(source) != set(installed):
        return True
    return any(
        not filecmp.cmp(source[rel], installed[rel], shallow=False)
        for rel in sorted(source)
    )


def _imports_into_meson(statements: list) -> dict:
    """
    Return ``{dotted module: sorted names}`` imported into Meson by *statements*.

    Only ``from <relative> import <names>`` statements that leave the module
    itself (two dots or more) count, resolved against :data:`_INSTALLED_AS`.
    """
    found: dict = {}
    for node in statements:
        if not isinstance(node, ast.ImportFrom) or node.level < 2:
            continue  # absolute (stdlib) or within the module itself
        parts = _INSTALLED_AS.split(".")
        if node.level - 1 >= len(parts):
            # Beyond the top package: fails to import at run time, and is
            # never resolved to (and imported as) a top-level module here.
            target = f"<{node.level} dots beyond {_INSTALLED_AS}>"
        else:
            base = parts[: -(node.level - 1)]
            target = ".".join(base + ([node.module] if node.module else []))
        found.setdefault(target, set()).update(
            a.name for a in node.names if a.name != "*"
        )
    return {k: sorted(v) for k, v in sorted(found.items())}


def _catches_import_error(handler: ast.ExceptHandler) -> bool:
    """Return ``True`` when *handler* catches ``ImportError`` (or its subclass)."""
    names = {"ImportError", "ModuleNotFoundError"}
    kind = handler.type
    if isinstance(kind, ast.Name):
        return kind.id in names
    if isinstance(kind, ast.Tuple):
        return any(isinstance(e, ast.Name) and e.id in names for e in kind.elts)
    return False


def _meson_requirements(src_dir: str) -> list:
    """
    Return what the module needs from Meson at import time.

    Parameters
    ----------
    src_dir : str
        The ``_meson_features`` source directory.

    Returns
    -------
    list of list of dict
        One entry per requirement; each is a list of alternatives, any one of
        which satisfies it, and each alternative is ``{dotted module: sorted
        names}``. Plain top-level imports of all files form one requirement
        with one alternative (first); each top-level ``try`` whose handlers
        catch ``ImportError`` is a requirement whose alternatives are its body
        and its handlers.

    Notes
    -----
    Only module-level statements are read, so imports under
    ``if TYPE_CHECKING:`` (never executed) are left out. ``_compat.py`` picks
    Meson's argument decorators this way: the old names, or ``TypedArgs``
    (Meson >= 1.13).
    """
    plain: list = []
    choices: list = []
    for name in sorted(os.listdir(src_dir)):
        if not name.endswith(".py"):
            continue
        with open(os.path.join(src_dir, name), encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=name)
        plain.extend(tree.body)
        for node in tree.body:
            if (
                isinstance(node, ast.Try)
                and node.handlers
                and all(_catches_import_error(h) for h in node.handlers)
            ):
                choices.append(
                    [_imports_into_meson(node.body)]
                    + [_imports_into_meson(h.body) for h in node.handlers]
                )
    return [[_imports_into_meson(plain)]] + choices


def _missing_in(alternative: dict) -> list:
    """Return the ``(module, name)`` pairs of *alternative* Meson lacks (``"*"``: module)."""
    missing = []
    for module, names in alternative.items():
        try:
            mod = importlib.import_module(module)
        except ImportError:
            missing.append((module, "*"))
            continue
        missing.extend((module, n) for n in names if not _provides(mod, module, n))
    return missing


def _missing_meson_api(src_dir: str) -> list:
    """
    Return the requirements the installed Meson does not meet.

    Parameters
    ----------
    src_dir : str
        The ``_meson_features`` source directory.

    Returns
    -------
    list of list of list of tuple of str
        One entry per unmet requirement (see :func:`_meson_requirements`):
        for each of its alternatives, the ``(module, name)`` pairs missing. A
        name counts as present when it is an attribute or a submodule; a
        module that does not import is ``(module, "*")``. Empty when the
        module will import.
    """
    unmet = []
    for alternatives in _meson_requirements(src_dir):
        gaps = [_missing_in(alt) for alt in alternatives]
        if all(gaps):
            unmet.append(gaps)
    return unmet


def _describe(unmet: list) -> str:
    """Render :func:`_missing_meson_api`'s result, one requirement per line."""
    lines = []
    for gaps in unmet:
        parts = [", ".join(f"{m}.{n}" for m, n in gap) for gap in gaps]
        lines.append(
            parts[0]
            if len(parts) == 1
            else "one of: " + " | ".join(f"({p})" for p in parts)
        )
    return "\n       ".join(lines)


def _provides(mod: object, module: str, name: str) -> bool:
    """Return ``True`` when *name* is an attribute or a submodule of *module*."""
    if hasattr(mod, name):
        return True
    try:  # ``from ... import mlog`` names a submodule, not yet an attribute
        importlib.import_module(f"{module}.{name}")
    except ImportError:
        return False
    return True


def main() -> None:
    """Entry point: validate arguments, locate meson modules dir, install.

    Parameters
    ----------
    sys.argv[1] : str
        Path to the local ``_meson_features`` source directory.

    Raises
    ------
    SystemExit
        Exit code 1 on any validation or installation failure, with a
        diagnostic message on stderr.

    Notes
    -----
    The function is intentionally a single linear flow so that every error
    path is explicit and testable.  No intermediate state is left on disk
    after a failure: the ``<dst>.tmp`` staging directory is cleaned up in
    the exception handler before exit.
    """
    if len(sys.argv) != 2:
        print(
            f"Usage: {sys.argv[0]} <path/to/_meson_features>",
            file=sys.stderr,
        )
        sys.exit(1)

    src_dir = os.path.abspath(sys.argv[1])

    if not os.path.isdir(src_dir):
        print(
            f"ERROR: source directory not found: {src_dir}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Locate the active mesonbuild modules directory.
    try:
        import mesonbuild.modules as _mods
    except ImportError:
        print(
            "ERROR: mesonbuild is not importable from this Python interpreter.\n"
            f"       interpreter: {sys.executable}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Check before anything is copied: a Meson whose internals moved fails at
    # ``import('features')`` with only "This is a Meson bug".
    missing = _missing_meson_api(src_dir)
    if missing:
        try:
            import mesonbuild.coredata as _core

            version = _core.version
        except (ImportError, AttributeError):
            version = "unknown"
        earlier = (
            f"'meson>=1.10,<{version}'"
            if version != "unknown"
            else "an earlier 'meson>=1.10'"
        )
        print(
            f"ERROR: Meson {version} lacks what the vendored features module imports:\n"
            f"       {_describe(missing)}\n"
            "       Its internal API changed: report the Meson version, and build\n"
            f"       with an earlier Meson meanwhile: pip install {earlier}",
            file=sys.stderr,
        )
        sys.exit(1)

    mods_dir = os.path.dirname(_mods.__file__)
    dst_dir = os.path.join(mods_dir, "features")

    if not _needs_update(src_dir, dst_dir):
        print(f"features module up-to-date: {dst_dir}")
        return

    # Atomic-ish replacement: copy to a temp name then move into place.
    #
    # shutil.move is used instead of os.rename because on Windows,
    # os.rename can fail immediately after shutil.rmtree while file-system
    # handles are still being released asynchronously.  shutil.move uses
    # os.replace internally and handles these edge cases.
    dst_tmp = dst_dir + ".tmp"
    if os.path.exists(dst_tmp):
        _rmtree(dst_tmp)

    try:
        shutil.copytree(
            src_dir,
            dst_tmp,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
        if os.path.isdir(dst_dir):
            _rmtree(dst_dir)
        shutil.move(dst_tmp, dst_dir)
    except Exception as exc:
        if os.path.exists(dst_tmp):
            try:
                _rmtree(dst_tmp)
            except OSError:
                pass
        print(
            f"ERROR: failed to install features module to {dst_dir!r}:\n"
            f"       {exc}\n"
            "       Ensure the Python interpreter has write access to the\n"
            f"       meson site-packages directory:\n"
            f"       {mods_dir}",
            file=sys.stderr,
        )
        sys.exit(1)

    # → this cause win an invisible byte $'\302\203', print the safe ASCII.
    print(f"Installed features module: {src_dir!r} -> {dst_dir!r}")


if __name__ == "__main__":
    main()
