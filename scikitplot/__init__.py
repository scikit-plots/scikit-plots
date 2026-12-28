# scikitplot/__init__.py
#
# mypy: disallow-any-generics
# ruff: noqa: D205,F401,F403,PLC0415
# Flake8: noqa: F403
# type: ignore[]
# pylint: disable=import-error,unused-import,unused-variable,no-name-in-module,line-too-long,import-outside-toplevel
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
An intuitive library that seamlessly adds plotting capabilities and functionality
to any model objects or outputs, compatible with tools like scikit-learn,
XGBoost, TensorFlow, and more.

Documentation is available in the docstrings and online at
https://scikit-plots.github.io.
"""

from __future__ import annotations

# ``__numpy_version__`` is resolved on first access by ``__getattr__`` below.
# The root package must import without NumPy, because the partial
# distributions (see ``_distributions.py``) do not all depend on it.

######################################################################
## scikit-plots modules and objects
######################################################################

# PEP0440 compatible formatted version, see:
# https://www.python.org/dev/peps/pep-0440/
# https://semver.org/
#
# Generic release markers:
#   X.Y.0   # For first release after an increment in Y
#   X.Y.Z   # For bugfix releases
#
# Admissible pre-release markers:
#   X.Y.ZaN   # Alpha release
#   X.Y.ZbN   # Beta release
#   X.Y.ZrcN  # Release Candidate
#   X.Y.Z     # Final release
#
# Dev branch marker is: 'X.Y.dev' or 'X.Y.devN' where N is an integer.
# 'X.Y.dev0' is the canonical version of 'X.Y.dev'
#
# scikit-plots Releases (Next) (Docs)
# https://libraries.io/pypi/scikit-plots/versions
# Format: MAJOR.MINOR.PATCH.devN
# Format: MAJOR.MINOR.PATCHrcN
# Format: MAJOR.MINOR.PATCH
# Format: MAJOR.MINOR.PATCH.postN
# __version__ = "0.3.7.post0"   # 0.3.7
# __version__ = "0.3.8.post0"   # 0.3.8
# __version__ = "0.3.9.post0"   # 0.3.9
# __version__ = "0.4.0.post11"  # 0.4.0  # 👈 (tagged) last release
# __version__ = "0.4.1rc0"      # 0.4.1
# __version__ = "0.4.2rc0"      # 0.4.2
# __version__ = "0.5.1rc0"      # 0.5.1
# __version__ = "0.5.2rc0"      # 0.5.2
__version__ = "0.5.dev0"  # dev

# import logging as _logging
# logger.setLevel(logger.DEBUG)  # for debugging
from . import logging as logger  # alias not a module or namespace just global attr
from .logging import get_logger  # unified logging, logger, get_logger

try:
    # Trt to import meson built files, modules (etc. *.in)
    # This is the first import of an extension module within SciPy. If there's
    # a general issue with the install, such that extension modules are missing
    # or cannot be imported, this is where we'll get a failure - so give an
    # informative error message.
    # NumPy's CPU check first, as `import numpy` imports _multiarray_umath
    # first: a CPU without the build's baseline gets NumPy's RuntimeError
    # (not caught here) naming the missing features, before any other
    # compiled module could end the process with SIGILL.
    from ._core import _cpu as _cpu  # noqa: F401
    from ._lib._ccallback import LowLevelCallable
    from .config import *
    from .utils._show_runtime import show_runtime
    from .utils._show_versions import show_versions
    from .version import (  # type: ignore[reportMissingModuleSource]
        # If a version with git hash was stored,
        # use that instead so override version if any.
        __git_hash__,
        __version__,
        __version_iso_8601__,
    )
except ImportError:  # ModuleNotFoundError is a subclass of ImportError
    _BUILT_WITH_MESON = None
    from ._distributions import flavor as _flavor

    # A partial distribution (``scikit-plots-skinny`` and friends) never ships
    # the compiled core, so its absence is the expected state there and not a
    # fault. Only an installation that should have it is warned about.
    if _flavor() != "partial":
        logger.warning(
            "⚠︎ BOOM! :: %s",
            (
                "Error importing scikitplot: you cannot import scikitplot while "
                "being in scikitplot source directory; please exit the scikitplot source "
                "tree first and relaunch your Python interpreter."
            ),
        )
    del _flavor
    # raise ImportError(_msg) from e
else:
    _BUILT_WITH_MESON = True


######################################################################
## Public Interface define explicitly `__all__`
######################################################################


# public submodules are imported lazily, therefore are accessible from
# __getattr__.
_submodules = sorted(
    # Set-like <class 'dict_keys'>
    globals().keys()
    | {
        ## A package is a directory with an __init__.py
        "_api",
        "_brand",
        "_build_utils",
        "_compat",
        "_decorates",
        "_docstrings",
        "_env",
        "_externals",
        "_factory_api",
        "_ipymagic",
        "_lib",
        "_testing",
        "_typing",
        "_utils",
        "agent",
        "annoy",
        "api",
        "cexperimental",
        "cexternals",
        "cleanprompt",
        "config",
        "corpus",
        "cython",
        "datasets",
        "decile",
        "experimental",
        "externals",
        "feature_selection",
        "impute",
        "lean",
        "levenshtein",
        "mcp",
        "memmap",
        "misc",
        "mlflow",
        "nc",
        "neighbors",
        "preprocessing",
        "random",
        "rank_bm25",
        "seaborn",  # Seaborn-style Plotting.
        "stats",
        "utils",
        "visualkeras",
        ## A module is a .py file that is itself a module object when imported.
        "_distributions",
        "_globals",
        "_min_dependencies",
        "_preprocess",
        "_reset",
        "environment_variables",
        "exceptions",
        "ml_package_versions",
        "logging",
        "version",
    }
    | {
        # attrs
        "LowLevelCallable",
        "__git_hash__",
        "__numpy_version__",
        "__version__",
        "__version_iso_8601__",
        "get_logger",
        "logger",
        "online_help",
        "show_runtime",
        "show_versions",
        "test",
    }
    | {
        "__bibtex__",
        "__citation__",
        "citation",
        "config_context",
        "get_config",
        "set_config",
        "show_config",
    }
)

## Define __all__ to control what gets imported with 'from module import *'.
## If __all__ is not defined, Python falls back to using the module's global namespace
## (as returned by dir() or globals().keys()) for 'from module import *'.
## This means that all names in the global namespace, except those starting with '_',
## will be imported by default.
## Reference: https://docs.python.org/3/tutorial/modules.html#importing-from-a-package
# Scope: dir() with no arguments returns the all defined names in the current local scope.
# Behavior: Includes functions, variables, classes, modules, __builtins__ that are defined so far.
# Scope: globals() returns a dict of all symbols defined at the module level.
# Behavior: Almost equivalent to dir() for a module context. No builtins included
# More explicit about scope—only includes actual global symbols.
# Keeps out internal modules, helpers, and unwanted globals
# def build_all():
#     import types
#     return [
#         name for name, val in globals().items()
#         if not name.startswith("_")
#         and not isinstance(val, types.ModuleType)
#     ]
# __all__ = [s for s in dir() if not s.startswith("_")]  # Remove dunders.
__all__ = tuple(_submodules)


######################################################################
## Customize lazy-loading mechanism `__dir__` with `__getattr__`
######################################################################


#: The names ``scikitplot.api`` exports (its ``__all__``), served from the root.
#: Kept here as data so that resolving or listing them never imports
#: ``scikitplot.api``; ``tests/test___init__.py`` fails when this copy and
#: ``scikitplot/api/__init__.py`` disagree.
_API_EXPORTS: frozenset[str] = frozenset(
    {
        "decomposition",
        "estimators",
        "metrics",
        "plot_calibration",
        "plot_classifier_eval",
        "plot_confusion_matrix",
        "plot_critical_difference",
        "plot_elbow",
        "plot_embedding_projection",
        "plot_feature_importances",
        "plot_learning_curve",
        "plot_pca_2d_projection",
        "plot_pca_component_variance",
        "plot_precision_recall",
        "plot_precision_recall_curve",
        "plot_residuals_distribution",
        "plot_retrieval_at_k",
        "plot_retrieval_difference",
        "plot_roc",
        "plot_roc_curve",
        "plot_silhouette",
        "plotters",
        "project_embeddings",
        "stack",
        "test",
    }
)


def _api_names() -> frozenset[str]:
    """
    Return the names re-exported from ``scikitplot.api``.

    Returns
    -------
    frozenset of str
        :data:`_API_EXPORTS` when ``scikitplot.api`` is installed; empty when
        it is not (a partial distribution).

    Notes
    -----
    **User.** ``scikitplot.plot_roc`` and the other plotting functions resolve
    as before, and ``dir(scikitplot)`` lists them, but neither looking up a
    name the package does not have nor listing the package imports the
    plotting API (scikit-learn, SciPy, the vendored seaborn) any more.

    **Developer.** The names are a checked copy of ``scikitplot.api.__all__``,
    not discovered by importing it. Discovery imported ``scikitplot.api`` for
    every attribute the module lacked -- tools probe modules for optional
    names all the time, pytest five times per collected package -- and a
    failed import was retried by every later probe, since nothing remembered
    it. Only whether the package is installed is checked here
    (:func:`importlib.util.find_spec`, which imports nothing below
    ``scikitplot``); a broken ``scikitplot.api`` therefore fails when one of
    its names is used, with the import error as the cause, not when an
    unrelated name is looked up.
    """
    from importlib.util import find_spec  # noqa: PLC0415

    if find_spec(__name__ + ".api") is None:
        return frozenset()
    return _API_EXPORTS


## Customize dir(object) behavior to control what attributes are displayed.
## By default, dir() lists all names in the module's global namespace,
## including functions, classes, variables, and special attributes like '__doc__'.
## Reference: https://docs.python.org/3/library/functions.html#dir
## dir() default behavior: Similar to globals().keys().
## To customize what dir() returns, define a custom __dir__() function within the module.
def __dir__() -> list[str]:
    """
    Return a sorted list of custom attributes for the module.

    This function overrides the default `dir()` behavior to display
    a custom list of attributes defined in the `__all__` variable.

    Returns
    -------
    list of str
        A sorted list of attribute names defined in `__all__`.

    Examples
    --------
    >>> import scikitplot as sp
    >>> dir(sp)  # sp.__dir__()
    ['attribute1', 'attribute2', 'attribute3']  # Example output

    >>> from scikitplot import __dir__
    >>> __dir__()
    ['attribute1', 'attribute2', 'attribute3']  # Example output

    """
    # logger.info("List of scikitplot flavors...")
    # return __all__
    # Remove, filters out private/dunder names.
    return [
        s
        for s in sorted(
            # Set-like <class 'dict_keys'>
            (globals().keys() | {})
            # .union(__all__)
            .union(_submodules)
            # submodule directly
            .union(_api_names())
            # diff
            .difference(
                {
                    "_submodules",
                }
            )
        )
        if not s.startswith("_")
    ] + [
        "__git_hash__",
        "__numpy_version__",
        "__version__",
        "__bibtex__",
        "__citation__",
    ]


## Dynamically import submodules only when they are accessed (lazy-loading mechanism).
## Avoid loading unnecessary submodules, reducing initial import overhead.
## Provide clear error handling and suggestions for unresolved attributes.
def _dependency_hint(name: str) -> str | None:
    """Return the install command for a missing optional dependency, or None."""
    from ._distributions import dependency_hint  # noqa: PLC0415

    return dependency_hint(name)


def __getattr__(  # ruff: ignore[too-many-branches, too-many-return-statements]
    name: str,
    package: str | None = None,
    suggestion: bool = False,
) -> any:
    """
    Dynamically handle undefined attribute access in a module.

    This function is triggered when an attribute is not found in the module.
    It attempts to dynamically import a submodule or resolve the attribute.
    Optionally, suggestions for close matches are provided.

    Parameters
    ----------
    name : str
        The name of the missing attribute being accessed.

    package : str, optional
        The package name for relative import resolution.
        Defaults to the current module's name.

    suggestion : bool, optional
        If True, suggests close attribute names when not found.

    Returns
    -------
    Any
        The resolved attribute or submodule if found.

    Raises
    ------
    AttributeError
        If the attribute cannot be resolved.
    """
    # logger.info(f"Try to load {name!r}")
    package = package or __name__
    try:
        # Check if it's already in the module's global scope
        if name in globals():  # ?frozenset
            return globals()[name]

        # Avoid importing things that aren't needed for building
        # which might import the main scikitplot module
        if name == "test":
            from ._testing._pytesttester import PytestTester  # Pytest testing

            test = PytestTester(__name__)
            del PytestTester
            return test

        # Resolved on first use so that importing scikitplot does not import
        # NumPy; cached in the module namespace so this runs at most once.
        if name == "__numpy_version__":
            from numpy import __version__ as numpy_version

            globals()[name] = numpy_version
            return numpy_version

        # Try importing as a submodule
        # import_module(f"{package}.{name}")              # high-level function, Return submodule directly
        # import_module(f".{name}", package=package)      # high-level function, Return submodule directly
        # __import__(f"{package}.{name}", fromlist=[""])  # Return submodule directly (module_name, fromlist=["" or class_name])
        # __import__(f"{__name__}.{name}")                # low-level function, not return submodule directly
        from importlib import import_module

        # Declared package/module names are cheaper and more fundamental than
        # API-symbol discovery.  Resolve them first so asking for a lightweight
        # submodule does not import ``scikitplot.api`` (and therefore optional
        # or compiled dependencies) merely to prove the name is not an API
        # function.  This is especially important for partial distributions.
        if name in _submodules:
            if name in ("visualkeras",):  # noqa: FURB171
                from ._compat.optional_deps import LazyImport

                return LazyImport(f"{package}.{name}")
            return import_module(f"{package}.{name}")

        if name in _api_names():
            # Every exported name is an attribute of the imported package
            # (a function, or a subpackage it imports), so no helper module is
            # needed: a partial distribution that ships ``api`` without
            # ``_compat`` serves it too.
            return getattr(import_module(f"{package}.api"), name)

        # Lazily load scikitplot flavors to avoid excessive dependencies.
        # defensive; visualkeras is in _submodules
        if name in ("visualkeras",):  # ruff: ignore[single-item-membership-test]
            # Avoiding heavy imports top level module unless actually used
            from ._compat.optional_deps import LazyImport

            # return any object, If any
            return LazyImport(f"{package}.{name}")
        return import_module(f"{package}.{name}")  # submodule directly
    except (
        AttributeError,
        ImportError,
        ModuleNotFoundError,
        RecursionError,
    ) as e:
        suggestion_msg = ""
        if suggestion:
            # pylint: disable=import-outside-toplevel
            from difflib import get_close_matches
            from sys import modules

            # Everything in namespace dir()
            available = list(globals().keys()) + list(
                getattr(modules[package], "__all__", [])
            )
            # Generate suggestions for mistyped names.
            matches = get_close_matches(name, available)
            if matches:
                suggestion_msg += f"Did you mean: {', '.join(matches)}?\n\n"
        # A known submodule that is itself absent (as opposed to one of its
        # dependencies being absent) was not installed: name the distribution
        # that ships it. An unknown name gets no such hint, because nothing
        # ships it.
        if (
            name in _submodules
            and isinstance(e, ModuleNotFoundError)
            and e.name == f"{package}.{name}"
        ):
            from ._distributions import install_hint

            suggestion_msg += (
                f"{e.name!r} is not installed. "
                f"Install it with: {install_hint(e.name)}\n\n"
            )
        # A third-party package that one of the parts imports is absent: name
        # the optional-dependency group that installs it (read from the
        # installed metadata), so "No module named 'seaborn'" says what to run.
        # A package no extra installs falls through to the installation
        # report below.
        elif (
            isinstance(e, ModuleNotFoundError)
            and e.name
            and e.name.split(".")[0] != package
            and (_hint := _dependency_hint(e.name.split(".")[0]))
        ):
            suggestion_msg += (
                f"{e.name.split('.')[0]!r} is an optional dependency. "
                f"Install it with: {_hint}\n\n"
            )
        # A part that is present and still fails to import usually fails for
        # a reason outside it: versions that do not work together. The
        # installation report names those, each with its fix, so the reader
        # is not left with an error from deep inside another package.
        elif name in _submodules:
            from ._distributions import report as _report

            _problems = _report()["problems"]
            if _problems:
                suggestion_msg += (
                    "This installation has problems that may be the cause:\n- "
                    + "\n- ".join(_problems)
                    + "\n\n"
                )
        # Raise an error indicating the attribute could not be found,
        # with suggestions if any.
        raise AttributeError(
            f"Module {package!r} has no attribute {name!r}. {suggestion_msg}{e}"
        ) from e


######################################################################
## online search helper scikit-plots
######################################################################


def _validate_base_url(url: str) -> str:
    """
    Validate that the base URL is a safe absolute HTTP(S) URL.

    Parameters
    ----------
    url : str
        URL string to validate.

    Returns
    -------
    str
        The original URL, confirmed valid and safe.

    Raises
    ------
    TypeError
        If ``url`` is not a string.
    ValueError
        If the scheme is not ``http`` or ``https``, or if the host
        (netloc) is absent — which would allow path-relative or
        protocol-relative URLs to slip through.
    """
    from urllib.parse import urlparse  # pylint: disable=import-outside-toplevel

    if not isinstance(url, str):
        raise TypeError(f"URL must be a str, got {type(url).__name__!r}")

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"Unsafe or missing URL scheme {parsed.scheme!r}: "
            "only 'http' and 'https' are permitted."
        )
    # Critical: reject URLs with no host — urlparse accepts "https:///path"
    # which has scheme="https" but netloc="" and would bypass the scheme check.
    if not parsed.netloc:
        raise ValueError(
            f"URL {url!r} has no host (netloc). A fully qualified host is required."
        )
    return url


def _build_docs_url(base: str, search_page: str, query: str) -> str:
    """
    Build a documentation search URL safely using ``urlunparse``.

    Avoids string concatenation by reconstructing the URL from its
    parsed components, ensuring no injection via ``query`` or ``search_page``.

    Parameters
    ----------
    base : str
        Validated base URL without a trailing slash
        (e.g. ``"https://scikit-plots.github.io/dev"``).
    search_page : str
        Relative search page path (e.g. ``"search.html"``).
    query : str
        Raw search query; will be percent-encoded by ``urlencode``.

    Returns
    -------
    str
        Complete, percent-encoded URL string safe to pass to
        ``webbrowser.open``.
    """
    from urllib.parse import (  # pylint: disable=import-outside-toplevel
        urlencode,
        urlparse,
        urlunparse,
    )

    parsed = urlparse(base)
    # Combine base path with the search page, normalising slashes
    base_path = parsed.path.rstrip("/")
    full_path = f"{base_path}/{search_page.lstrip('/')}"
    # urlencode percent-encodes the query value — no injection possible
    query_str = urlencode({"q": query})
    return urlunparse((parsed.scheme, parsed.netloc, full_path, "", query_str, ""))


def online_help(
    query: str = "",
    docs_root_url: str = "https://scikit-plots.github.io/",
    search_page: str = "search.html",
    new_window: int = 0,
) -> bool:
    """
    Open the online documentation search page in the default web browser.

    Parameters
    ----------
    query : str, optional
        The search query. Defaults to ``""``.
    docs_root_url : str, optional
        Base URL of the documentation website.
        Overridden by the ``DOCS_ROOT_URL`` environment variable when set.
        Defaults to ``"https://scikit-plots.github.io/"``.
    search_page : str, optional
        Search page path relative to ``docs_root_url``.
        Defaults to ``"search.html"``.
    new_window : int, optional
        Browser open mode — ``0`` same window, ``1`` new window,
        ``2`` new tab. Defaults to ``0``.

    Returns
    -------
    bool
        ``True`` if the browser was successfully launched, ``False``
        otherwise.

    Raises
    ------
    Does not raise — all errors are caught and logged; returns ``False``.

    Notes
    -----
    **User:** Requires an active internet connection. The URL printed to
    stderr shows the exact page that will open.

    **Developer:** URL construction is intentionally separated into
    ``_validate_base_url`` and ``_build_docs_url`` so that each concern
    is independently testable and the security boundary is explicit.
    ``os.getenv`` is resolved *before* validation so that an unsafe env
    value is rejected with a clear error rather than silently used.

    Examples
    --------
    >>> import scikitplot
    >>> scikitplot.online_help("installation")
    https://scikit-plots.github.io/dev/search.html?q=installation
    """
    try:
        import os
        import sys
        import webbrowser

        version_type = "dev" if "dev" in __version__ else "stable"

        # Resolve env override first so validation catches bad env values too.
        raw_base = os.getenv("DOCS_ROOT_URL", docs_root_url).strip().rstrip("/")
        versioned_base = f"{raw_base}/{version_type}"

        # Validate *before* any use — this is the security gate.
        _validate_base_url(versioned_base)

        # Build the final URL via urlunparse, not f-string concatenation.
        full_url = _build_docs_url(versioned_base, search_page, query)

        sys.stderr.write(f"{full_url}\n")
        return webbrowser.open(full_url, new=new_window)

    except (TypeError, ValueError) as e:
        logger.error("Invalid documentation URL — refusing to open browser: %s", e)
        return False
    except ModuleNotFoundError as e:
        logger.exception("Error opening documentation: %s", e)
        return False


######################################################################
##
######################################################################


def set_seed(seed: int = 42):
    """
    Seed Python, NumPy, PyTorch and an already imported TensorFlow.

    Parameters
    ----------
    seed : int, default=42
        The seed given to every generator.

    Returns
    -------
    np_random : numpy.random.Generator or None
        A NumPy random Generator seeded with ``seed``; ``None`` when NumPy
        cannot be imported.

    Notes
    -----
    **User notes.** TensorFlow is seeded only when it has been imported
    before the call; import it first if its seed matters.

    **Developer notes.** Importing TensorFlow here loaded its native
    libraries into every caller's process. With TensorFlow loaded first, a
    later import of triton (by ``torch._dynamo``, ``transformers`` or
    ``sentence-transformers``) crashes the process with SIGSEGV and no Python
    error (measured with tensorflow 2.21.0 and triton 3.8.0; the reverse
    order works), so a call to ``set_seed`` could crash an unrelated library
    later in the same program.
    """
    import contextlib
    import random
    import sys

    random.seed(seed)

    # NumPy (legacy API)
    try:
        import numpy as np

        np.random.seed(seed)  # noqa: NPY002
    except Exception:  # noqa: BLE001
        pass

    # NumPy (modern API)
    try:
        import numpy as np

        np_random = np.random.default_rng(seed)
    except Exception:  # noqa: BLE001
        np_random = None

    # PyTorch
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:  # noqa: BLE001
        pass

    # TensorFlow: only one the caller already imported (see Notes).
    tf = sys.modules.get("tensorflow")
    if tf is not None:
        with contextlib.suppress(Exception):
            tf.random.set_seed(seed)

    return np_random


######################################################################
## IPython extension: `%load_ext scikitplot`
######################################################################


def load_ipython_extension(ipython):
    """
    Register the scikitplot magics in IPython (``%load_ext scikitplot``).

    Parameters
    ----------
    ipython : IPython.core.interactiveshell.InteractiveShell
        The shell IPython passes.

    Notes
    -----
    The magics (``%scikitplot``, ``%scikitplot_profile``,
    ``%scikitplot_config``) live in :py:mod:`scikitplot._ipymagic`, imported
    only here, so ``import scikitplot`` never imports IPython.
    """
    from ._ipymagic import load_ipython_extension as _load  # noqa: PLC0415

    _load(ipython)


def unload_ipython_extension(ipython):
    """
    Remove the scikitplot magics from IPython (``%unload_ext scikitplot``).

    Parameters
    ----------
    ipython : IPython.core.interactiveshell.InteractiveShell
        The shell IPython passes.
    """
    from ._ipymagic import unload_ipython_extension as _unload  # noqa: PLC0415

    _unload(ipython)
