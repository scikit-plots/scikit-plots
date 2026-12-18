# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Optional third-party packages the shipped tests may find missing.

The extension's HTML conversion and the services it ships (the HF Spaces
proxy, its storage and security layers) have their own dependencies, which
an installed scikit-plots does not pull in. A test module that cannot import
one of them is **skipped**, with the package named, instead of failing
collection; any other import failure stays an error.

User notes
----------
Run the full suite with every test active by installing the partial
distribution's extras, ``pip install "scikit-plots-sphinx-ext[ai-assistant,proxy]"``
(or the proxy's ``requirements.lock``). ``pytest -rs`` lists what was skipped
and why.

Developer notes
---------------
:data:`OPTIONAL_IMPORTS` is the import-name form of the ``ai-assistant`` and
``proxy`` extras of ``libs/sphinx-ext/pyproject.toml``; a repository-plane
test keeps the two equal, so a new dependency there cannot silently turn
into a collection error here. Set :data:`REQUIRE_ENV` to ``1`` in a lane that
installs them all: a missing one is then a collection error again, so the
lane cannot pass by skipping.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterable

__all__ = [
    "DISTRIBUTION_IMPORT_NAMES",
    "OPTIONAL_IMPORTS",
    "REQUIRE_ENV",
    "absent_optional_imports",
    "missing_optional_import",
]

#: Distribution name (normalized) -> top-level import name, where they differ.
DISTRIBUTION_IMPORT_NAMES: dict[str, str] = {
    "beautifulsoup4": "bs4",
    "pyyaml": "yaml",
    "huggingface-hub": "huggingface_hub",
    "typing-extensions": "typing_extensions",
}

#: Top-level import names of the ``ai-assistant`` and ``proxy`` extras.
OPTIONAL_IMPORTS: frozenset[str] = frozenset(
    {
        "bs4",
        "cryptography",
        "fastapi",
        "httpx",
        "huggingface_hub",
        "markdownify",
        "pandas",
        "redis",
        "starlette",
        "tomli",
        "typing_extensions",
    }
)

#: ``1`` turns every skip below back into a collection error.
REQUIRE_ENV = "SKPLT_AI_ASSISTANT_REQUIRE_OPTIONAL"


def missing_optional_import(exc: BaseException | None) -> str | None:
    """
    Return the optional package an import failure is about, or ``None``.

    Parameters
    ----------
    exc : BaseException or None
        The error raised while importing a test module; its ``__cause__`` and
        ``__context__`` chain is followed, because pytest and the case loader
        wrap the original error.

    Returns
    -------
    str or None
        The top-level name of a missing package in :data:`OPTIONAL_IMPORTS`;
        ``None`` for anything else (a missing first-party module, a package
        present but broken at import, or :data:`REQUIRE_ENV` set).

    Examples
    --------
    >>> missing_optional_import(ModuleNotFoundError("x", name="fastapi.routing"))
    'fastapi'
    >>> missing_optional_import(ModuleNotFoundError("x", name="scikitplot.nope")) is None
    True
    """
    if os.environ.get(REQUIRE_ENV, "").strip() == "1":
        return None
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ModuleNotFoundError) and exc.name:
            top = exc.name.partition(".")[0]
            return top if top in OPTIONAL_IMPORTS else None
        exc = exc.__cause__ or exc.__context__
    return None


def absent_optional_imports(names: Iterable[str]) -> list[str]:
    """
    Return the names in *names* that cannot be found, in order.

    Parameters
    ----------
    names : iterable of str
        Top-level import names; each must be in :data:`OPTIONAL_IMPORTS`.

    Returns
    -------
    list of str
        The missing ones; always ``[]`` when :data:`REQUIRE_ENV` is set, so a
        lane with every dependency installed runs the test and fails loudly.

    Raises
    ------
    ValueError
        For a name outside :data:`OPTIONAL_IMPORTS`: a first-party module or a
        required dependency is never a reason to skip.
    """
    names = list(names)
    unknown = [n for n in names if n not in OPTIONAL_IMPORTS]
    if unknown:
        raise ValueError(f"not optional test dependencies: {unknown}")
    if os.environ.get(REQUIRE_ENV, "").strip() == "1":
        return []
    return [n for n in names if importlib.util.find_spec(n) is None]
