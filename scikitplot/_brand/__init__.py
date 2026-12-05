# scikitplot/_brand/__init__.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Branding: the logo, the terminal banners, and the brand kit.

Everything is reachable from the package, and nothing is imported until it is
first used::

    import scikitplot._brand as brand

    brand.figlet("scikit-plots", "slant")  # from _banner
    brand.draw()  # from _logo
    brand._logo.save  # the submodule itself
    from scikitplot._brand import *  # the names of _banner and _logo

Notes
-----
User note: the logo and banner command lines run as
``python -m scikitplot._brand._logo`` and
``python -m scikitplot._brand._banner``.

Developer note: the submodules load lazily (:pep:`562`). Loading ``_banner``
or ``_logo`` here would put it in :data:`sys.modules` before ``runpy`` runs it
as ``__main__``, so ``python -m`` would warn and execute a second copy, and
every ``import scikitplot._brand`` would pull in Matplotlib. ``__all__`` is a
literal because a star import reads it before anything loads;
``tests/test___init__.py`` holds it equal to the submodules' own ``__all__``.
``main`` is in both submodules, so it is reached through them, not the package.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # for type checkers and linters only; nothing below runs
    from . import _banner, _eukrina, _kit, _logo  # noqa: F401
    from ._banner import (
        BANNER_SPECS,
        CASE_TRANSFORMS,
        DEFAULT_BANNER_DIR,
        DEFAULT_TEXT,
        DEFAULT_TEXT_CASE,
        BannerGenerationError,
        BannerSpec,
        FigletNotFoundError,
        apply_text_case,
        box_block,
        box_double,
        box_none,
        box_rounded,
        box_solid,
        figlet,
        generate_all,
        generate_banner,
        parse_args,
    )
    from ._logo import (
        DotsMode,
        Preset,
        Theme,
        Variant,
        create,
        draw,
        list_size_presets,
        list_variants,
        save,
        show,
        wordmark,
    )

#: Submodules reachable as attributes, each loaded on first access.
_SUBMODULES = ("_banner", "_eukrina", "_kit", "_logo")

#: The public names of ``_banner`` and ``_logo``, by the submodule that holds
#: them (their ``__all__``, in order).
_EXPORTS = {
    "_banner": (
        "BANNER_SPECS",
        "CASE_TRANSFORMS",
        "DEFAULT_BANNER_DIR",
        "DEFAULT_TEXT",
        "DEFAULT_TEXT_CASE",
        "BannerGenerationError",
        "BannerSpec",
        "FigletNotFoundError",
        "apply_text_case",
        "box_block",
        "box_double",
        "box_none",
        "box_rounded",
        "box_solid",
        "figlet",
        "generate_all",
        "generate_banner",
        "main",
        "parse_args",
    ),
    "_logo": (
        "DotsMode",
        "Preset",
        "Theme",
        "Variant",
        "create",
        "draw",
        "list_size_presets",
        "list_variants",
        "main",
        "save",
        "show",
        "wordmark",
    ),
}


def _owners(exports: dict[str, tuple[str, ...]]) -> dict[str, str]:
    """
    Map each exported name to the submodule that holds it.

    A name two submodules export (``main``: each module's command line) is
    left out: as a package name it would mean whichever was imported last.
    Reach it through its submodule, ``_banner.main`` or ``_logo.main``.
    """
    seen: dict[str, list[str]] = {}
    for module, names in exports.items():
        for name in names:
            seen.setdefault(name, []).append(module)
    return {name: modules[0] for name, modules in seen.items() if len(modules) == 1}


#: Name -> the submodule that holds it.
_OWNER = _owners(_EXPORTS)

#: A literal, so static tools read it without running this module; the tests
#: hold it equal to the names of ``_OWNER`` and of the ``TYPE_CHECKING`` imports.
__all__ = [
    "BANNER_SPECS",
    "CASE_TRANSFORMS",
    "DEFAULT_BANNER_DIR",
    "DEFAULT_TEXT",
    "DEFAULT_TEXT_CASE",
    "BannerGenerationError",
    "BannerSpec",
    "DotsMode",
    "FigletNotFoundError",
    "Preset",
    "Theme",
    "Variant",
    "apply_text_case",
    "box_block",
    "box_double",
    "box_none",
    "box_rounded",
    "box_solid",
    "create",
    "draw",
    "figlet",
    "generate_all",
    "generate_banner",
    "list_size_presets",
    "list_variants",
    "parse_args",
    "save",
    "show",
    "wordmark",
]


def __getattr__(name: str) -> Any:
    """
    Load a submodule, or a name from one, on first access (:pep:`562`).

    Parameters
    ----------
    name : str
        The attribute being looked up.

    Returns
    -------
    object
        The submodule or the object. A name is cached in the package's
        globals, so the next access does not come back here; a submodule is
        set on the package by the import system.

    Raises
    ------
    AttributeError
        If ``name`` is neither a submodule nor an exported name.
    """
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    module = _OWNER.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the package's names, the lazy ones included, without loading them."""
    return sorted(set(globals()) | set(__all__) | set(_SUBMODULES))
