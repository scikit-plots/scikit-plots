# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
#
# scikit-plots local file, not in numpy/meson: added to the vendored module by
# tools/submodules/patches/meson_features/_compat.patch (`make mf` in tools/).
"""
Meson's argument-checking decorators, on Meson before and after 1.13.

Meson 1.13.0 removed ``noKwargs``, ``noPosargs``, ``typed_kwargs`` and
``typed_pos_args`` from ``mesonbuild.interpreterbase.decorators`` and replaced
them with one decorator, ``TypedArgs``, that checks positional and keyword
arguments together. This module exports the four old names: Meson's own where
they exist, otherwise each built on one ``TypedArgs`` that checks only its own
half (``process_posargs=False`` leaves positional arguments alone and
``unknown_kwargs=True`` leaves keyword arguments alone), so two of them stacked
on one method check what one old pair checked, in either order.

Notes
-----
**Developer notes.** The choice is made by what Meson provides, never by its
version number, so a later Meson that brings the old names back uses them. The
mapping keeps the old return shapes: ``typed_pos_args`` passes
``(positional..., [variadic])``, missing optional arguments are ``None``, and
``typed_kwargs`` fills every unset keyword with its default. Error texts are
the running Meson's own.
"""

try:  # Meson < 1.13
    from ...interpreterbase.decorators import (  # noqa: F401
        noKwargs,
        noPosargs,
        typed_kwargs,
        typed_pos_args,
    )

    #: ``"decorators"`` (Meson's own) or ``"TypedArgs"`` (built here).
    API = "decorators"
except ImportError:  # Meson >= 1.13: one TypedArgs decorator
    from ...interpreterbase.decorators import (
        OptArgInfo,
        PosArgInfo,
        TypedArgs,
        VarArgInfo,
    )

    API = "TypedArgs"

    def noKwargs(f):  # noqa: N802 (Meson's name)
        """Refuse any keyword argument; positional arguments are not checked."""
        return TypedArgs(f.__name__, process_posargs=False)(f)

    def noPosargs(f):  # noqa: N802 (Meson's name)
        """Refuse any positional argument; keyword arguments are not checked."""
        return TypedArgs(f.__name__, unknown_kwargs=True)(f)

    def typed_pos_args(
        name, *types, varargs=None, optargs=None, min_varargs=0, max_varargs=0
    ):
        """
        Check positional arguments as Meson < 1.13's ``typed_pos_args`` did.

        Parameters
        ----------
        name : str
            Function name shown in error messages.
        *types : type or tuple of type
            One entry per required positional argument.
        varargs : type or tuple of type or None, default=None
            Type of the variadic arguments; ``None`` takes none.
        optargs : list of (type or tuple of type) or None, default=None
            Types of the optional positional arguments.
        min_varargs, max_varargs : int, default=0
            Bounds on the number of variadic arguments; ``max_varargs=0`` is
            unbounded.

        Returns
        -------
        TypedArgs
            Checks positional arguments only (``unknown_kwargs=True``).
        """
        var = None
        if varargs is not None:
            var = VarArgInfo(varargs, min_args=min_varargs, max_args=max_varargs)
        return TypedArgs(
            name,
            pos_types=[PosArgInfo(t) for t in types],
            opt_types=[OptArgInfo(t) for t in optargs or []],
            var_types=var,
            unknown_kwargs=True,
        )

    def typed_kwargs(name, *types, allow_unknown=False):
        """
        Check keyword arguments as Meson < 1.13's ``typed_kwargs`` did.

        Parameters
        ----------
        name : str
            Function name shown in error messages.
        *types : KwargInfo
            The accepted keyword arguments.
        allow_unknown : bool, default=False
            Pass keyword arguments not in *types* through unchecked.

        Returns
        -------
        TypedArgs
            Checks keyword arguments only (``process_posargs=False``).
        """
        return TypedArgs(
            name,
            kw_types=list(types),
            unknown_kwargs=allow_unknown,
            process_posargs=False,
        )


__all__ = ["API", "noKwargs", "noPosargs", "typed_kwargs", "typed_pos_args"]
