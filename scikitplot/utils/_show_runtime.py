# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
:func:`show_runtime`: the CPU features this build uses here, as NumPy reports.

User notes
----------
The compiled modules follow NumPy's model: everything is built for a CPU
*baseline*, and hot kernels are compiled again for *dispatch* targets and
chosen at import from the running CPU. ``show_runtime()`` says which
targets this machine has (``found``) and lacks (``not_found``), and which
kernel each module picked. NumPy's ``NPY_ENABLE_CPU_FEATURES`` and
``NPY_DISABLE_CPU_FEATURES`` change the choice and are reported too.

Developer notes
---------------
The report comes from ``scikitplot._core._cpu`` (NumPy's run-time detection)
and from the ``__cpu_targets_info__`` of each module in
:data:`DISPATCHING_MODULES`; add a module there when it gains dispatched
kernels. Only the modules asked for are imported; nothing is cached.
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Iterable

__all__ = ["DISPATCHING_MODULES", "show_runtime"]

#: Modules with kernels compiled per CPU target and chosen at import.
DISPATCHING_MODULES = ("scikitplot.cexternals._annoy.annoylib",)

_ENV_VARS = ("NPY_ENABLE_CPU_FEATURES", "NPY_DISABLE_CPU_FEATURES")
_MODES = ("stdout", "dict")


def _runtime(modules: Iterable[str]) -> dict[str, Any]:
    from .._core import _cpu  # noqa: PLC0415  (compiled; imported on demand)

    features = dict(_cpu.__cpu_features__)
    dispatch = list(_cpu.__cpu_dispatch__)
    kernels: dict[str, Any] = {}
    for name in modules:
        module = importlib.import_module(name)
        kernels[name] = {
            kernel: {sig: dict(info) for sig, info in sigs.items()}
            for kernel, sigs in getattr(module, "__cpu_targets_info__", {}).items()
        }
    return {
        "baseline": list(_cpu.__cpu_baseline__),
        "found": [name for name in dispatch if features.get(name)],
        "not_found": [name for name in dispatch if not features.get(name)],
        "environment": {var: os.environ.get(var) for var in _ENV_VARS},
        "kernels": kernels,
    }


def show_runtime(
    mode: str = "stdout", modules: Iterable[str] | None = None
) -> dict[str, Any] | None:
    """
    Print or return the CPU features and kernels used on this machine.

    Parameters
    ----------
    mode : {'stdout', 'dict'}, default='stdout'
        ``'stdout'`` prints a short report; ``'dict'`` returns it.
    modules : iterable of str, optional
        Modules whose dispatched kernels to report (each is imported).
        Default: :data:`DISPATCHING_MODULES`. ``()`` reports the CPU only.

    Returns
    -------
    dict or None
        With ``mode='dict'``: ``baseline`` (features the build requires),
        ``found`` / ``not_found`` (dispatch targets this CPU has / lacks),
        ``environment`` (NumPy's two variables, ``None`` when unset) and
        ``kernels`` (``{module: {kernel: {signature: {"current": target,
        "available": targets}}}}``, NumPy's ``__cpu_targets_info__``).

    Raises
    ------
    ValueError
        ``mode`` is not one of the values above.
    ImportError
        The compiled core is not installed (a partial distribution), or a
        module in ``modules`` cannot be imported.
    RuntimeError
        This CPU lacks the build's baseline (raised by the import, with the
        missing features named).

    See Also
    --------
    scikitplot.show_versions : versions of Python, scikit-plots and its
        dependencies.
    numpy.show_runtime : the same report for NumPy itself.

    Notes
    -----
    Kernels compiled for different targets may differ in the last bits of
    float32 results (different vector widths). Pin a target with
    ``NPY_DISABLE_CPU_FEATURES`` for bit-identical results across machines.

    Examples
    --------
    >>> import scikitplot as sp
    >>> info = sp.show_runtime(mode="dict")
    >>> sorted(info)
    ['baseline', 'environment', 'found', 'kernels', 'not_found']
    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
    report = _runtime(DISPATCHING_MODULES if modules is None else tuple(modules))
    if mode == "dict":
        return report
    lines: list[str] = [
        f"CPU baseline (required): {' '.join(report['baseline']) or 'none'}",
        f"Dispatch targets found:  {' '.join(report['found']) or 'none'}",
        f"Dispatch targets not found: {' '.join(report['not_found']) or 'none'}",
    ]
    for var, value in report["environment"].items():
        if value is not None:
            lines.append(f"{var}={value}")
    for module, kernels in report["kernels"].items():
        for kernel, sigs in kernels.items():
            for sig, info in sigs.items():
                lines.append(f"{module}: {kernel}[{sig}] -> {info.get('current')}")
    print("\n".join(lines))  # noqa: T201  (the requested output)
    return None
