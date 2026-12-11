"""
Compiled core shared by the native extensions.

``scikitplot._core._cpu`` is NumPy's CPU check and report for the package:
``import scikitplot`` imports it before any other compiled module, and
:func:`scikitplot.show_runtime` prints it. See
``scikitplot/_core/src/common/VENDOR.md`` for the NumPy sources it uses.
"""

from __future__ import annotations

__all__ = ["CPU_CHECK_EXEMPT"]

#: Compiled modules that do not run NumPy's CPU check themselves: vendored
#: copies (SciPy's ``_lib``, astropy's ``stats``) left as their upstream wrote
#: them. ``import scikitplot`` imports ``_cpu`` first, so the package-level
#: check still runs before any of them. Every other compiled module calls
#: ``skplt_cpu_module_init()`` (``src/skplt_cpu/skplt_cpu.h``); the tests and
#: ``tools/wheels/wasm_smoke.py`` fail on a module that is in neither group.
CPU_CHECK_EXEMPT = frozenset(
    {
        "scikitplot._lib._ccallback_c",
        "scikitplot._lib._test_ccallback",
        "scikitplot._lib._test_deprecation_call",
        "scikitplot._lib._test_deprecation_def",
        "scikitplot.cexternals._astropy.stats._fast_sigma_clip",
        "scikitplot.cexternals._astropy.stats._stats",
    }
)
