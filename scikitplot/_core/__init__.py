"""
Compiled core shared by the native extensions.

``scikitplot._core._cpu`` is NumPy's CPU check and report for the package:
``import scikitplot`` imports it before any other compiled module, and
:func:`scikitplot.show_runtime` prints it. See
``scikitplot/_core/src/common/VENDOR.md`` for the NumPy sources it uses.
"""
