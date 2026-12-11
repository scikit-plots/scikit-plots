.. _spep_009:

========================================================
SPEP009: Annoy element types with run-time support tiers
========================================================

:Status: Progress
:Type: Standards Track
:Created: 2026-12-03

.. contents::
   :local:

Status
======

**Progress**: float16 run-time dispatch, float80 and ``supported_dtypes()`` are
merged; the multiprecision backend (256/512 bits) and a widened I/O bridge are
designed and deferred. Records: ``maintenances/annoy/_maintenance/history/``
``FLOAT_TYPE_ANALYSIS_AND_DESIGN.md``, ``FLOAT80_DTYPE.md``,
``RUN25_FLOAT16_RUNTIME_DISPATCH.md``, ``DEFERRED_FUTURE_WORK.md``.

Abstract
========

Annoy's element types (float16, float32, float64, float80, float128, and
integers) declare a **support tier** that is queryable at run time: native,
accelerated (a hardware path chosen after a CPU probe), emulated, or
unavailable. No tier is chosen by a compile-time CPU macro that the running CPU
may not honour.

Detailed description
====================

**Real case.** ``float16_t`` chose its implementation at compile time
(``#if defined(__F16C__)``). With ``cpu-dispatch=max``, F16C and AVX-512
intrinsics were compiled into dispatch variants, and on a host that reports
but does not fully honour those features the whole ``_annoy`` suite died with
"Illegal instruction" (the float128 and extended-dtype tests both convert
through float16).

**Design.**

- float16 on x86 GCC/Clang compiles both converters (portable scalar, and F16C
  through ``__attribute__((target("f16c")))``) and picks one per call from a
  cached ``__builtin_cpu_supports("f16c")``. A C++ test proves the two
  bit-identical, so the choice changes speed, never results.
- ``supported_dtypes()`` reports each type's tier, size and precision.
- float80 (``long double``, 64-bit mantissa) is one row of the data-driven
  ``data_types`` list in ``annoylib.pyx.in``/``.pxd.in``.
- Public I/O stays ``double`` (the ``_w`` bridge); wider types help internal
  distance arithmetic only. A widened bridge is part of the deferred work.

Implementation
==============

Done: float16 run-time dispatch (``_annoy`` suite from "Illegal instruction" to
434 passed), float80, ``supported_dtypes()``. Open: (A) a multiprecision
backend for 96/256/512 bits; (B) widened input/output.

Backward compatibility
======================

Existing dtypes keep their results (proven bit-identical for float16).
Unavailable tiers raise a clear error instead of building.

Alternatives
============

- *Disable F16C entirely*: loses the fast path on CPUs that have it.
- *Lower* ``cpu-dispatch``: hides the defect instead of removing it; see
  :ref:`spep_001` for the dispatch policy now in place.
