.. _spep_001:

=====================================================================
SPEP001: NumPy's CPU baseline and run-time dispatch for compiled code
=====================================================================

:Status: Completed
:Type: Standards Track
:Created: 2026-12-11

.. contents::
   :local:

Status
======

**Completed**: implemented and merged into ``main``.

Branches and Pull requests
==========================

- `#1139 <https://github.com/scikit-plots/scikit-plots/pull/1139>`__:
  vendor NumPy's Meson ``features`` module, ``meson_cpu`` and SIMD checks.
- `#1140 <https://github.com/scikit-plots/scikit-plots/pull/1140>`__:
  CPU baseline and run-time dispatch; the CPU check at import in every
  compiled submodule; ``scikitplot.show_runtime()``; the
  ``check_cpu_isa.py`` gates; the developer guide
  (:doc:`../../guide_cpu_dispatch`).
- `#1142 <https://github.com/scikit-plots/scikit-plots/pull/1142>`__:
  portable ``lanes`` kernels for the ``scikit-plots-annoy`` wheel, which is
  built without dispatch.

Abstract
========

Every compiled extension of scikit-plots is built for one portable CPU
**baseline** and checks at import that the CPU has it, exactly as NumPy
does. Hot kernels are compiled again for newer CPUs (**dispatch targets**)
and the best copy is chosen once at import. Wheels run on every CPU of their
platform, and a machine with AVX2 or AVX-512 still gets the faster code.

Detailed description
====================

A real case
-----------

A user installs a scikit-plots wheel on a 2010 server (Intel Westmere:
SSE4.2, no AVX) and builds an Annoy index:

.. code-block:: python

   from scikitplot.annoy import Annoy   # or scikitplot.cexternals._annoy
   index = Annoy(128, "angular")

**Before this SPEP** the extensions were compiled with ``-march=native`` on
the CI runner, a recent CPU with AVX-512. The import ran an AVX-512
instruction on the old CPU and the interpreter died:

.. code-block:: text

   Illegal instruction (core dumped)

No traceback and no error message, and nothing in CI showed it, because CI
runners are new CPUs. The same build was also *slower* than necessary on
machines newer than the runner's ``-march`` level allowed for.

**After this SPEP** the same wheel imports on the old server and uses the
baseline kernels. On an AVX2 laptop it picks the ``X86_V3`` copy and on an
AVX-512 server the ``X86_V4`` copy, all from one wheel:

.. code-block:: text

   $ python -c "import scikitplot; scikitplot.show_runtime()"   # an AVX-512 server
   CPU baseline (required): X86_V2
   Dispatch targets found:  X86_V3 X86_V4 AVX512_ICL AVX512_SPR
   Dispatch targets not found: none
   scikitplot.cexternals._annoy.annoylib: dot[f32] -> X86_V4
   scikitplot.cexternals._annoy.annoylib: euclidean[f32] -> X86_V4
   scikitplot.cexternals._annoy.annoylib: manhattan[f32] -> X86_V4

   $ NPY_DISABLE_CPU_FEATURES="X86_V4 X86_V3" python -c "import scikitplot; scikitplot.show_runtime()"
   ...
   scikitplot.cexternals._annoy.annoylib: dot[f32] -> baseline(X86_V2)

A build for a CPU below the baseline (for example a ``native`` build copied
to an older machine) now fails at import with NumPy's message instead of
crashing:

.. code-block:: text

   RuntimeError: scikit-plots was built with baseline optimizations:
   (<the build's baseline>) but your machine doesn't support:
   (<the missing features>).

Measured on x86_64 (ns per call at 1024 floats, ``bench_kernels.py``):

.. list-table::
   :header-rows: 1

   * - Annoy kernel
     - old ``-march=native`` build
     - baseline (X86_V2)
     - X86_V3 (AVX2)
     - X86_V4 (AVX-512)
   * - dot
     - 52.6
     - 63.2
     - 39.5
     - 42.4
   * - squared Euclidean
     - 57.2
     - 76.9
     - 48.2
     - 45.9
   * - Manhattan
     - 60.5
     - 77.8
     - 51.5
     - 49.8

The separate ``scikit-plots-annoy`` wheel (setuptools, no dispatch) went from
514 to 71 ns per dot product with the ``lanes`` kernels (#1142).

Every compiled submodule
------------------------

Each module below runs NumPy's CPU check at import
(``skplt_cpu_module_init``) and publishes ``__cpu_baseline__``,
``__cpu_dispatch__``, ``__cpu_features__`` and ``__cpu_targets_info__``.

.. list-table::
   :header-rows: 1
   :widths: 42 20 38

   * - Module
     - Language / binding
     - Source
   * - ``scikitplot._core._cpu``
     - C (CPython API)
     - ``_core/src/skplt_cpu/_cpu_module.c``; imported first by
       ``import scikitplot``
   * - ``scikitplot.cexternals._annoy.annoylib``
     - C++ (CPython API)
     - ``cexternals/_annoy/src/annoymodule.cc``; **dispatches** its float32
       kernels (``annoy_kernels.dispatch.c``)
   * - ``scikitplot.annoy._annoy.annoylib``
     - Cython (C++)
     - ``annoy/_annoy/annoylib.pyx.in``; same kernels
   * - ``scikitplot.random._kiss.kiss_random``
     - Cython
     - ``random/_kiss/kiss_random.pyx``
   * - ``scikitplot.memmap._memmap.mem_map``
     - Cython
     - ``memmap/_memmap/mem_map.pyx``
   * - ``scikitplot.cexternals._editdistance.bycython``
     - Cython
     - ``cexternals/_editdistance/bycython.pyx``
   * - ``scikitplot.cexperimental._cy_cexperimental``
     - Cython
     - ``cexperimental/_cy_cexperimental.pyx``
   * - ``scikitplot.cexperimental._py_cexperimental``
     - C++ (pybind11)
     - ``cexperimental/bindings/_py_cexperimental.cpp``
   * - ``scikitplot.nc._nc``
     - C++ (CPython API)
     - ``nc/src/nc.cpp``
   * - ``scikitplot.nc._linalg._linalg``
     - C++ (pybind11)
     - ``nc/_linalg/src/module_linalg.cpp``
   * - ``scikitplot.nc._version.__version``
     - Cython
     - ``nc/_version/_version.pyx``
   * - ``scikitplot.nc._version._version``
     - C++ (pybind11)
     - ``nc/_version/src/module_version.cpp``

Vendored modules we do not edit (``scikitplot._lib._ccallback_c``, its test
modules, and two bundled astropy statistics modules) rely on the
package-level check and are listed with the reason in
``scikitplot._core.CPU_CHECK_EXEMPT``. A test fails for a compiled module that
is in neither place, so a new extension cannot be added without deciding.

Implementation
==============

1. **Baseline from NumPy's Meson code** (#1139, #1140): ``meson_cpu/``
   (vendored) sets ``-Dcpu-baseline`` (default ``min``: X86_V2 on x86_64,
   ASIMD on aarch64, VSX2 on ppc64le) for every object. No ``meson.build``
   adds a CPU flag; ``check_cpu_isa.py source`` refuses one.
2. **Run-time check** (#1140): NumPy's ``npy_cpu_features`` and dispatch
   code, vendored in ``scikitplot/_core/src/common`` from the same NumPy
   commit, built once as ``npy_cpu_lib`` and linked by every extension.
3. **Dispatched kernels** (#1140): Annoy's float32 dot, squared Euclidean
   and Manhattan distances written once with NumPy's universal intrinsics
   and compiled for ``-Dcpu-dispatch`` (default ``max``: X86_V3, X86_V4,
   AVX512_ICL, AVX512_SPR) by ``mod_features.multi_targets()``.
4. **Gates** (#1140): every Linux x86_64 wheel is disassembled
   (``check_cpu_isa.py binary``); one wheel is imported under QEMU on an
   x86-64-v2 CPU (``smoke``); every dispatch target is tested against a
   float64 reference; the Pyodide wheel is imported in one process.
5. **Builds without dispatch** (#1142): the setuptools build of
   ``scikit-plots-annoy`` uses portable ``lanes`` kernels that the compiler
   vectorizes for its default target, with no CPU flag.
6. **Sync with NumPy**: ``cd tools && make cpu`` re-vendors all three NumPy
   copies from ``NUMPY_CPU_REF`` and applies scikit-plots' patches;
   ``vendor_check.py repro cpu`` proves the tree is reproducible.

Backward compatibility
======================

- **Wheels:** wheels that used to crash on older CPUs now import. Nothing
  that worked before stops working.
- **Results:** float32 distances can differ in the last bits between CPUs,
  because the vector width changes the summation order, as with NumPy's own
  reductions. Pin a target with
  ``NPY_DISABLE_CPU_FEATURES="X86_V4 X86_V3"`` (the baseline everywhere)
  for bit-identical results across machines. NumPy refuses the old
  per-instruction names here ("You cannot disable CPU features (AVX512F
  ...), since they are not part of the dispatched optimizations").
- **Native builds:** ``pip install . -Csetup-args=-Dcpu-baseline=native``
  restores a build for one machine only. It must not be published or shared
  between machines.

Alternatives
============

- **Keep ``-march=native`` and build on old runners.** Rejected: every
  user pays for the oldest CPU, and the next runner upgrade reintroduces the
  crash silently.
- **One wheel per CPU level.** Rejected: it multiplies the wheel matrix,
  and pip cannot choose between them.
- **Hand-written CPUID checks and intrinsics per module.** Rejected: it
  duplicates what NumPy maintains, tests and documents, and the feature
  names would drift from NumPy's (``NPY_DISABLE_CPU_FEATURES``,
  ``show_runtime``).
- **Run-time dispatch in the setuptools build too.** Deferred: it would
  re-implement Meson's per-target builds and generated headers in
  ``setup.py``. The ``lanes`` kernels close most of the gap (#1142).
