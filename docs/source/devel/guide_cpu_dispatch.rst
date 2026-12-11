.. _guide-cpu-dispatch:

=============================================
CPU Baseline and Run-time Dispatch (NumPy's)
=============================================

.. contents:: On this page
   :local:
   :depth: 2

scikit-plots builds its compiled extensions the way NumPy builds its own:
one portable **baseline**, plus faster copies of a few hot kernels for newer
CPUs (**dispatch targets**), chosen once at import. This page is for
contributors and reviewers who touch ``meson.build`` files, C/C++/Cython
extensions, the vendored NumPy code, or the wheel CI.

.. important::

   The rule that everything below protects: **a wheel must import on every
   CPU of its baseline.** An instruction above the baseline in ordinary code
   is not a slow path: it is ``SIGILL`` (``Illegal instruction``, the
   interpreter dies) on the users' oldest machines, and nothing in a normal
   CI run shows it, because CI runners are new CPUs.

The model
=========

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Piece
     - Where, and what it does
   * - Baseline
     - ``-Dcpu-baseline`` (``meson.options``, default ``min``): x86-64-v2
       (``X86_V2``) on x86_64, ``ASIMD`` on aarch64, ``VSX2`` on ppc64le.
       Every object of every extension is compiled for it. Set by
       ``meson_cpu/`` (vendored NumPy); no ``meson.build`` adds CPU flags.
   * - Dispatch targets
     - ``-Dcpu-dispatch`` (default ``max``): ``X86_V3``, ``X86_V4``,
       ``AVX512_ICL``, ``AVX512_SPR`` (MSVC: ``X86_V3``). Only ``*.dispatch.c``
       sources are compiled once per target, by
       ``mod_features.multi_targets()``.
   * - Kernels
     - Written once with NumPy's universal intrinsics (``simd/simd.h``,
       ``npyv_*``) in a ``*.dispatch.c`` file. First user:
       ``scikitplot/cexternals/_annoy/src/annoy_kernels.dispatch.c``.
   * - Run-time check
     - ``npy_cpu_init()`` (vendored, ``scikitplot/_core/src/common``): a CPU
       below the baseline raises NumPy's ``RuntimeError`` at import instead
       of crashing. ``NPY_CPU_DISPATCH_CALL`` then picks the best target.
   * - Package-level check
     - ``scikitplot._core._cpu`` is imported first by ``import scikitplot``
       (as ``import numpy`` imports its core first), so modules that do not
       run the check themselves are covered; they are listed with the reason
       in ``scikitplot._core.CPU_CHECK_EXEMPT``.
   * - Report
     - Each checked module has ``__cpu_baseline__``, ``__cpu_dispatch__``,
       ``__cpu_features__`` and ``__cpu_targets_info__``;
       ``scikitplot.show_runtime()`` prints them (modelled on
       ``numpy.show_runtime()``).

Build options
=============

.. code-block:: bash

   pip install .                                         # default: portable wheel
   pip install . -Csetup-args=-Dcpu-baseline=native      # every feature of this machine
   pip install . -Csetup-args=-Dcpu-baseline=x86_v3      # a fleet level (AVX2 machines)
   pip install . -Csetup-args=-Dcpu-dispatch=none        # baseline only, no dispatch copies
   pip install . -Csetup-args=-Ddisable-optimization=true  # no CPU flags at all (debugging)

Compilers whose default is above the baseline
----------------------------------------------

Some toolchains already target more than x86-64-v2 with no flag at all: GCC
15 on Ubuntu 26.04 (GitHub's ``ubuntu-latest``) is configured
``--with-arch-64=x86-64-v3``, and RHEL 10 builds for x86-64-v3. Every object
a source build compiles there uses AVX2 and FMA, whatever ``cpu-baseline``
asks for. ``meson.options`` sets ``cpu-baseline-detect=enabled`` (NumPy's own
option; NumPy's default ``auto`` reacts only to a ``-march`` in
``c_args``), so such a build **declares** what it really requires:

.. code-block:: text

   CPU Optimization Options
     baseline:
       Requested : min+detect
       Enabled   : X86_V2 X86_V3

The import check then refuses an older CPU with NumPy's ``RuntimeError``
instead of crashing with ``SIGILL``, and ``show_runtime()`` reports the true
baseline. Where the compiler defaults to plain x86-64 (the manylinux images,
macOS, MSVC), detection adds nothing: wheels keep the X86_V2 baseline. To
build portable binaries on such a host anyway, lower the compiler's target:
``-Csetup-args=-Dc_args=-march=x86-64-v2 -Csetup-args=-Dcpp_args=-march=x86-64-v2``.

At run time, without rebuilding (same variables as NumPy):

.. code-block:: bash

   NPY_DISABLE_CPU_FEATURES="X86_V4" python -c "import scikitplot; scikitplot.show_runtime()"   # never AVX-512
   NPY_DISABLE_CPU_FEATURES="X86_V4 X86_V3" python ...   # the baseline kernels everywhere
   NPY_ENABLE_CPU_FEATURES="X86_V3" python ...           # only these dispatch targets

The names are NumPy's dispatch targets (``X86_V3``, ``X86_V4``,
``AVX512_ICL``, ``AVX512_SPR`` on x86_64), not single instructions: NumPy
refuses ``AVX512F`` or ``AVX2`` here.

.. warning::

   A ``native`` (or ``-march=native``) build runs only on CPUs with every
   feature of the build machine. Never publish one, never cache one across
   machines (Docker layers, conda environments shared between hosts), and
   never add ``-march=native`` / ``-mcpu=native`` to a ``meson.build``:
   ``check_cpu_isa.py source`` refuses it.

Adding a dispatched kernel
==========================

1. Write the kernel once in ``<name>.dispatch.c`` with ``npyv_*`` intrinsics,
   under ``#if NPY_SIMD`` with a scalar tail, and name each function with
   ``NPY_CPU_DISPATCH_CURFX``.
2. In the module's ``meson.build``, build it with
   ``mod_features.multi_targets('<name>.dispatch.h', '<name>.dispatch.c',
   dispatch: [...], baseline: CPU_BASELINE, prefix: 'NPY_')`` and link the
   result and ``npy_cpu_lib``; add ``npy_cpu_inc`` to the include paths.
3. In plain C, ``#include "<name>.dispatch.h"``, declare with
   ``NPY_CPU_DISPATCH_DECLARE`` and select once at init with
   ``NPY_CPU_DISPATCH_CALL(ptr = fn)``; keep the choice in a function
   pointer, so a call costs one indirect jump.
4. Report it: ``npy_cpu_dispatch_tracer_init`` and ``NPY_CPU_DISPATCH_TRACE``
   fill ``__cpu_targets_info__``; add the module to
   ``DISPATCHING_MODULES`` in ``scikitplot/utils/_show_runtime.py``.
5. Test every target (see `Checks`_) and measure (see `Performance`_).

.. caution::

   Write ``*.dispatch.c`` files in **C**, not C++. NumPy's ``NPY_FINLINE`` is
   ``static inline`` in C but not ``static`` in C++, so the same helper
   compiled for four targets becomes four definitions of one weak symbol and
   the linker keeps an arbitrary one: an AVX-512 copy can end up in the
   baseline path. Call the C kernels from C++ through an ``extern "C"``
   header.

.. caution::

   The vector kernels sum in a different order from a scalar loop (four
   accumulators, then a horizontal sum), so results differ from a naive loop
   in the last bits, and between targets. Compare with a tolerance against
   a float64 reference, never with ``==``; keep the summation order fixed
   so one target always gives the same bits.

Adding a native module
======================

Every new C, C++ or Cython extension must run the CPU check at import:

- C: call ``skplt_cpu_module_init(module)`` in the module's init and fail the
  import when it returns ``-1``.
- Cython: ``cdef extern from "skplt_cpu.h"`` and call it at module level.
- pybind11: call it in ``PYBIND11_MODULE`` and ``throw
  py::error_already_set()`` on failure.

Link ``npy_cpu_lib`` and add ``npy_cpu_inc``. Otherwise list the module in
``scikitplot._core.CPU_CHECK_EXEMPT`` with the reason (vendored code we do
not edit). ``scikitplot/_core/tests/test_cpu.py`` fails for a compiled
module that is in neither place.

.. note::

   ``skplt_cpu_module_init`` gives each module its **own**
   ``__cpu_targets_info__`` dict. NumPy keeps one registry in its module
   state; a process-wide Python object would be shared between
   sub-interpreters, which pybind11 ``per_interpreter_gil`` modules must
   not do.

Keeping in sync with NumPy
==========================

Three folders come from one NumPy commit, ``NUMPY_CPU_REF`` in
``tools/Makefile``:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Folder
     - Contents
   * - ``meson_cpu/``
     - CPU feature definitions for Meson (``-Dcpu-baseline`` names)
   * - ``scikitplot/_core/src/_simd/checks/``
     - feature-test C sources the build compiles
   * - ``scikitplot/_core/src/common/``
     - run-time detection (``npy_cpu_features``), dispatch macros, ``simd/``

Upgrade all three together:

.. code-block:: bash

   # 1. set NUMPY_CPU_REF in tools/Makefile to the new NumPy commit
   cd tools && make cpu                      # vendors, tidies, patches, hashes
   python maint_tools/vendor_check.py repro cpu   # the tree is reproducible
   python maint_tools/verify_vendor.py       # every vendor.lock.json holds
   # 2. update the commit and hashes in scikitplot/_core/src/common/VENDOR.md
   # 3. rebuild, and run the checks below

.. important::

   The three must move together. A feature name that the build defines but
   the run-time detection does not know (or the reverse) is a compile error
   (``'X86_V2' undeclared``); a silent mismatch would select a target the
   CPU check never verified.

.. note::

   scikit-plots' changes to NumPy's files are patches, applied by
   ``make cpu``: ``tools/submodules/patches/meson_cpu/`` and
   ``tools/submodules/patches/numpy_cpu_common/`` (the project name in the
   import messages, the module-local registry, one include). When a patch no
   longer applies, re-make the change on the new upstream file and
   regenerate the patch; never edit the vendored files without one, or the
   next ``make cpu`` drops the change and ``vendor_check.py repro`` fails.

Checks
======

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Command
     - What it proves
   * - ``python tools/maint_tools/check_cpu_isa.py source``
     - no host-only CPU flag in any build recipe; ``meson.options`` keeps
       ``cpu-baseline=min``
   * - ``python tools/maint_tools/check_cpu_isa.py binary --package scikitplot``
     - no instruction above the baseline outside dispatched functions
       (disassembly; runs on every Linux x86_64 wheel)
   * - ``... binary --package scikitplot --baseline X86_V3``
     - the same, against the baseline a source build declares
       (``show_runtime(mode="dict")["baseline"]``); the sdist job of
       ``ci_wheels_conda.yml`` passes it
   * - ``python tools/maint_tools/check_cpu_isa.py smoke --emulator "qemu-x86_64 -cpu Nehalem" ...``
     - every extension imports on an x86-64-v2 CPU (QEMU user mode)
   * - ``NPY_DISABLE_CPU_FEATURES=... pytest scikitplot/cexternals/_annoy/tests/test_cpu_dispatch.py``
     - each target gives the same distances as a float64 reference
   * - ``pytest scikitplot/_core/tests``
     - every compiled module runs the check or is exempt; ``show_runtime``
   * - ``python tools/wheels/wasm_smoke.py``
     - Pyodide wheel: every extension imports in one process, kernels agree

.. tip::

   QEMU's ``-cpu Nehalem`` is x86-64-v2 but OpenBLAS misdetects it; set
   ``OPENBLAS_CORETYPE=Nehalem`` (``--emulator-env``) or NumPy's import
   fails before ours is reached. QEMU's TCG has no AVX-512: ``-cpu Haswell``
   tests ``X86_V3``, the host tests ``X86_V4``.

Performance
===========

``maintenances/cexternals/_annoy/_maintenance/tools/bench_kernels.py``
builds a C harness against each target's static library and times every
kernel (``--native-reference`` adds the old ``-march=native`` build). Time
kernels this way, not with Python-level loops: an end-to-end timing is
dominated by Python and hides a 2x kernel change.

CI and wheels
=============

.. warning::

   Wheel workflows run only when the latest commit message contains
   ``[wheel build]``. A pull request that changes a ``meson.build``, a
   ``*.dispatch.c`` file or anything under ``meson_cpu/`` or
   ``scikitplot/_core/src/`` must have one green wheel run before merge:
   the source and unit checks do not see the wheel's instructions.

- Linux x86_64 wheels: ``tools/wheels/cibw_test_command.sh`` runs the
  ``binary`` gate; one manylinux wheel also runs the QEMU ``smoke`` on
  x86-64-v2 (``ci_wheels_conda.yml``).
- ``scikit-plots-annoy`` wheels: the same ``binary`` gate
  (``ci_wheels_conda_libs.yml``). They are built by setuptools
  (``libs/annoy/setup.py``), without run-time dispatch and without CPU
  flags: Annoy's float kernels there are the ``lanes`` backend, plain C with
  sixteen independent accumulators that the compiler vectorizes for its
  default target (``SIMD_BACKEND == "lanes"``); time them with
  ``bench_kernels.py --reference portable``.
- Pyodide (WebAssembly) wheels: no SIMD dispatch, one process, no
  ``subprocess``; ``wasm_smoke.py`` is the test command. The build step is a
  gate: it must not have ``continue-on-error``.

.. caution::

   ``wasm-ld`` links archives differently from ELF ``ld``: two copies of one
   translation unit (an extension's own sources and a static library built
   from the same file) is a duplicate-symbol error there, while ``ld``
   silently keeps the first. Link each source once.

.. note::

   JupyterLite's xeus-python kernel installs pure-Python wheels only, so
   ``import scikitplot`` must succeed without any compiled module (the
   ``except ImportError`` branch of ``scikitplot/__init__.py``); keep new
   imports of compiled modules behind it.

Review checklist
================

For a change in this area, check that:

- no ``meson.build`` adds ``-march``, ``-mcpu``, ``-mavx*`` or similar
  (``check_cpu_isa.py source``);
- a new extension runs the CPU check or is in ``CPU_CHECK_EXEMPT`` with a
  reason;
- a new kernel is C, has a scalar tail, a fixed summation order, a
  tolerance-based test against float64 for every target, and a benchmark;
- vendored NumPy files changed only through ``make cpu`` and patches, with
  ``VENDOR.md`` and ``vendor.lock.json`` updated in the same change;
- one ``[wheel build]`` run is green, including the ``binary`` gate, the
  QEMU smoke and the Pyodide build.
