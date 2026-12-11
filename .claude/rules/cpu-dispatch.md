# CPU baseline and run-time dispatch

Apply whenever you touch a `meson.build`, `meson.options`, a C/C++/Cython
extension, `meson_cpu/`, `scikitplot/_core/src/`, a `*.dispatch.c` file, or
the wheel workflows.

1. Never add `-march`, `-mcpu`, `-mavx*` or other host-only CPU flags to a
   build recipe; the baseline comes from `meson_cpu` (`-Dcpu-baseline=min`).
   `python tools/maint_tools/check_cpu_isa.py source` must pass.
2. A faster code path is a `*.dispatch.c` kernel (C, not C++; `npyv_*`
   intrinsics; scalar tail; fixed summation order) selected once by
   `NPY_CPU_DISPATCH_CALL`, tested per target with `NPY_DISABLE_CPU_FEATURES`
   against a float64 reference with a tolerance, and timed with
   `maintenances/cexternals/_annoy/_maintenance/tools/bench_kernels.py`.
3. A new compiled module calls `skplt_cpu_module_init` at import, or is
   listed with its reason in `scikitplot._core.CPU_CHECK_EXEMPT`.
4. Vendored NumPy files change only through `cd tools && make cpu` and the
   patches in `tools/submodules/patches/{meson_cpu,numpy_cpu_common}/`;
   check with `python tools/maint_tools/vendor_check.py repro cpu`.
5. Before asking for a merge, push one commit whose message contains
   `[wheel build]` and get the `binary` gate, the QEMU smoke and the Pyodide
   build green; the source checks do not see a wheel's instructions.

Full guide: `docs/source/devel/guide_cpu_dispatch.rst`.
