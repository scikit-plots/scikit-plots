/*
 * annoy_kernels.h -- Annoy's float32 distance kernels, dispatched at run time.
 *
 * Authors: The scikit-plots developers
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * User notes
 * ----------
 * A wheel is compiled for the CPU baseline (meson_cpu -Dcpu-baseline=min:
 * x86-64-v2 on x86_64) and, like NumPy, also for every dispatch target the
 * compiler supports (-Dcpu-dispatch=max: X86_V3, X86_V4 on x86_64; VSX3,
 * VSX4 on ppc64le; VX, VXE, VXE2 on s390x). At import the module picks the
 * best kernel the running CPU supports. NumPy's environment variables apply:
 *
 *   NPY_DISABLE_CPU_FEATURES="X86_V4"   use at most the X86_V3 kernels
 *   NPY_ENABLE_CPU_FEATURES="X86_V3"    allow nothing above X86_V3
 *
 * The chosen kernel is reported in the module attribute
 * `__cpu_targets_info__` (NumPy's format), next to `__cpu_baseline__`,
 * `__cpu_dispatch__` and `__cpu_features__`.
 *
 * Developer notes
 * ---------------
 * - annoy_kernels.dispatch.c holds the kernels, written once with NumPy's
 *   universal intrinsics (npyv_*), and is compiled once per target by
 *   mod_features.multi_targets() in cexternals/_annoy/meson.build.
 * - annoy_kernels.c (baseline only) resolves them with NPY_CPU_DISPATCH_CALL
 *   after npy_cpu_init(); until then, and in any build without the dispatch
 *   machinery, the baseline kernels run.
 * - Summation order, fixed per target: four vector accumulators over
 *   blocks of four register widths (a single accumulator waits on each
 *   multiply-add's latency: 1.4-2x slower at 512-1024 floats), combined as
 *   (a0 + a1) + (a2 + a3); the remaining full vectors; one horizontal sum;
 *   the tail in scalar order. The register width depends on the target, so
 *   results may differ between CPUs in the last bits, as with NumPy's own
 *   reductions. For bit-identical results across machines, pin the target
 *   with NPY_DISABLE_CPU_FEATURES. Timings:
 *   maintenances/cexternals/_annoy/_maintenance/tools/bench_kernels.py.
 * - C, not C++: a dispatch source must not emit weak (inline/template)
 *   symbols, or the linker may give the baseline code a copy compiled for
 *   a higher target (see TargetsObject.static_lib_method).
 */
#ifndef SKPLT_ANNOY_KERNELS_H_
#define SKPLT_ANNOY_KERNELS_H_

#ifdef __cplusplus
extern "C" {
#endif

/* Detect the CPU and resolve the kernels. Returns 0, or -1 with a Python
 * exception set (the CPU lacks the build's baseline, or a bad
 * NPY_*_CPU_FEATURES value). Idempotent; call with the GIL held. */
int skplt_annoy_kernels_init(void);

/* Record the chosen target of each kernel into the module's
 * `__cpu_targets_info__` (NumPy's format) and add `__cpu_baseline__`,
 * `__cpu_dispatch__` and `__cpu_features__`. Returns 0, or -1 with a Python
 * exception set. Call once per module, after skplt_annoy_kernels_init(). */
int skplt_annoy_kernels_report(void *module);

/* The resolved kernels: one indirect call per distance, as in NumPy's
 * ufunc loops. They point at the baseline kernels until init has run, so
 * a call is always valid. Read-only for callers. */
typedef float (*skplt_annoy_kernel_f32)(const float *x, const float *y, int n);
/* sum(x[i] * y[i]) for i < n. */
extern skplt_annoy_kernel_f32 skplt_annoy_dot_f32;
/* sum((x[i] - y[i])^2): the squared Euclidean distance. */
extern skplt_annoy_kernel_f32 skplt_annoy_sqeuclidean_f32;
/* sum(|x[i] - y[i]|). */
extern skplt_annoy_kernel_f32 skplt_annoy_manhattan_f32;

#ifdef __cplusplus
}
#endif

#endif /* SKPLT_ANNOY_KERNELS_H_ */
