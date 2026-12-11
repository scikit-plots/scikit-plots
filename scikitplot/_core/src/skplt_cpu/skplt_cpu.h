/*
 * skplt_cpu.h -- NumPy's CPU checks for every scikit-plots native extension.
 *
 * Authors: The scikit-plots developers
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * User notes
 * ----------
 * Every native extension calls skplt_cpu_module_init() when it is imported,
 * as NumPy's _multiarray_umath calls npy_cpu_init():
 *
 * - a CPU without the build's baseline (a `-Dcpu-baseline=native` build
 *   copied to an older machine, a Docker image built elsewhere) gets
 *   NumPy's RuntimeError naming the missing features, instead of a SIGILL
 *   that kills the interpreter;
 * - NPY_ENABLE_CPU_FEATURES / NPY_DISABLE_CPU_FEATURES apply as in NumPy;
 * - the module carries NumPy's report: __cpu_baseline__, __cpu_dispatch__,
 *   __cpu_features__ and __cpu_targets_info__ (filled by the kernels the
 *   module dispatches, if any; see annoy_kernels.c).
 *
 * Developer notes
 * ---------------
 * Link `npy_cpu_lib` and add `npy_cpu_inc` (scikitplot/_core/meson.build).
 * C/C++: call skplt_cpu_module_init(module) right after the module object
 * exists; on -1 a Python exception is set. Cython:
 *
 *     cdef extern from "skplt_cpu.h":
 *         int skplt_cpu_module_init(object module) except -1
 *     skplt_cpu_module_init(sys.modules[__name__])
 *
 * Detection runs once per extension module (each links its own copy, as a
 * static library with hidden symbols). Code that runs before the call
 * (the module's own init) is compiled for the baseline too; NumPy has the
 * same order and the same limit.
 */
#ifndef SKPLT_CPU_H_
#define SKPLT_CPU_H_

#include <Python.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Detect the CPU and validate the baseline, once. 0, or -1 with an error. */
int skplt_cpu_init(void);

/* skplt_cpu_init(), then publish NumPy's __cpu_*__ attributes on `module`,
 * with an empty __cpu_targets_info__ of the module's own (safe with several
 * interpreters). 0, or -1 with an error. Call once per module object, with
 * the GIL (or the module's interpreter lock). */
int skplt_cpu_module_init(PyObject *module);

#ifdef __cplusplus
}
#endif

#endif /* SKPLT_CPU_H_ */
