/*
 * annoy_kernels.dispatch.c -- one source, compiled once per CPU target.
 *
 * Authors: The scikit-plots developers
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * mod_features.multi_targets() (cexternals/_annoy/meson.build) compiles this
 * file for the baseline and for each enabled dispatch target, with that
 * target's flags and NPY_HAVE_* definitions. NPY_CPU_DISPATCH_CURFX(name)
 * appends the target (name_X86_V3, name_X86_V4, ...); the baseline build
 * keeps the plain name. NumPy's universal intrinsics (simd/simd.h) map npyv_*
 * to SSE, AVX2, AVX-512, NEON, VSX, VX or LSX, so one body serves every
 * architecture; NPY_SIMD == 0 (no vector unit) leaves the scalar loop.
 *
 * Only static inline helpers (npyv_*) and the exported kernels live here:
 * see annoy_kernels.h for why no weak symbol may be emitted.
 */
#include <math.h>  /* fabsf: the same tail as Annoy's scalar kernel */

#include "simd/simd.h"

#if NPY_SIMD && NPY_SIMD_F32
    #define SKPLT_ANNOY_VSTEP npyv_nlanes_f32
    /*
     * Four independent accumulators: one accumulator makes each vector
     * multiply-add wait for the previous one (a 4-cycle latency chain), so a
     * long vector runs at a quarter of the unit's throughput. Measured with
     * maintenances/cexternals/_annoy/_maintenance/tools/bench_kernels.py.
     * The order is fixed (a0..a3 combined as (a0 + a1) + (a2 + a3), the
     * leftover full vectors added to that, one horizontal sum, then the
     * scalar tail), so a target always returns the same bits for the same
     * input.
     */
    #define SKPLT_ANNOY_VBLOCK (4 * SKPLT_ANNOY_VSTEP)
#endif

/* One vector step of each kernel: acc + term(x[i..], y[i..]). */
#define SKPLT_DOT_STEP(acc, i) \
    npyv_muladd_f32(npyv_load_f32(x + (i)), npyv_load_f32(y + (i)), (acc))
#define SKPLT_SQE_STEP(acc, i) \
    skplt_sqe_step((acc), npyv_sub_f32(npyv_load_f32(x + (i)), npyv_load_f32(y + (i))))
#define SKPLT_MAN_STEP(acc, i) \
    npyv_add_f32((acc), npyv_abs_f32(npyv_sub_f32(npyv_load_f32(x + (i)), npyv_load_f32(y + (i)))))

#ifdef SKPLT_ANNOY_VSTEP
NPY_FINLINE npyv_f32
skplt_sqe_step(npyv_f32 acc, npyv_f32 diff)
{
    return npyv_muladd_f32(diff, diff, acc);
}

/* Sum one kernel's terms over the full vectors of x and y; `done` gets the
 * number of elements covered (a multiple of the vector width). Short
 * vectors (under four widths) take the single-accumulator path only, so
 * they pay nothing for the unrolled one. */
#define SKPLT_VECTOR_SUM(STEP, n, done, out)                                  \
    do {                                                                       \
        int i_ = 0;                                                            \
        npyv_f32 a0 = npyv_zero_f32();                                         \
        if ((n) >= SKPLT_ANNOY_VBLOCK) {                                       \
            npyv_f32 a1 = a0, a2 = a0, a3 = a0;                                \
            for (; i_ + SKPLT_ANNOY_VBLOCK <= (n); i_ += SKPLT_ANNOY_VBLOCK) { \
                a0 = STEP(a0, i_);                                             \
                a1 = STEP(a1, i_ + SKPLT_ANNOY_VSTEP);                         \
                a2 = STEP(a2, i_ + 2 * SKPLT_ANNOY_VSTEP);                     \
                a3 = STEP(a3, i_ + 3 * SKPLT_ANNOY_VSTEP);                     \
            }                                                                  \
            a0 = npyv_add_f32(npyv_add_f32(a0, a1), npyv_add_f32(a2, a3));     \
        }                                                                      \
        for (; i_ + SKPLT_ANNOY_VSTEP <= (n); i_ += SKPLT_ANNOY_VSTEP) {       \
            a0 = STEP(a0, i_);                                                 \
        }                                                                      \
        (out) = npyv_sum_f32(a0);                                              \
        (done) = i_;                                                           \
    } while (0)
#endif

float
NPY_CPU_DISPATCH_CURFX(annoy_simd_dot_f32)(const float *x, const float *y, int n)
{
    float result = 0.0f;
    int i = 0;
#ifdef SKPLT_ANNOY_VSTEP
    if (n >= SKPLT_ANNOY_VSTEP) {
        SKPLT_VECTOR_SUM(SKPLT_DOT_STEP, n, i, result);
    }
#endif
    for (; i < n; ++i) {
        result += x[i] * y[i];
    }
    return result;
}

float
NPY_CPU_DISPATCH_CURFX(annoy_simd_sqeuclidean_f32)(const float *x, const float *y, int n)
{
    /* Differences, not dot products: avoids the cancellation of Annoy #314. */
    float result = 0.0f;
    int i = 0;
#ifdef SKPLT_ANNOY_VSTEP
    if (n >= SKPLT_ANNOY_VSTEP) {
        SKPLT_VECTOR_SUM(SKPLT_SQE_STEP, n, i, result);
    }
#endif
    for (; i < n; ++i) {
        const float diff = x[i] - y[i];
        result += diff * diff;
    }
    return result;
}

float
NPY_CPU_DISPATCH_CURFX(annoy_simd_manhattan_f32)(const float *x, const float *y, int n)
{
    float result = 0.0f;
    int i = 0;
#ifdef SKPLT_ANNOY_VSTEP
    if (n >= SKPLT_ANNOY_VSTEP) {
        SKPLT_VECTOR_SUM(SKPLT_MAN_STEP, n, i, result);
    }
#endif
    for (; i < n; ++i) {
        result += fabsf(x[i] - y[i]);
    }
    return result;
}
