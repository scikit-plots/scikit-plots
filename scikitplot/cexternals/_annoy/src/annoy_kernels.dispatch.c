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
#endif

float
NPY_CPU_DISPATCH_CURFX(annoy_simd_dot_f32)(const float *x, const float *y, int n)
{
    float result = 0.0f;
    int i = 0;
#ifdef SKPLT_ANNOY_VSTEP
    if (n >= SKPLT_ANNOY_VSTEP) {
        npyv_f32 acc = npyv_zero_f32();
        for (; i + SKPLT_ANNOY_VSTEP <= n; i += SKPLT_ANNOY_VSTEP) {
            acc = npyv_muladd_f32(npyv_load_f32(x + i), npyv_load_f32(y + i), acc);
        }
        result = npyv_sum_f32(acc);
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
        npyv_f32 acc = npyv_zero_f32();
        for (; i + SKPLT_ANNOY_VSTEP <= n; i += SKPLT_ANNOY_VSTEP) {
            const npyv_f32 diff = npyv_sub_f32(npyv_load_f32(x + i), npyv_load_f32(y + i));
            acc = npyv_muladd_f32(diff, diff, acc);
        }
        result = npyv_sum_f32(acc);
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
        npyv_f32 acc = npyv_zero_f32();
        for (; i + SKPLT_ANNOY_VSTEP <= n; i += SKPLT_ANNOY_VSTEP) {
            const npyv_f32 diff = npyv_sub_f32(npyv_load_f32(x + i), npyv_load_f32(y + i));
            acc = npyv_add_f32(acc, npyv_abs_f32(diff));
        }
        result = npyv_sum_f32(acc);
    }
#endif
    for (; i < n; ++i) {
        result += fabsf(x[i] - y[i]);
    }
    return result;
}
