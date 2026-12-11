#!/usr/bin/env python3
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Time Annoy's float32 distance kernels, per CPU target, in C.

Why
---
End-to-end Annoy timings (build, query) are dominated by tree traversal and
Python, so they cannot show what the per-target kernels change. This helper
times the kernels themselves: it compiles a small C harness against the
static libraries that ``mod_features.multi_targets()`` leaves in a Meson
build directory (one per target: baseline, X86_V3, X86_V4, ...), calls each
kernel directly and through the function pointer the module uses at run
time, and optionally against annoylib.h's own compile-time kernels built
with ``-march=native`` (the build before run-time dispatch).

Usage
-----
::

    python bench_kernels.py --build-dir BUILD [--sizes 16,64,128,512,1024]
                            [--native-reference] [--json]

Exit status: 0 with a report, 2 when it cannot run (no build directory, no
kernel library, no C compiler, the harness failed).

Notes
-----
User notes: x86-64 hosts (the targets are X86_V3, X86_V4 and the
AVX-512 groups; GCC 12 or newer for ``__builtin_cpu_supports``). ``ns`` is
the best of ``--repeat`` timings of ``calls`` calls,
divided by ``calls``; ``gflops`` counts two operations per element (a
multiply and an add, or a subtract and an add). Only targets this CPU runs
are timed; the others are listed as skipped.

Developer notes: a stand-alone script of this maintenance area (Rule 173):
standard library only, nothing of scikit-plots is imported, the harness is
generated text (``harness_source``) so it is tested without a build, and the
output of the harness is one ``RESULT`` line per measurement
(``parse_results``).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

KERNELS = ("dot", "sqeuclidean", "manhattan")
#: The multi_targets() suffix of each library, in the order NumPy dispatches.
TARGET_ORDER = ("AVX512_SPR", "AVX512_ICL", "X86_V4", "X86_V3", "baseline")
#: The CPU feature (from GCC's __builtin_cpu_supports) each target needs.
TARGET_CHECK = {
    "AVX512_SPR": '__builtin_cpu_supports("avx512fp16")',
    "AVX512_ICL": '__builtin_cpu_supports("avx512vbmi2")',
    "X86_V4": '__builtin_cpu_supports("x86-64-v4")',
    "X86_V3": '__builtin_cpu_supports("x86-64-v3")',
    "baseline": "1",
}
KERNEL_DIR = Path("scikitplot/cexternals/_annoy")
_LIB = re.compile(r"^libannoy_kernels\.dispatch\.h_(\w+)\.a$")
_RESULT = re.compile(
    r"^RESULT (?P<kernel>\w+) (?P<variant>[\w.]+) (?P<f>\d+) (?P<calls>\d+) (?P<ns>[0-9.]+) (?P<check>\S+)$"
)


class BenchError(Exception):
    """The benchmark could not run (exit status 2)."""


def repo_root() -> Path:
    """The repository root above this file (has ``scikitplot/`` and ``maintenances/``)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "scikitplot").is_dir() and (parent / "maintenances").is_dir():
            return parent
    raise BenchError("repository root not found above " + str(Path(__file__).resolve()))


def kernel_libraries(build_dir: Path) -> dict:
    """
    Find the per-target kernel libraries in a Meson build directory.

    Parameters
    ----------
    build_dir : pathlib.Path
        A configured and built Meson build directory of scikit-plots.

    Returns
    -------
    dict
        ``{target: path}``, in :data:`TARGET_ORDER`.

    Raises
    ------
    BenchError
        No kernel library was found.
    """
    folder = build_dir / KERNEL_DIR
    found = {}
    if folder.is_dir():
        for path in folder.iterdir():
            match = _LIB.match(path.name)
            if match:
                found[match.group(1)] = path
    if not found:
        raise BenchError(f"no libannoy_kernels.dispatch.h_*.a under {folder} (build it first)")
    unknown = sorted(set(found) - set(TARGET_ORDER))
    if unknown:
        raise BenchError(f"targets this helper does not know: {unknown}")
    return {t: found[t] for t in TARGET_ORDER if t in found}


def harness_source(targets, sizes, min_elements: int, repeat: int, native: bool) -> str:
    """
    Return the C (or, with ``native``, C++) source of the timing harness.

    Parameters
    ----------
    targets : sequence of str
        Targets to time, from :data:`TARGET_ORDER`.
    sizes : sequence of int
        Vector lengths.
    min_elements : int
        Elements processed per timing, at least (sets the call count).
    repeat : int
        Timings per measurement; the best is reported.
    native : bool
        Also time annoylib.h's compile-time kernels (C++ source then).

    Returns
    -------
    str
    """
    lines = [
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <time.h>",
    ]
    if native:
        lines.append('#include "annoylib.h"')
        lines.append('extern "C" {')
    for target in targets:
        suffix = "" if target == "baseline" else "_" + target
        for kernel in KERNELS:
            lines.append(f"float annoy_simd_{kernel}_f32{suffix}(const float *, const float *, int);")
    if native:
        lines.append("}")
    lines += [
        "typedef float (*kernel_fn)(const float *, const float *, int);",
        "static double now_ns(void) {",
        "    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);",
        "    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;",
        "}",
        "static volatile float sink;",
        "static void time_fn(const char *kernel, const char *variant, kernel_fn fn,",
        "                    const float *x, const float *y, int f, long calls) {",
        "    double best = 1e300; float acc = 0.0f;",
        f"    for (int r = 0; r < {int(repeat)}; ++r) {{",
        "        double t0 = now_ns();",
        "        for (long i = 0; i < calls; ++i) acc += fn(x, y, f);",
        "        double dt = now_ns() - t0; if (dt < best) best = dt;",
        "    }",
        "    sink = acc;",
        '    printf("RESULT %s %s %d %ld %.4f %.6g\\n", kernel, variant, f, calls, best / (double)calls, (double)fn(x, y, f));',
        "}",
    ]
    if native:
        for kernel, name in (("dot", "dot"), ("sqeuclidean", "euclidean_distance"),
                             ("manhattan", "manhattan_distance")):
            lines.append(
                f"static float native_{kernel}(const float *x, const float *y, int f) "
                f"{{ return Annoy::{name}<float>(x, y, f); }}"
            )
    lines += [
        "int main(void) {",
        f"    const int sizes[] = {{{', '.join(str(int(s)) for s in sizes)}}};",
        f"    for (unsigned k = 0; k < {len(sizes)}; ++k) {{",
        "        int f = sizes[k];",
        "        float *x = (float *)malloc(sizeof(float) * (size_t)f);",
        "        float *y = (float *)malloc(sizeof(float) * (size_t)f);",
        "        unsigned s = 12345u;",
        "        for (int i = 0; i < f; ++i) {",
        "            s = s * 1664525u + 1013904223u; x[i] = (float)(s >> 8) / 16777216.0f - 0.5f;",
        "            s = s * 1664525u + 1013904223u; y[i] = (float)(s >> 8) / 16777216.0f - 0.5f;",
        "        }",
        f"        long calls = {int(min_elements)}L / f; if (calls < 1000) calls = 1000;",
    ]
    for target in targets:
        suffix = "" if target == "baseline" else "_" + target
        lines.append(f"        if ({TARGET_CHECK[target]}) {{")
        for kernel in KERNELS:
            lines.append(
                f'            time_fn("{kernel}", "{target}", annoy_simd_{kernel}_f32{suffix}, x, y, f, calls);'
            )
        lines.append("        }")
    if targets:
        # The production path: one indirect call through a pointer that the
        # compiler cannot see through (volatile), as annoylib.h makes it.
        for kernel in KERNELS:
            lines.append(
                f"        {{ kernel_fn volatile p = annoy_simd_{kernel}_f32; "
                f'time_fn("{kernel}", "pointer.baseline", p, x, y, f, calls); }}'
            )
    if native:
        for kernel in KERNELS:
            lines.append(f'        time_fn("{kernel}", "native", native_{kernel}, x, y, f, calls);')
    lines += [
        "        free(x); free(y);",
        "    }",
        "    return 0;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def parse_results(text: str) -> list:
    """
    Parse the harness output into measurements.

    Parameters
    ----------
    text : str
        Standard output of the harness.

    Returns
    -------
    list of dict
        ``kernel``, ``variant``, ``f``, ``calls``, ``ns`` and ``gflops``.
    """
    rows = []
    for line in text.splitlines():
        match = _RESULT.match(line.strip())
        if not match:
            continue
        f, ns = int(match["f"]), float(match["ns"])
        rows.append({
            "kernel": match["kernel"], "variant": match["variant"], "f": f,
            "calls": int(match["calls"]), "ns": round(ns, 3),
            "gflops": round(2.0 * f / ns, 3) if ns > 0 else None,
            "value": float(match["check"]),
        })
    return rows


def run(build_dir: Path, sizes, min_elements: int, repeat: int, native: bool) -> dict:
    """Build and run the harness; return the report."""
    libraries = kernel_libraries(build_dir)
    compiler = shutil.which("g++" if native else "cc") or shutil.which("gcc")
    if compiler is None:
        raise BenchError("no C compiler (cc/gcc/g++) on PATH")
    src_dir = repo_root() / "scikitplot/cexternals/_annoy/src"
    with tempfile.TemporaryDirectory(prefix="annoy_bench_") as tmp:
        source = Path(tmp) / ("bench.cpp" if native else "bench.c")
        source.write_text(harness_source(list(libraries), sizes, min_elements, repeat, native))
        exe = Path(tmp) / "bench"
        cmd = [compiler, "-O2", str(source), "-o", str(exe), *map(str, libraries.values())]
        if native:
            cmd[1:1] = ["-std=c++17", "-march=native", "-I", str(src_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise BenchError(f"harness did not compile: {proc.stderr.strip()[-800:]}")
        proc = subprocess.run([str(exe)], capture_output=True, text=True, check=False, timeout=900)
        if proc.returncode != 0:
            raise BenchError(f"harness failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}")
    rows = parse_results(proc.stdout)
    timed = {row["variant"] for row in rows}
    return {
        "build_dir": str(build_dir), "compiler": compiler, "sizes": list(sizes),
        "targets": list(libraries),
        "skipped": [t for t in libraries if t not in timed],
        "results": rows,
    }


def _table(report: dict) -> str:
    variants = []
    for row in report["results"]:
        if row["variant"] not in variants:
            variants.append(row["variant"])
    out = [f"{'kernel':<12}{'f':>6}  " + "".join(f"{v:>18}" for v in variants)]
    keyed = {(r["kernel"], r["f"], r["variant"]): r for r in report["results"]}
    for kernel in KERNELS:
        for f in report["sizes"]:
            cells = []
            for v in variants:
                r = keyed.get((kernel, f, v))
                cells.append(f"{r['ns']:>10.2f} ns/call" if r else f"{'-':>18}")
            out.append(f"{kernel:<12}{f:>6}  " + "".join(cells))
    if report["skipped"]:
        out.append("not run on this CPU: " + " ".join(report["skipped"]))
    return "\n".join(out)


def main(argv=None) -> int:
    """Command line; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--sizes", default="16,64,128,512,1024")
    parser.add_argument("--min-elements", type=int, default=20_000_000)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--native-reference", action="store_true",
                        help="also time annoylib.h's kernels built with -march=native")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
        if not sizes or min(sizes) < 1 or args.repeat < 1 or args.min_elements < 1:
            raise BenchError("sizes, --repeat and --min-elements must be positive")
        report = run(args.build_dir.resolve(), sizes, args.min_elements, args.repeat,
                     args.native_reference)
    except (BenchError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"bench_kernels.py: error: {exc}", file=sys.stderr)  # noqa: T201
        return 2
    print(json.dumps(report, indent=2) if args.json else _table(report))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
