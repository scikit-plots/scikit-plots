# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""bench_kernels.py without a build: harness text, result parsing, errors."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "bench_kernels.py"
SPEC = importlib.util.spec_from_file_location("bench_kernels", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class HarnessTests(unittest.TestCase):
    def test_declares_and_times_each_target_kernel(self):
        src = MODULE.harness_source(["X86_V4", "baseline"], [16, 100], 1000, 3)
        for kernel in MODULE.KERNELS:
            self.assertIn(f"float annoy_simd_{kernel}_f32_X86_V4(", src)
            self.assertIn(f"float annoy_simd_{kernel}_f32(", src)
            self.assertIn(f'time_fn("{kernel}", "pointer.baseline"', src)
        self.assertIn("const int sizes[] = {16, 100};", src)
        self.assertIn('__builtin_cpu_supports("x86-64-v4")', src)
        self.assertNotIn("annoylib.h", src)

    def test_references_are_timed_from_their_own_objects(self):
        src = MODULE.harness_source(["baseline"], [8], 1000, 1, ["native", "portable"])
        self.assertNotIn("annoylib.h", src)  # the harness stays C
        for name in ("native", "portable"):
            for kernel in MODULE.KERNELS:
                self.assertIn(f"float ref_{name}_{kernel}(const float *, const float *, int);", src)
                self.assertIn(f'time_fn("{kernel}", "{name}", ref_{name}_{kernel}', src)

    def test_reference_source_wraps_annoylibs_kernels(self):
        src = MODULE.reference_source("portable")
        self.assertIn('#include "annoylib.h"', src)
        self.assertIn('extern "C" {', src)
        self.assertIn("float ref_portable_sqeuclidean(", src)
        self.assertIn("Annoy::euclidean_distance<float>", src)
        self.assertEqual(MODULE.REFERENCES["portable"], ())
        self.assertEqual(MODULE.REFERENCES["native"], ("-march=native",))
        with self.assertRaisesRegex(MODULE.BenchError, "unknown reference"):
            MODULE.reference_source("fastest")


class ParseTests(unittest.TestCase):
    def test_results_and_noise_lines(self):
        text = "noise\nRESULT dot X86_V4 128 156250 5.1000 1.25\nRESULT dot native 128 10 0 2\n"
        rows = MODULE.parse_results(text)
        self.assertEqual(rows[0], {"kernel": "dot", "variant": "X86_V4", "f": 128, "calls": 156250,
                                   "ns": 5.1, "gflops": round(256 / 5.1, 3), "value": 1.25})
        self.assertIsNone(rows[1]["gflops"])
        self.assertEqual(len(rows), 2)


class ErrorTests(unittest.TestCase):
    def test_missing_or_unknown_libraries(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(MODULE.BenchError):
                MODULE.kernel_libraries(Path(tmp))
            folder = Path(tmp) / MODULE.KERNEL_DIR
            folder.mkdir(parents=True)
            (folder / "libannoy_kernels.dispatch.h_baseline.a").write_bytes(b"")
            (folder / "libannoy_kernels.dispatch.h_X86_V3.a").write_bytes(b"")
            self.assertEqual(list(MODULE.kernel_libraries(Path(tmp))), ["X86_V3", "baseline"])
            (folder / "libannoy_kernels.dispatch.h_RVV.a").write_bytes(b"")
            with self.assertRaisesRegex(MODULE.BenchError, "RVV"):
                MODULE.kernel_libraries(Path(tmp))

    def test_main_exit_status_two(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(MODULE.main(["--build-dir", "/nonexistent/build"]), 2)
            self.assertEqual(MODULE.main(["--build-dir", "/x", "--sizes", "0"]), 2)
            # Both spellings reach run() and fail on the missing build, not on parsing.
            self.assertEqual(MODULE.main(["--build-dir", "/x", "--reference", "portable",
                                          "--native-reference"]), 2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            MODULE.main(["--build-dir", "/x", "--reference", "fastest"])
        self.assertIn("error:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
