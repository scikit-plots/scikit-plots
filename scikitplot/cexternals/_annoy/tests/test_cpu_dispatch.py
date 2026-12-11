# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
NumPy-style run-time CPU dispatch of Annoy's float32 distance kernels.

The Meson build compiles ``src/annoy_kernels.dispatch.c`` once for the CPU
baseline and once per dispatch target, and the module picks the best at
import (NumPy's dispatcher). These tests check that the report is NumPy's,
that every kernel the build carries computes the same distances (to float32
rounding) on every vector length, tails included, and that NumPy's
environment variables pin the choice, in a subprocess each.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from scikitplot.cexternals._annoy import annoylib as A

DISPATCH = getattr(A, "SIMD_BACKEND", None) == "dispatch"
needs_dispatch = pytest.mark.skipif(not DISPATCH, reason="kernels fixed at compile time in this build")
#: Pyodide/JupyterLite (emscripten) and WASI run one process: no subprocess.
needs_subprocess = pytest.mark.skipif(
    sys.platform in ("emscripten", "wasi"), reason="no subprocess on this platform"
)
KERNELS = ("dot", "euclidean", "manhattan")
#: The metric whose distance each kernel computes. Annoy's "dot" metric
#: reports a transformed distance (an extra dimension), so the dot kernel is
#: checked through "angular": 2 - 2 x.y / (|x| |y|), every term a dot.
METRICS = ("angular", "euclidean", "manhattan")
#: Lengths around every vector width (4, 8, 16 lanes) and their tails.
LENGTHS = (1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 129)


def _targets(available):
    """Split NumPy's ``available`` string into targets.

    The baseline is one group that can hold several features, such as
    ``baseline(X86_V2 X86_V3)`` when the compiler's default is above the
    requested minimum, so it is kept whole instead of split on spaces.
    """
    return re.findall(r"baseline\([^)]*\)|\S+", available)

_CHILD = textwrap.dedent(
    """
    import json, sys
    import numpy as np
    from scikitplot.cexternals._annoy import annoylib as A
    rng = np.random.default_rng(3)
    out = {"info": A.__cpu_targets_info__, "distances": {}}
    for f in json.loads(sys.argv[1]):
        x, y = rng.standard_normal((2, f)).astype(np.float32)
        row = {}
        for metric in ("angular", "euclidean", "manhattan"):
            idx = A.Annoy(f, metric)
            idx.add_item(0, x.tolist())
            idx.add_item(1, y.tolist())
            row[metric] = idx.get_distance(0, 1)
        out["distances"][str(f)] = row
    print(json.dumps(out))
    """
)


def _run(env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NPY_") or "CPU_FEATURES" not in k}
    env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, json.dumps(LENGTHS)],
        capture_output=True, text=True, env=env, timeout=300, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _reference(f):
    rng = np.random.default_rng(3)
    for g in LENGTHS:
        x, y = rng.standard_normal((2, g)).astype(np.float32)
        if g == f:
            x64, y64 = x.astype(np.float64), y.astype(np.float64)
            cos = float(x64 @ y64) / float(np.sqrt((x64 @ x64) * (y64 @ y64)))
            return {
                "angular": float(np.sqrt(max(2.0 - 2.0 * cos, 0.0))),
                "euclidean": float(np.sqrt(((x64 - y64) ** 2).sum())),
                "manhattan": float(np.abs(x64 - y64).sum()),
            }
    raise AssertionError(f)


def _check_distances(result):
    for f in LENGTHS:
        got, want = result["distances"][str(f)], _reference(f)
        for metric in METRICS:
            # float32 accumulation over f terms: a few ulps per term at most.
            tol = 4 * np.finfo(np.float32).eps * max(f, 1) * max(1.0, abs(want[metric]))
            assert abs(got[metric] - want[metric]) <= tol, (f, metric, got[metric], want[metric])


@pytest.mark.parametrize(
    ("available", "expected"),
    [
        ("baseline(X86_V2)", ["baseline(X86_V2)"]),
        ("X86_V4 X86_V3 baseline(X86_V2)", ["X86_V4", "X86_V3", "baseline(X86_V2)"]),
        ("X86_V4 baseline(X86_V2 X86_V3)", ["X86_V4", "baseline(X86_V2 X86_V3)"]),
        ("ASIMDHP baseline(NEON NEON_FP16 NEON_VFPV4 ASIMD)", ["ASIMDHP", "baseline(NEON NEON_FP16 NEON_VFPV4 ASIMD)"]),
        ("baseline()", ["baseline()"]),
    ],
)
def test_targets_keep_a_multi_feature_baseline_whole(available, expected):
    assert _targets(available) == expected


def test_the_backend_is_reported():
    assert A.SIMD_BACKEND in ("dispatch", "avx512", "avx", "lanes", "scalar")


def test_distances_in_process_on_any_platform():
    """The kernels this process picked (any build, WASM included), no subprocess."""
    rng = np.random.default_rng(3)
    for f in LENGTHS:
        x, y = rng.standard_normal((2, f)).astype(np.float32)
        x64, y64 = x.astype(np.float64), y.astype(np.float64)
        cos = float(x64 @ y64) / float(np.sqrt((x64 @ x64) * (y64 @ y64)))
        want = {
            "angular": float(np.sqrt(max(2.0 - 2.0 * cos, 0.0))),
            "euclidean": float(np.sqrt(((x64 - y64) ** 2).sum())),
            "manhattan": float(np.abs(x64 - y64).sum()),
        }
        for metric in METRICS:
            idx = A.Annoy(f, metric)
            idx.add_item(0, x.tolist())
            idx.add_item(1, y.tolist())
            got = idx.get_distance(0, 1)
            tol = 4 * np.finfo(np.float32).eps * max(f, 1) * max(1.0, abs(want[metric]))
            assert abs(got - want[metric]) <= tol, (f, metric, got, want[metric])


@needs_dispatch
def test_numpys_report_is_published():
    assert isinstance(A.__cpu_baseline__, list)
    assert isinstance(A.__cpu_dispatch__, list)
    assert isinstance(A.__cpu_features__, dict)
    for name in KERNELS:
        entry = A.__cpu_targets_info__[name]["f32"]
        available = _targets(entry["available"])
        assert available[-1].startswith("baseline("), entry
        assert sum(t.startswith("baseline(") for t in available) == 1, entry
        current = entry["current"]
        assert current in available or current == available[-1], entry
        if not current.startswith("baseline("):
            assert A.__cpu_features__[current], (current, A.__cpu_features__)


@needs_dispatch
@needs_subprocess
def test_the_chosen_kernels_compute_annoys_distances():
    _check_distances(_run({}))


@needs_dispatch
@needs_subprocess
def test_every_target_this_cpu_runs_computes_the_same_distances():
    """Each available target, pinned in turn with NumPy's variable."""
    available = _targets(A.__cpu_targets_info__["dot"]["f32"]["available"])
    # Highest interest first, as multi_targets() orders them.
    targets = [t for t in available if not t.startswith("baseline(") and A.__cpu_features__.get(t)]
    seen = []
    for k, target in enumerate(targets + ["baseline"]):
        higher = targets[:k]
        result = _run({"NPY_DISABLE_CPU_FEATURES": " ".join(higher)} if higher else {})
        current = result["info"]["dot"]["f32"]["current"]
        if target == "baseline":
            assert current.startswith("baseline("), current
        else:
            assert current == target, (target, current)
        _check_distances(result)
        seen.append(current)
    assert len(set(seen)) == len(seen)
