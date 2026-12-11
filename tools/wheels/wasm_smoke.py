#!/usr/bin/env python3
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Smoke test of an installed scikit-plots wheel in one process (Pyodide/WASM).

Why
---
The Pyodide wheels (JupyterLite's Pyodide kernel) run in one process, with
no subprocess and no threads by default, on a CPU model with no SIMD
features. ``cibuildwheel``'s Pyodide test runs this file instead of a bare
``import scikitplot``, so every compiled module is imported there, not just
the package:

1. ``import scikitplot``: the package-level CPU check
   (``scikitplot._core._cpu``) imports first, as it does everywhere.
2. Every extension module under the package imports (each runs NumPy's CPU
   check and carries ``__cpu_baseline__``, unless exempt by name).
3. ``scikitplot.show_runtime(mode="dict")`` answers, and Annoy's float32
   distance kernels give the distances of a float64 reference.

Usage
-----
::

    python tools/wheels/wasm_smoke.py [--json]

Exit status 0 when every step passes, 1 otherwise. Runs anywhere (the same
checks hold natively); nothing here is WASM-specific except that nothing
needs a second process.

Notes
-----
Developer notes: keep this file free of subprocess, threads, sockets and
files outside a temporary directory: Pyodide has none of them, and
JupyterLite's xeus-python lane installs only pure-Python wheels, so this is
the one place the compiled WASM build is exercised.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.machinery
import json
import sys
from pathlib import Path
from typing import Any


def extension_modules(package_dir: Path) -> list:
    """Dotted names of the extension files under the package, sorted."""
    suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    names = []
    for path in package_dir.rglob("*"):
        if path.is_file() and path.name.endswith(suffixes):
            rel = path.relative_to(package_dir.parent)
            names.append(".".join((*rel.parts[:-1], path.name.split(".", 1)[0])))
    return sorted(names)


def _annoy_distances() -> list:
    """Problems with Annoy's kernels against a float64 reference (empty: fine)."""
    import numpy as np  # noqa: PLC0415

    from scikitplot.cexternals._annoy import annoylib  # noqa: PLC0415

    problems = []
    rng = np.random.default_rng(3)
    for f in (1, 3, 4, 7, 8, 9, 16, 17, 33, 100):
        x, y = rng.standard_normal((2, f)).astype(np.float32)
        x64, y64 = x.astype(np.float64), y.astype(np.float64)
        cos = float(x64 @ y64) / float(np.sqrt((x64 @ x64) * (y64 @ y64)))
        want = {
            "angular": float(np.sqrt(max(2.0 - 2.0 * cos, 0.0))),
            "euclidean": float(np.sqrt(((x64 - y64) ** 2).sum())),
            "manhattan": float(np.abs(x64 - y64).sum()),
        }
        for metric, value in want.items():
            index = annoylib.Annoy(f, metric)
            index.add_item(0, x.tolist())
            index.add_item(1, y.tolist())
            got = index.get_distance(0, 1)
            tol = 4 * float(np.finfo(np.float32).eps) * f * max(1.0, abs(value))
            if abs(got - value) > tol:
                problems.append(f"annoy {metric} f={f}: {got} != {value}")
    return problems


def run() -> dict:
    """Run every step; return the report (``ok`` and what failed)."""
    report: dict[str, Any] = {"platform": sys.platform, "failures": []}
    import scikitplot  # noqa: PLC0415
    from scikitplot._core import CPU_CHECK_EXEMPT  # noqa: PLC0415

    report["version"] = scikitplot.__version__
    package_dir = Path(scikitplot.__file__).parent
    modules = extension_modules(package_dir)
    report["extensions"] = len(modules)
    if not modules:
        report["failures"].append("no extension module found in the installed package")
    for name in modules:
        try:
            module = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001  (every failure is reported)
            report["failures"].append(f"import {name}: {type(exc).__name__}: {exc}")
            continue
        if name not in CPU_CHECK_EXEMPT and not hasattr(module, "__cpu_baseline__"):
            report["failures"].append(f"{name}: no CPU check (__cpu_baseline__)")
    try:
        runtime = scikitplot.show_runtime(mode="dict")
        report["runtime"] = runtime
    except Exception as exc:  # noqa: BLE001
        report["failures"].append(f"show_runtime: {type(exc).__name__}: {exc}")
    try:
        report["failures"].extend(_annoy_distances())
    except Exception as exc:  # noqa: BLE001
        report["failures"].append(f"annoy kernels: {type(exc).__name__}: {exc}")
    report["ok"] = not report["failures"]
    return report


def main(argv=None) -> int:
    """Command line; exit status 0 when every step passes."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    report = run()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))  # noqa: T201
    else:
        print(f"scikit-plots {report.get('version')} on {report['platform']}: "  # noqa: T201
              f"{report.get('extensions')} extensions")
        for failure in report["failures"]:
            print(f"FAIL {failure}")  # noqa: T201
        print("wasm_smoke=" + ("PASS" if report["ok"] else "FAIL"))  # noqa: T201
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
