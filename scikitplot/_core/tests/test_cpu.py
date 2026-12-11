# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
NumPy's CPU check and report: the package module, every compiled module,
and :func:`scikitplot.show_runtime`.
"""

from __future__ import annotations

import importlib
import importlib.machinery
from pathlib import Path

import pytest

import scikitplot
from scikitplot._core import _cpu
from scikitplot.utils._show_runtime import DISPATCHING_MODULES, show_runtime

#: Compiled modules that run skplt_cpu_module_init() themselves.
CHECKED = (
    "scikitplot._core._cpu",
    "scikitplot.annoy._annoy.annoylib",
    "scikitplot.cexperimental._cy_cexperimental",
    "scikitplot.cexperimental._py_cexperimental",
    "scikitplot.cexternals._annoy.annoylib",
    "scikitplot.cexternals._editdistance.bycython",
    "scikitplot.memmap._memmap.mem_map",
    "scikitplot.nc._linalg._linalg",
    "scikitplot.nc._nc",
    "scikitplot.nc._version.__version",
    "scikitplot.nc._version._version",
    "scikitplot.random._kiss.kiss_random",
)
#: Vendored copies left as their upstream wrote them; `import scikitplot`
#: runs the package-level check (scikitplot._core._cpu) before them.
EXEMPT = (
    "scikitplot._lib._ccallback_c",
    "scikitplot._lib._test_ccallback",
    "scikitplot._lib._test_deprecation_call",
    "scikitplot._lib._test_deprecation_def",
    "scikitplot.cexternals._astropy.stats._fast_sigma_clip",
    "scikitplot.cexternals._astropy.stats._stats",
)


def _installed_extensions():
    """Dotted names of the extension files on disk (none in an editable install)."""
    root = Path(scikitplot.__file__).parent
    suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    names = []
    for path in root.rglob("*"):
        if path.is_file() and path.name.endswith(suffixes):
            rel = path.relative_to(root.parent)
            names.append(".".join((*rel.parts[:-1], path.name.split(".", 1)[0])))
    return sorted(names)


def test_the_package_module_reports_numpys_way():
    assert isinstance(_cpu.__cpu_baseline__, list)
    assert isinstance(_cpu.__cpu_dispatch__, list)
    assert isinstance(_cpu.__cpu_features__, dict)
    # The import succeeded, so this CPU has every baseline feature.
    assert all(_cpu.__cpu_features__[name] for name in _cpu.__cpu_baseline__)
    assert not set(_cpu.__cpu_baseline__) & set(_cpu.__cpu_dispatch__)


@pytest.mark.parametrize("name", CHECKED)
def test_each_compiled_module_runs_the_check(name):
    module = importlib.import_module(name)
    assert module.__cpu_baseline__ == _cpu.__cpu_baseline__
    assert module.__cpu_dispatch__ == _cpu.__cpu_dispatch__
    assert isinstance(module.__cpu_targets_info__, dict)


def test_no_compiled_module_is_unaccounted_for():
    found = _installed_extensions()
    if not found:
        pytest.skip("editable install: extension files live in the build tree")
    unknown = sorted(set(found) - set(CHECKED) - set(EXEMPT))
    assert not unknown, f"add the CPU check (skplt_cpu_module_init) or an exemption: {unknown}"


def test_show_runtime_dict():
    info = show_runtime(mode="dict")
    assert sorted(info) == ["baseline", "environment", "found", "kernels", "not_found"]
    assert info["baseline"] == _cpu.__cpu_baseline__
    assert sorted(info["found"] + info["not_found"]) == sorted(_cpu.__cpu_dispatch__)
    assert sorted(info["kernels"]) == sorted(DISPATCHING_MODULES)
    assert sorted(info["environment"]) == ["NPY_DISABLE_CPU_FEATURES", "NPY_ENABLE_CPU_FEATURES"]


def test_show_runtime_stdout_and_cpu_only(capsys):
    assert show_runtime(modules=()) is None
    out = capsys.readouterr().out
    assert out.startswith("CPU baseline (required):")
    assert show_runtime(mode="dict", modules=())["kernels"] == {}


def test_show_runtime_refuses_an_unknown_mode():
    with pytest.raises(ValueError, match="mode must be one of"):
        show_runtime(mode="yaml")


def test_show_runtime_is_public():
    assert scikitplot.show_runtime is show_runtime
