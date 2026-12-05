"""
The plotting API imports without its optional dependencies.

Notes
-----
**User notes.** ``pip install scikit-plots`` (no extras) must run the README
quick start, ``scikitplot.metrics.plot_precision_recall``. Without seaborn,
``scikitplot.seaborn`` uses the seaborn copy bundled in
``scikitplot.externals._seaborn``; installing seaborn (the ``core`` extra)
selects the installed version instead.

**Developer notes.** Each check runs in a fresh interpreter with ``seaborn``
blocked (``sys.modules["seaborn"] = None`` makes ``import seaborn`` raise
``ModuleNotFoundError``), so the result does not depend on what is installed
or already imported. The vendored copy imports only itself (package-relative
imports; ``tools/maint_tools/vendor_check.py selfimports`` guards that).
"""
from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

BLOCK = "import sys; sys.modules['seaborn'] = None\n"


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", BLOCK + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=600,
    )


@pytest.mark.parametrize(
    "module",
    ["scikitplot._compat", "scikitplot._compat._sklearn", "scikitplot.api", "scikitplot.api.metrics"],
)
def test_plotting_modules_import_without_seaborn(module):
    r = _run(f"import importlib; importlib.import_module({module!r}); print('ok')")
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]


def test_quick_start_runs_without_seaborn():
    r = _run(
        """
        import matplotlib
        matplotlib.use("Agg")
        import numpy as np
        import scikitplot as sp
        y = np.array([0, 1, 2, 0, 1, 2])
        p = np.eye(3)[y] * 0.8 + 0.2 / 3
        sp.metrics.plot_precision_recall(y, p)
        print("ok")
        """
    )
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]


def test_seaborn_parts_use_the_bundled_copy_without_seaborn():
    # Before 2026-12-06 the bundled copy imported the real seaborn, so this
    # raised "No module named 'seaborn'"; it is self-contained now.
    r = _run(
        """
        import matplotlib
        matplotlib.use("Agg")
        import numpy as np
        import pandas as pd
        import scikitplot as sp
        from scikitplot.seaborn import _auc
        print(_auc.VectorPlotter.__module__)
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 60)
        df = pd.DataFrame({"y": y, "s": np.clip(y * 0.5 + rng.random(60) * 0.5, 0, 1)})
        sp.seaborn.aucplot(df, x="y", y="s")
        print("ok")
        """
    )
    assert r.returncode == 0, r.stderr[-2000:]
    lines = r.stdout.strip().splitlines()
    assert lines[-1] == "ok"
    assert any(line.startswith("scikitplot.externals._seaborn") for line in lines), r.stdout
