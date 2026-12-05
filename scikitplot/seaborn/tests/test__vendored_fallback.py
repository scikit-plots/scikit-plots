# scikitplot/seaborn/tests/test__vendored_fallback.py

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
The plotters work on the vendored seaborn copy alone (SBN-VENDOR-001).

Each test runs a child interpreter in which ``import seaborn`` fails
(``sys.modules["seaborn"] = None``), so the fallback path is exercised even
where seaborn is installed.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

# tests -> seaborn -> scikitplot -> directory that contains the package
_ROOT = str(Path(__file__).resolve().parents[3])

_PRELUDE = """
import sys
sys.modules["seaborn"] = None  # any "import seaborn" now raises ImportError
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
"""


def _run(body):
    code = _PRELUDE + textwrap.dedent(body)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


class TestVendoredFallback(unittest.TestCase):
    def _ok(self, body):
        cp = _run(body)
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        return cp.stdout

    def test_plotters_import_and_draw_without_seaborn(self):
        out = self._ok("""
            import scikitplot.seaborn as sp
            from scikitplot.seaborn import _auc
            assert _auc.VectorPlotter.__module__.startswith("scikitplot.externals._seaborn")
            rng = np.random.default_rng(0)
            y = rng.integers(0, 2, 100)
            s = np.clip(y * 0.4 + rng.random(100) * 0.6, 0, 1)
            df = pd.DataFrame({"y": y, "s": s, "p": (s > 0.5).astype(int)})
            sp.aucplot(df, x="y", y="s")
            sp.evalplot(df, x="y", y="p")
            sp.decileplot(df, x="y", y="s", kind="cumulative_lift")
            print("drawn")
        """)
        self.assertIn("drawn", out)

    def test_vendored_facetgrid_passes_ax_to_own_functions(self):
        # Vendoring renamed the modules; FacetGrid must still recognise its
        # own plotting functions (scikit-plots patch axisgrid.patch).
        out = self._ok("""
            import scikitplot.externals._seaborn as sns
            df = pd.DataFrame({"x": np.arange(20.0), "y": np.arange(20.0), "g": ["a", "b"] * 10})
            g = sns.lmplot(df, x="x", y="y", col="g")
            g = sns.FacetGrid(df, col="g")
            g.map(sns.histplot, "x")
            print("facets", g.axes.size)
        """)
        self.assertIn("facets 2", out)

    def test_vendored_copy_has_no_absolute_seaborn_import(self):
        import ast

        root = Path(_ROOT) / "scikitplot" / "externals" / "_seaborn"
        offenders = []
        for path in sorted(root.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    names = [node.module or ""]
                else:
                    continue
                if any(n == "seaborn" or n.startswith("seaborn.") for n in names):
                    offenders.append(f"{path.relative_to(root)}:{node.lineno}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
