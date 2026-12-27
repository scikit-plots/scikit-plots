# scikitplot/seaborn/tests/test___init__.py

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Importing scikitplot.seaborn needs nothing that only a newer Matplotlib has.

Matplotlib 3.8 brought the module ``matplotlib.typing``. The test runs a child
interpreter in which importing that module fails, as it does with an older
Matplotlib, so the fault is seen with every installed version.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

# tests -> seaborn -> scikitplot -> directory that contains the package
_ROOT = str(Path(__file__).resolve().parents[3])


class TestImport(unittest.TestCase):
    def test_import_without_matplotlib_typing(self):
        code = textwrap.dedent("""
            import sys
            sys.modules["matplotlib.typing"] = None  # its import now fails
            import matplotlib
            matplotlib.use("Agg")
            import scikitplot.seaborn as sp
            missing = [name for name in sp.__all__ if not callable(getattr(sp, name))]
            assert not missing, missing
            print("imported")
        """)
        cp = subprocess.run(
            [sys.executable, "-c", code],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(cp.returncode, 0, cp.stderr[-2000:])
        self.assertIn("imported", cp.stdout)


if __name__ == "__main__":
    unittest.main()
