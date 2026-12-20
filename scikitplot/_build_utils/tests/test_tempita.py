"""
Tests for ``tempita.py``: the template build script needs Cython's Tempita.
"""

from __future__ import annotations

import os


def test_without_cython_it_exits_with_the_install_hint(tmp_path):
    """Run as a script (its folder first on ``sys.path``), as the build and a
    developer run it. The sibling ``tempita.py`` used to be found as the
    standalone ``tempita`` package, so the script died with ``AttributeError``
    instead of saying what to install.
    """
    import subprocess
    import sys
    from pathlib import Path

    stub = tmp_path / "stub" / "Cython"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text("raise ImportError('Cython is absent here')\n", encoding="utf-8")
    script = Path(__file__).resolve().parent.parent / "tempita.py"
    done = subprocess.run(
        [sys.executable, str(script), "x.pyx.in", "-o", "x.pyx"],
        cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(tmp_path / "stub")),
        capture_output=True, encoding="utf-8", timeout=60, check=False,
    )  # fmt: skip
    assert done.returncode == 1, done.stderr
    assert "Cython is required" in done.stderr
    assert "pip install 'cython>=3.0.8'" in done.stderr
    assert "Traceback" not in done.stderr
