# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Contract for ``_hf_spaces_proxy/app.py``: the thin entry ``uvicorn app:app`` starts."""
from __future__ import annotations

import ast
import subprocess
import sys

import pytest

from .._paths import RUNTIME_ROOT

PROXY = RUNTIME_ROOT / "_hf_spaces_proxy"


def test_the_entry_only_exposes_the_server_app():
    tree = ast.parse((PROXY / "app.py").read_text(encoding="utf-8"))
    imports = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module != "__future__"]
    # One decision, by __package__, between two spellings of one module.
    assert {(n.level, n.module) for n in imports} == {
        (1, "_space._server"),
        (0, "_space._server"),
    }
    assert all([a.name for a in n.names] == ["app"] for n in imports)
    assert not any(isinstance(n, ast.Try) for n in ast.walk(tree))


@pytest.mark.optional_deps("fastapi", "httpx")
def test_package_and_server_share_one_app():
    from ..._hf_spaces_proxy import app as entry
    from ..._hf_spaces_proxy._space import _server

    assert entry.app is _server.app
    assert entry.__all__ == ["app"]


@pytest.mark.optional_deps("fastapi", "httpx")  # the proxy starts in a subprocess
def test_from_the_proxy_folder_the_entry_starts_the_server_package(tmp_path):
    code = "import app; from _space import _server; print(app.app is _server.app)"
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=PROXY, capture_output=True,
        encoding="utf-8", timeout=120, check=False,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "True"
