# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
The release tooling as a whole: every gate starts, and the evidence binds the image.

These checks span ``security/``, ``ci/`` and the runtime proxy folder they
verify, so they live beside the tooling rather than with one gate.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from ._paths import RELEASE_BOOTSTRAP, RUNTIME_ROOT, TOOLING_ROOT

PROXY = RUNTIME_ROOT / "_hf_spaces_proxy"
#: Packages the image copies whole beside ``app.py``.
EXPECTED_DEPLOY_PACKAGES = {"_space", "_dataset"}


def test_release_evidence_binds_exactly_what_the_image_copies() -> None:
    """The release digest's inputs and the Dockerfile's copies are one set.

    The image is built from the Dockerfile and ``.dockerignore`` and holds the
    sources their ``COPY`` lines name. A source the image ships but the digest
    leaves out would leave the release evidence silently; one the digest binds
    but the image lacks would make the evidence describe another image.
    """
    from _hf_spaces_proxy.security import verify_release_evidence as evidence  # noqa: PLC0415

    docker = (PROXY / "Dockerfile").read_text(encoding="utf-8")
    copied: set[str] = set()
    for raw in docker.splitlines():
        parts = raw.split()
        if parts[:1] == ["COPY"] and not any(p.startswith("--from=") for p in parts):
            copied.update(p.rstrip("/") for p in [p for p in parts[1:] if not p.startswith("--")][:-1])
    bound = set(evidence.RUNTIME_SOURCE_FILES) | set(evidence.RUNTIME_SOURCE_PACKAGES)
    assert bound == copied | {"Dockerfile", ".dockerignore"}
    assert set(evidence.RUNTIME_SOURCE_PACKAGES) == EXPECTED_DEPLOY_PACKAGES
    assert all((PROXY / name).is_dir() for name in evidence.RUNTIME_SOURCE_PACKAGES)


def _gates() -> list[str]:
    """The runnable gates, read from the tooling folder independently of the bootstrap."""
    names = []
    for package in ("security", "ci"):
        for path in sorted((TOOLING_ROOT / package).glob("[a-z]*.py")):
            if 'if __name__ == "__main__":' in path.read_text(encoding="utf-8"):
                names.append(f"{package}.{path.stem}")
    return names


def test_the_bootstrap_lists_exactly_the_gates_of_the_tooling_folder(tmp_path) -> None:
    done = subprocess.run(
        [sys.executable, "-I", str(RELEASE_BOOTSTRAP), "--list"],
        cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=60, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == _gates()


@pytest.mark.parametrize("name", _gates())
def test_every_gate_starts_through_the_bootstrap_in_an_isolated_process(tmp_path, name) -> None:
    """Each gate imports, with the proxy's dependencies, in a fresh ``python -I``.

    A module in the working directory and on ``PYTHONPATH`` must not be seen:
    ``-I`` drops both, and the bootstrap adds nothing to ``sys.path``.
    """
    import os

    for shadow in ("source_tree.py", "verify_release_evidence.py", "_space.py"):
        (tmp_path / shadow).write_text("raise RuntimeError('shadow')\n", encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-I", str(RELEASE_BOOTSTRAP), name, "--help"],
        cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(tmp_path)),
        capture_output=True, encoding="utf-8", timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "shadow" not in done.stderr
