# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Package/deployment layout owned by :mod:`_hf_spaces_proxy.__init__`."""
from __future__ import annotations

from .._paths import RUNTIME_ROOT

from pathlib import Path

import pytest
import shutil
import subprocess
import sys

PROXY = RUNTIME_ROOT / "_hf_spaces_proxy"
UTILS = PROXY / "_utils"
PROVIDERS = PROXY / "_providers"
PAGE_FEEDBACK = PROXY / "_page_feedback"
EXPECTED_PACKAGE_ROOT_PY = {"__init__.py", "app.py", "deduplicate_dataset.py", "gate.py"}
EXPECTED_DEPLOY_ENTRYPOINTS = {"app.py", "deduplicate_dataset.py"}
#: Run from a checkout or an installed copy, never deployed: the release-gate
#: bootstrap (``gate.py security.<gate>``).
RELEASE_ENTRYPOINTS = {"gate.py"}


def test_package_init_is_importable_without_eager_proxy_startup() -> None:
    from ... import _hf_spaces_proxy as mod

    assert mod.__name__.endswith("._hf_spaces_proxy")
    assert not getattr(mod, "__all__", ())


def test_proxy_root_contains_only_package_marker_and_supported_entrypoints() -> None:
    assert {p.name for p in PROXY.glob("*.py")} == EXPECTED_PACKAGE_ROOT_PY


def test_docker_copies_private_packages_and_only_deploy_entrypoints() -> None:
    docker = (PROXY / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY --chown=1000:1000 _utils ./_utils" in docker
    assert "COPY --chown=1000:1000 _providers ./_providers" in docker
    assert "COPY --chown=1000:1000 _page_feedback ./_page_feedback" in docker
    assert "COPY --chown=1000:1000 app.py deduplicate_dataset.py ./" in docker
    assert "__init__.py" not in EXPECTED_DEPLOY_ENTRYPOINTS
    # The release gates and their bootstrap stay out of the image.
    sources = set()
    for line in docker.splitlines():
        parts = line.split()
        if parts[:1] == ["COPY"] and not any(p.startswith("--from=") for p in parts):
            sources.update(p.rstrip("/") for p in [p for p in parts[1:] if not p.startswith("--")][:-1])
    assert not sources & (RELEASE_ENTRYPOINTS | {"security", "ci", "."}), sources
    assert UTILS.is_dir() and PROVIDERS.is_dir() and PAGE_FEEDBACK.is_dir()


def test_dockerignore_allows_every_local_docker_copy_source() -> None:
    """A deny-by-default context must re-include every local COPY source."""
    docker = (PROXY / "Dockerfile").read_text(encoding="utf-8")
    active = [
        line.strip()
        for line in (PROXY / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert active[0] == "*"

    local_sources: set[str] = set()
    for raw in docker.splitlines():
        line = raw.strip()
        if not line.startswith("COPY ") or "--from=" in line:
            continue
        parts = line.split()
        sources = [part for part in parts[1:] if not part.startswith("--")][:-1]
        local_sources.update(sources)

    assert local_sources == {
        "requirements.lock",
        "_utils",
        "_providers",
        "_page_feedback",
        "app.py",
        "deduplicate_dataset.py",
    }

    for source in sorted(local_sources):
        path = PROXY / source
        assert path.exists(), source
        if path.is_dir():
            assert f"!{source}/" in active, source
            assert f"!{source}/**" in active, source
        else:
            assert f"!{source}" in active, source


def test_standalone_page_feedback_runtime_matches_authoritative_extension() -> None:
    feedback_root = PROXY.parent.parent / "_sphinx_feedback"
    assert (PAGE_FEEDBACK / "__init__.py").read_bytes() == (feedback_root / "__init__.py").read_bytes()
    assert (PAGE_FEEDBACK / "_contracts.py").read_bytes() == (feedback_root / "_contracts.py").read_bytes()
    for name in ("__init__.py", "_config.py", "_core.py", "_github.py", "_sqlite.py", "app.py"):
        assert (PAGE_FEEDBACK / "_service" / name).read_bytes() == (feedback_root / "_service" / name).read_bytes()


@pytest.mark.optional_deps("fastapi", "httpx")  # the proxy runs in a subprocess
def test_top_level_hf_space_import_resolves_private_utils() -> None:
    code = (
        "import app; from _utils import _shared_logic; "
        "print(app.PROXY_VERSION, _shared_logic.PROXY_VERSION)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROXY,
        check=True,
        capture_output=True,
        text=True,
    )
    left, right = proc.stdout.strip().split()
    assert left == right
    assert tuple(int(part) for part in left.split(".")) >= (6, 8, 0)


def test_direct_deduplicator_resolves_private_utils() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import deduplicate_dataset as d; print(d._SCHEMA_AVAILABLE)"],
        cwd=PROXY,
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "True"


@pytest.mark.optional_deps("fastapi", "httpx")  # the proxy runs in a subprocess
def test_docker_runtime_copy_set_is_standalone_importable(tmp_path: Path) -> None:
    """The Dockerfile copy set must contain every package imported by app.py."""
    for name in EXPECTED_DEPLOY_ENTRYPOINTS:
        shutil.copy2(PROXY / name, tmp_path / name)
    shutil.copytree(UTILS, tmp_path / "_utils")
    shutil.copytree(PROVIDERS, tmp_path / "_providers")
    shutil.copytree(PAGE_FEEDBACK, tmp_path / "_page_feedback")
    proc = subprocess.run(
        [sys.executable, "-c", "import app; print(app.PROXY_VERSION)"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert tuple(int(part) for part in proc.stdout.strip().split(".")) >= (7, 4, 0)
