# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Package/deployment layout owned by :mod:`_hf_spaces_proxy.__init__`."""
from __future__ import annotations

from .. import _paths
from .._paths import RUNTIME_ROOT

from pathlib import Path

import pytest
import shutil
import subprocess
import sys

PROXY = RUNTIME_ROOT / "_hf_spaces_proxy"
CONNECTOR = PROXY / "_space"
UTILS = PROXY / "_space" / "_utils"
PROVIDERS = PROXY / "_space" / "_providers"
PAGE_FEEDBACK = PROXY / "_space" / "_page_feedback"
EXPECTED_PACKAGE_ROOT_PY = {"__init__.py", "app.py"}
EXPECTED_DEPLOY_ENTRYPOINTS = {"app.py"}
#: Packages the image copies whole beside ``app.py``.
EXPECTED_DEPLOY_PACKAGES = {"_space", "_dataset"}
DATASET = PROXY / "_dataset"
#: Never deployed: the release-gate bootstrap. It lives in the maintenance
#: plane (``maintenances/.../_hf_spaces_proxy/gate.py``), not in this folder,
#: and the image must never copy a file of that name.
RELEASE_ENTRYPOINTS = {"gate.py"}


def test_package_init_is_importable_without_eager_proxy_startup() -> None:
    from ... import _hf_spaces_proxy as mod

    assert mod.__name__.endswith("._hf_spaces_proxy")
    assert not getattr(mod, "__all__", ())


def test_proxy_root_contains_only_package_marker_and_supported_entrypoints() -> None:
    assert {p.name for p in PROXY.glob("*.py")} == EXPECTED_PACKAGE_ROOT_PY


def test_docker_copies_private_packages_and_only_deploy_entrypoints() -> None:
    docker = (PROXY / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY --chown=1000:1000 _space ./_space" in docker
    assert "COPY --chown=1000:1000 _dataset ./_dataset" in docker
    assert "COPY --chown=1000:1000 app.py ./" in docker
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

    assert local_sources == {"requirements.lock", "app.py"} | EXPECTED_DEPLOY_PACKAGES

    for source in sorted(local_sources):
        path = PROXY / source
        assert path.exists(), source
        if path.is_dir():
            assert f"!{source}/" in active, source
            assert f"!{source}/**" in active, source
        else:
            assert f"!{source}" in active, source


def test_release_evidence_binds_exactly_what_the_image_copies() -> None:
    """The release digest's inputs and the Dockerfile's copies are one set.

    The image is built from the Dockerfile and ``.dockerignore`` and holds the
    sources their ``COPY`` lines name. A source the image ships but the digest
    leaves out would leave the release evidence silently; one the digest binds
    but the image lacks would make the evidence describe another image.
    """
    from ..._hf_spaces_proxy.security import verify_release_evidence as evidence  # noqa: PLC0415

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


def test_standalone_page_feedback_runtime_matches_authoritative_extension() -> None:
    feedback_root = PROXY.parent.parent / "_sphinx_feedback"
    assert (PAGE_FEEDBACK / "__init__.py").read_bytes() == (feedback_root / "__init__.py").read_bytes()
    assert (PAGE_FEEDBACK / "_contracts.py").read_bytes() == (feedback_root / "_contracts.py").read_bytes()
    for name in ("__init__.py", "_config.py", "_core.py", "_github.py", "_sqlite.py", "app.py"):
        assert (PAGE_FEEDBACK / "_service" / name).read_bytes() == (feedback_root / "_service" / name).read_bytes()


@pytest.mark.optional_deps("fastapi", "httpx")  # the proxy runs in a subprocess
def test_top_level_hf_space_import_resolves_one_server_package() -> None:
    """Run from the proxy folder as the Space does: one copy of each module."""
    code = (
        "import sys, app; from _space._utils import _shared_logic; "
        "names = sorted(m for m in sys.modules if m.split('.')[0] in "
        "('_utils', '_providers', '_page_feedback', 'scikitplot')); "
        "print(app.app.__class__.__name__, _shared_logic.PROXY_VERSION, names)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROXY,
        check=True,
        capture_output=True,
        text=True,
    )
    kind, version, names = proc.stdout.strip().split(" ", 2)
    assert kind == "FastAPI"
    assert tuple(int(part) for part in version.split(".")) >= (6, 8, 0)
    # No flat _utils/_providers copy and no package copy beside the server.
    assert names == "[]"


def test_dataset_cli_runs_from_the_space_root_with_one_copy_of_its_utils() -> None:
    """``python -m _dataset.deduplicate`` on the Space resolves the top-level ``_space``.

    The schema, the share-page sanitizer and the log redactor are required
    imports (no silent fallback), and they come from ``_space``: the same
    modules the server uses, not a second copy.
    """
    code = (
        "import sys, _dataset.deduplicate as d; "
        "print(d._normalize_record.__module__, d._sanitize_dataset_page.__module__, "
        "d._REDACTING_FILTER_CLS.__module__, "
        "sorted(m for m in sys.modules if m.split('.')[0] in ('_utils', 'scikitplot')))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", "import sys; sys.path.insert(0, ''); " + code],
        cwd=PROXY, check=True, capture_output=True, text=True, encoding="utf-8",
    )  # fmt: skip
    assert proc.stdout.split() == [
        "_space._utils._dataset_schema", "_space._utils._share_contract",
        "_space._utils._shared_logic", "[]",
    ]  # fmt: skip
    cli = subprocess.run(
        [sys.executable, "-m", "_dataset.deduplicate", "--help"],
        cwd=PROXY, check=True, capture_output=True, text=True, encoding="utf-8",
    )  # fmt: skip
    assert "--from-storage-config" in cli.stdout


def test_the_dataset_cli_imports_without_a_fallback() -> None:
    """A missing dependency fails loudly instead of skipping normalization."""
    source = (DATASET / "deduplicate.py").read_text(encoding="utf-8")
    assert "_SCHEMA_AVAILABLE" not in source
    assert "except (ImportError, ValueError)" not in source
    assert 'if __package__ and "." in __package__:' in source


@pytest.mark.optional_deps("fastapi", "httpx")  # the proxy runs in a subprocess
def test_docker_runtime_copy_set_is_standalone_importable(tmp_path: Path) -> None:
    """The Dockerfile copy set must contain every package imported by app.py."""
    for name in EXPECTED_DEPLOY_ENTRYPOINTS:
        shutil.copy2(PROXY / name, tmp_path / name)
    for name in EXPECTED_DEPLOY_PACKAGES:
        shutil.copytree(PROXY / name, tmp_path / name,
                        ignore=shutil.ignore_patterns("__pycache__"))  # fmt: skip
    proc = subprocess.run(
        [sys.executable, "-c",
         "import app, _dataset.deduplicate; from _space import _server; "
         "assert app.app is _server.app; print(_server.PROXY_VERSION)"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert tuple(int(part) for part in proc.stdout.strip().split(".")) >= (7, 4, 0)


def _gates() -> list[str]:
    """The proxy's runnable gates, read from the runtime folder (no checkout needed)."""
    names = []
    for package in ("security", "ci"):
        for path in sorted((PROXY / package).glob("[a-z]*.py")):
            if 'if __name__ == "__main__":' in path.read_text(encoding="utf-8"):
                names.append(f"{package}.{path.stem}")
    return names


def test_the_bootstrap_lists_exactly_the_gates_of_this_folder(tmp_path) -> None:
    done = subprocess.run(
        [sys.executable, "-I", str(_paths.RELEASE_BOOTSTRAP), "--list"],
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
        [sys.executable, "-I", str(_paths.RELEASE_BOOTSTRAP), name, "--help"],
        cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(tmp_path)),
        capture_output=True, encoding="utf-8", timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "shadow" not in done.stderr
