# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
``ci/run_redis_chaos.py``: the live Redis chaos runner is fail-closed and isolated.

The live tests it starts check Space code, so they live with the Space's
tests (``scikitplot/.../tests/_hf_spaces_proxy/_space/_utils/_cases/lifecycle/
redis_chaos.py`` and ``redis_cluster.py``); these check the runner itself and
its container and CI references.
"""

from __future__ import annotations

import subprocess
import sys

from .._paths import RELEASE_BOOTSTRAP, REPOSITORY_ROOT, RUNTIME_ROOT, TOOLING_ROOT

_CI = TOOLING_ROOT / "ci"


def test_run147_ci_entrypoint_and_container_are_fail_closed_and_version_matrixed() -> (
    None
):
    runner = (_CI / "run_redis_chaos.py").read_text(encoding="utf-8")
    dockerfile = (_CI / "redis-chaos.Dockerfile").read_text(encoding="utf-8")
    github = (_CI / "github-actions.redis-chaos.reference.yml").read_text(
        encoding="utf-8"
    )
    circle = (_CI / "circleci.redis-chaos.reference.yml").read_text(encoding="utf-8")
    assert "_SUPPORTED_REDIS_MAJORS = {7, 8}" in runner
    assert 'RUN146_REDIS_CHAOS_REQUIRED"] = "1"' in runner
    assert 'RUN147_REDIS_CLUSTER_REQUIRED"] = "1"' in runner
    assert "redis.asyncio.cluster import RedisCluster" in runner
    assert "ARG REDIS_IMAGE=redis:8.2.9-bookworm" in dockerfile
    assert "redis:7.4.11-bookworm" in github and "redis:8.2.9-bookworm" in github
    assert (
        "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1" in github
    )
    assert "actions/checkout@v" not in github
    assert (
        "--mode all" in github
        and "--read-only" in github
        and "--cap-drop ALL" in github
    )
    assert "redis:7.4.11-bookworm" in circle and "redis:8.2.9-bookworm" in circle
    assert "--mode all" in circle and "--security-opt no-new-privileges" in circle


def test_run147_ci_runner_is_standard_library_importable_without_redis_runtime() -> (
    None
):
    from _hf_spaces_proxy.ci import run_redis_chaos as module

    assert module._SUPPORTED_REDIS_MAJORS == {7, 8}
    assert module._extension_root() == RUNTIME_ROOT
    assert module._repo_pythonpath() == REPOSITORY_ROOT
    # Started the way CI starts it: a fresh, isolated process with only the
    # standard library, through the proxy's bootstrap.
    done = subprocess.run(
        [sys.executable, "-I", str(RELEASE_BOOTSTRAP),
         "ci.run_redis_chaos", "--help"],
        capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "usage" in done.stdout.lower()
