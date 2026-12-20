"""
``security/_runtime.py``: the gates find the runtime through ``_space``.

A gate checks the files the Space runs. It must reach them through the
``_space`` package, never by walking up from its own file, so the gate checks
the same runtime wherever it is kept: the gates now live in the maintenance
plane, apart from the runtime they check (PR 1236, PR 1240).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from .._paths import REPOSITORY_ROOT, RUNTIME_ROOT, TOOLING_ROOT
from _hf_spaces_proxy import _space
from _hf_spaces_proxy.ci import redis_chaos_attestation, run_redis_chaos
from _hf_spaces_proxy.security import (
    _runtime,
    promote_release,
    release_subjects,
    source_tree,
    verify_release_evidence,
    verify_supply_chain,
)

PROXY = RUNTIME_ROOT / "_hf_spaces_proxy"
#: The folder on ``sys.path`` that holds ``scikitplot``: the source checkout.
IMPORT_ROOT = REPOSITORY_ROOT.resolve()
#: Gate folders: every module in them is a gate or a gate's helper.
GATE_DIRS = (TOOLING_ROOT / "security", TOOLING_ROOT / "ci")
#: Walking up from a gate's own path to reach the runtime.
#: A gate's own folder (``HERE = Path(__file__).resolve().parent``) is fine;
#: anything above it is not.
_WALK_UP = re.compile(
    r"HERE\s*\.\s*parents?\b"
    r"|Path\(__file__\)(?:\.resolve\(\))?\s*\.\s*(?:parents\b|parent\s*\.\s*parents?\b)"
)


def test_the_roots_are_the_runtime_folders() -> None:
    assert _runtime.proxy_root() == PROXY.resolve()
    assert _runtime.extension_root() == RUNTIME_ROOT.resolve()
    assert _runtime.import_root() == IMPORT_ROOT
    assert _runtime.tooling_root() == TOOLING_ROOT.resolve()
    assert _runtime.extension_root() == (
        _runtime.import_root() / "scikitplot" / "_externals" / "_sphinx_ext" / "_sphinx_ai_assistant"
    )


def test_every_rewired_gate_sees_the_paths_it_saw_before() -> None:
    """The same folders the self-relative code computed, so no digest changes."""
    assert source_tree.EXTENSION_ROOT == RUNTIME_ROOT.resolve()
    assert promote_release.EXTENSION_ROOT == RUNTIME_ROOT.resolve()
    assert redis_chaos_attestation.EXTENSION_ROOT == RUNTIME_ROOT.resolve()
    for module in (release_subjects, verify_release_evidence, verify_supply_chain):
        assert module.ROOT == PROXY.resolve(), module.__name__
    assert run_redis_chaos._extension_root() == RUNTIME_ROOT.resolve()
    assert run_redis_chaos._repo_pythonpath() == IMPORT_ROOT


def test_no_gate_walks_up_from_its_own_path() -> None:
    """Only a gate's own policy files are found relative to the gate."""
    offenders = sorted(
        f"{path.relative_to(PROXY).as_posix()}:{number}"
        for folder in GATE_DIRS
        for path in folder.glob("*.py")
        if path.name != "_runtime.py"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if _WALK_UP.search(line)
    )
    assert offenders == []


def test_the_check_sees_a_walk_up() -> None:
    # Index digits come from a variable so these samples do not trip the
    # tests' own no-parent-depth guard (``_architecture/test_test_layout.py``).
    n = 2
    for line in ("ROOT = HERE.parent", f"X = HERE.parents[{n}]",
                 f"R = Path(__file__).resolve().parents[{n}]",
                 "R = Path(__file__).resolve().parent.parent"):  # fmt: skip
        assert _WALK_UP.search(line), line
    for line in ('POLICY = (HERE / "policy.toml")', "HERE = Path(__file__).resolve().parent"):
        assert not _WALK_UP.search(line), line


def test_the_roots_follow_the_space_package_not_this_file(monkeypatch, tmp_path: Path) -> None:
    """Wherever the gates are kept, they check the ``_space`` they import."""
    proxy = tmp_path / "site" / "scikitplot" / "_externals" / "_sphinx_ext" / "_sphinx_ai_assistant" / "_hf_spaces_proxy"
    (proxy / "_space").mkdir(parents=True)
    monkeypatch.setattr(_space, "__file__", str(proxy / "_space" / "__init__.py"))
    assert _runtime.proxy_root() == proxy.resolve()
    assert _runtime.extension_root() == proxy.resolve().parent
    assert _runtime.import_root() == (tmp_path / "site").resolve()


@pytest.mark.parametrize("name", ["proxy_root", "extension_root", "import_root", "tooling_root"])
def test_the_helpers_are_the_module_api(name: str) -> None:
    assert name in _runtime.__all__ and callable(getattr(_runtime, name))
