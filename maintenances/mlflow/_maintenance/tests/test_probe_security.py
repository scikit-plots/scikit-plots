"""Build-free tests for ``tools/probe_security.py``."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "probe_security.py"
_spec = importlib.util.spec_from_file_location("mlflow_probe_security", TOOL)
probe = importlib.util.module_from_spec(_spec)
assert _spec.loader
_spec.loader.exec_module(probe)


def test_tool_does_not_import_package_at_module_scope():
    tree = ast.parse(TOOL.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            assert not any(n.startswith("scikitplot") for n in names)


def test_case_table_is_well_formed_and_unique():
    ids = [c[0] for c in probe.CASES]
    assert len(ids) == len(set(ids))
    entries = {"session", "session-env", "session-envfile", "session-overlap", "session-server", "spawn_server"}
    for cid, entry, sess, srv, expect in probe.CASES:
        assert entry in entries, cid
        assert isinstance(sess, dict) and isinstance(srv, dict), cid
        assert expect in {"reject", "pass"}, cid
    assert {c[4] for c in probe.CASES} == {"reject", "pass"}


@pytest.mark.parametrize(
    ("expect", "outcome", "env", "want"),
    [
        ("reject", "rejected", True, "GREEN"),
        ("reject", "reached", True, "RED"),
        ("reject", "error", True, "RED"),
        ("reject", "rejected", False, "RED"),
        ("pass", "reached", True, "GREEN"),
        ("pass", "rejected", True, "RED"),
        ("pass", "reached", False, "RED"),
    ],
)
def test_verdict(expect, outcome, env, want):
    assert probe.verdict(expect, outcome, env) == want


@pytest.mark.parametrize(("expect", "outcome"), [("maybe", "rejected"), ("reject", "ok")])
def test_verdict_rejects_unknown_values(expect, outcome):
    with pytest.raises(ValueError, match="unknown"):
        probe.verdict(expect, outcome, True)


def test_overlapping_relaxed_block_is_a_hostile_case():
    # PR 1127: another thread's security_policy(None) must not switch off the
    # policy of this thread's block; the probe keeps that scenario.
    cases = {c[0]: c for c in probe.CASES}
    case = cases["overlapping-relaxed-block"]
    assert case[1] == "session-overlap" and case[4] == "reject"
