"""Build-free tests for ``tools/version_sweep.py`` (no network, no uv)."""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import re
from contextlib import redirect_stderr
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "version_sweep.py"
_spec = importlib.util.spec_from_file_location("mlflow_version_sweep", TOOL)
sweep = importlib.util.module_from_spec(_spec)
assert _spec.loader
_spec.loader.exec_module(sweep)

RELEASES = {
    "2.7.1": [{"upload_time": "2023-09-17T18:36:26"}, {"upload_time": "2023-09-18T01:00:00"}],
    "2.8.0": [{"upload_time": "2023-10-29T15:57:26"}],
    "3.0.1": [{"upload_time": "2025-06-25T04:08:23"}],
    "0.0.0": [],
}


def test_tool_does_not_import_package_at_module_scope():
    tree = ast.parse(TOOL.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            assert not any(n.startswith("scikitplot") for n in names)


def test_release_dates_use_the_first_upload_and_skip_empty_releases():
    assert sweep.release_dates(RELEASES) == {
        "2.7.1": "2023-09-17", "2.8.0": "2023-10-29", "3.0.1": "2025-06-25",
    }


@pytest.mark.parametrize(
    ("date", "days", "expected"),
    [("2023-10-29", 14, "2023-11-12"), ("2023-12-25", 14, "2024-01-08"), ("2024-02-28", 1, "2024-02-29"),
     ("2025-06-25", 0, "2025-06-25")],
)
def test_exclude_newer_adds_days(date, days, expected):
    assert sweep.exclude_newer(date, days) == expected


@pytest.mark.parametrize(
    ("date", "days", "match"),
    [("2023-13-01", 1, "month"), ("yesterday", 1, "isoformat|Invalid"), ("2023-10-29", -1, "days_after")],
)
def test_exclude_newer_rejects_bad_input(date, days, match):
    with pytest.raises(ValueError, match=match):
        sweep.exclude_newer(date, days)


def test_plan_keeps_order_drops_repeats_and_names_unknown_versions():
    dates = sweep.release_dates(RELEASES)
    steps = sweep.plan(["3.0.1", "2.8.0", "3.0.1"], dates, 14)
    assert [s["version"] for s in steps] == ["3.0.1", "2.8.0"]
    assert steps[1] == {"version": "2.8.0", "released": "2023-10-29", "exclude_newer": "2023-11-12"}
    with pytest.raises(ValueError, match=re.escape("9.9.9, 2.8.0;rm")):
        sweep.plan(["9.9.9", "2.8.0;rm"], dates, 14)


def test_output_readers():
    assert sweep.summarize_pytest("....\n\n710 passed in 2.2s\n\n") == "710 passed in 2.2s"
    assert sweep.summarize_pytest("") == "(no output)"
    probe = (
        "GREEN live-benign-managed-session expect=pass outcome=reached\n"
        "GREEN live-dev-mode-managed-session expect=reject\nverdict=GREEN\n"
    )
    assert sweep.probe_verdict(probe) == {
        "live": "GREEN live-benign-managed-session expect=pass outcome=reached",
        "verdict": "GREEN",
    }
    assert sweep.probe_verdict("Traceback ...") == {"live": "missing", "verdict": "UNKNOWN"}


def test_main_rejects_unknown_versions_before_creating_anything(tmp_path):
    releases = tmp_path / "mlflow.json"
    releases.write_text(json.dumps({"releases": RELEASES}), encoding="utf-8")
    err = io.StringIO()
    with redirect_stderr(err):
        status = sweep.main(["--root", str(tmp_path), "--releases", str(releases),
                             "--workdir", str(tmp_path / "w"), "1.0.0"])
    assert status == 2 and "unknown MLflow version(s): 1.0.0" in err.getvalue()
    assert not (tmp_path / "w").exists()
