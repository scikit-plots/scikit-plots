# scikitplot/_cli/tests/test_cli_frontend_parity.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""Invariant 3.3: argparse and click agree on exit code and machine output.

Covers every built-in command, both output formats, back-compat aliases, and the
negatable flag (which exercises the Python 3.8-safe negation path).
"""
import io
import json
import sys

import pytest

MATRIX = [
    ["info"],
    ["info", "--format", "json"],
    ["sysinfo", "--format", "json"],
    ["show-config", "--format", "json"],
    ["show-config", "--format", "toml"],
    ["info", "--format", "toml"],
    ["show-versions", "--format", "json"],
    ["show-versions", "--mode", "dict", "--format", "json"],
    ["show-config", "--mode", "dicts", "--format", "toml"],
    ["doctor"],
    ["doctor", "--mask-envs"],
    ["doctor", "--mask-envs", "--format", "json"],
    ["greet", "Allen"],
    ["greet", "--no-emoji", "Allen"],
    ["show_config", "--format", "json"],    # back-compat alias
    ["show_versions", "--format", "json"],  # back-compat alias
    ["api", "scikitplot.logging"],
    ["api", "scikitplot.logging", "--format", "json"],
    ["api", "scikitplot.logging", "--name", "get_logger", "--format", "markdown"],
]


def _capture(run, argv, monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    try:
        code = run(argv)
    except SystemExit as exc:  # click raises SystemExit for non-zero handler codes
        code = exc.code or 0
    return code, buf.getvalue()


@pytest.mark.parametrize("argv", MATRIX)
def test_frontend_parity(argv, monkeypatch):
    pytest.importorskip("click")
    from scikitplot._cli._frontends import _argparse, _click
    code_a, out_a = _capture(_argparse.run, argv, monkeypatch)
    code_c, out_c = _capture(_click.run, argv, monkeypatch)
    assert code_a == code_c, (argv, code_a, code_c)
    # structured formats: compare parsed structure; text: compare bytes
    if "json" in argv:
        assert json.loads(out_a) == json.loads(out_c), argv
    elif "toml" in argv:
        # py311+; skipped below that, as in the other TOML tests of this suite.
        # A bare ``import tomllib`` made this a failure on Python 3.8-3.10.
        tomllib = pytest.importorskip("tomllib")
        assert tomllib.loads(out_a) == tomllib.loads(out_c), argv
    else:
        assert out_a == out_c, (argv, repr(out_a), repr(out_c))


@pytest.mark.parametrize("argv", [a for a in MATRIX if "toml" in a])
def test_frontend_parity_without_a_toml_writer(argv, monkeypatch, capsys):
    """Both frontends refuse the same way when no TOML writer is installed.

    The argparse frontend used to let ``CapabilityMissingError`` escape from
    ``run`` while click returned exit code 69; only ``app.main`` hid the
    difference. ``None`` in ``sys.modules`` makes an import fail, so this runs
    whether or not a writer is installed here.
    """
    pytest.importorskip("click")
    from scikitplot._cli import exit_codes
    from scikitplot._cli._frontends import _argparse, _click

    monkeypatch.setitem(sys.modules, "tomli_w", None)
    monkeypatch.setitem(sys.modules, "toml", None)
    results = []
    for run in (_argparse.run, _click.run):
        code, out = _capture(run, argv, monkeypatch)
        results.append((code, out, capsys.readouterr().err))
    assert results[0] == results[1], (argv, results)
    code, out, err = results[0]
    assert (code, out) == (exit_codes.UNAVAILABLE, ""), argv
    assert err.startswith("Error: Required capability 'toml' is not available.\n"), err
    assert "Hint: Install a TOML writer: pip install tomli-w" in err, err
