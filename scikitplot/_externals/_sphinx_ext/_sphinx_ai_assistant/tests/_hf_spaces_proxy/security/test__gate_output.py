"""
A release gate prints its verified result, and only it, on standard output.

Notes
-----
The gates below computed their result and dropped it, so an operator saw a
log line and nothing to keep. Each gate's own suite proves what it verifies;
these tests prove the command line hands that result over: the verification
function a ``verify`` branch calls is replaced by one returning a known
result, and ``main`` must print exactly its canonical JSON. No fixture is
built, so a gate's argument parsing is exercised as an operator would.
"""

from __future__ import annotations

import argparse
import io
import json
import math

import pytest

from ...._hf_spaces_proxy.security import anchor_archive_health as anchor
from ...._hf_spaces_proxy.security import archive_native_status_evidence as native
from ...._hf_spaces_proxy.security import continue_archive_merkle_authority as continuity
from ...._hf_spaces_proxy.security import govern_release_history as governance
from ...._hf_spaces_proxy.security import maintain_release_trust as trust
from ...._hf_spaces_proxy.security import verify_archive_merkle_transparency as merkle
from ...._hf_spaces_proxy.security._gate_output import write_result


class _Refused(RuntimeError):
    pass


def _refuse(code):
    raise _Refused(code)


# -- the helper ---------------------------------------------------------------


def test_the_result_is_one_line_of_canonical_json():
    out = io.StringIO()
    write_result(
        {"b": {"z": 1, "y": [True, None]}, "a": "caf\u00e9", "c": 1.5},
        fail=_refuse,
        code="GATE",
        stream=out,
    )
    assert out.getvalue() == '{"a":"caf\\u00e9","b":{"y":[true,null],"z":1},"c":1.5}\n'
    assert out.getvalue().isascii()
    assert out.getvalue().count("\n") == 1


def test_the_same_result_prints_the_same_bytes_in_any_key_order():
    first, second = io.StringIO(), io.StringIO()
    write_result({"a": 1, "b": {"c": 2, "d": 3}}, fail=_refuse, code="G", stream=first)
    write_result({"b": {"d": 3, "c": 2}, "a": 1}, fail=_refuse, code="G", stream=second)
    assert first.getvalue() == second.getvalue()


@pytest.mark.parametrize(
    "result",
    [{"x": {1, 2}}, {"x": object()}, {"x": math.nan}, {"x": math.inf}, {1j: 1}],
    ids=["set", "object", "nan", "infinity", "complex-key"],
)
def test_a_result_json_cannot_carry_fails_and_writes_nothing(result):
    out = io.StringIO()
    with pytest.raises(_Refused, match="GATE_RESULT_NOT_JSON"):
        write_result(result, fail=_refuse, code="GATE", stream=out)
    assert out.getvalue() == ""


def test_a_fail_that_returns_does_not_let_a_partial_result_out():
    out = io.StringIO()
    with pytest.raises(TypeError):
        write_result({"x": {1}}, fail=lambda code: None, code="GATE", stream=out)
    assert out.getvalue() == ""


def test_large_paths_are_written_whole():
    path = "/" + "/".join(["release-evidence-folder"] * 400)
    out = io.StringIO()
    write_result({"output_dir": path}, fail=_refuse, code="GATE", stream=out)
    assert json.loads(out.getvalue()) == {"output_dir": path}


# -- every gate's command line --------------------------------------------------


def _required(add_arguments):
    """Argv for every required option a gate's helper adds, valued ``x``."""
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    argv = []
    for action in parser._actions:
        if action.required and action.option_strings:
            argv += [action.option_strings[0], "x"]
    return argv


#: gate, argv of its ``verify`` branch, function that branch calls, error code
#: prefix, and whether a failure is returned as 2 (else raised).
GATES = [
    pytest.param(
        anchor,
        ["verify-recovery", "--witness-root", "w", "--witness-root-pin", "p",
         "--new-witness-root", "n", "--recovery-root", "r", "--recovery-root-pin", "q",
         "--anchor-output-dir", "a", "--recovery-output-dir", "o"],
        "verify_witness_root_recovery", "ARCHIVE_ANCHOR", False, id="anchor_archive_health",
    ),
    pytest.param(
        native,
        ["verify", "--output-dir", "o", "--bootstrap-root-sha256", "b",
         "--recovery-root-sha256", "r", "--attestation-root-sha256", "a"],
        "verify_native_archive", "NATIVE_ARCHIVE", False, id="archive_native_status_evidence",
    ),
    pytest.param(
        continuity,
        ["verify", *_required(continuity._common)],
        "verify_merkle_authority_continuity", "ARCHIVE_MERKLE_CONTINUITY", False,
        id="continue_archive_merkle_authority",
    ),
    pytest.param(
        governance, ["verify", "--bundle", "b"],
        "verify_governance_bundle", "GOVERNANCE", True, id="govern_release_history",
    ),
    pytest.param(
        trust,
        ["verify", "--output-dir", "o", "--sealed-dir", "s", "--bootstrap-root-sha256", "b"],
        "verify_delegated_output", "DELEGATION", True, id="maintain_release_trust",
    ),
    pytest.param(
        merkle,
        ["verify", "--output-dir", "o", *_required(merkle._common_args)],
        "verify_merkle_history", "ARCHIVE_MERKLE", False,
        id="verify_archive_merkle_transparency",
    ),
]

#: A result like a gate's: digests, a sequence, a path, nested and unsorted.
RESULT = {
    "sequence": 7,
    "chain_head_sha256": "ab" * 32,
    "output_dir": "/srv/release/evidence",
    "checks": {"signatures": True, "fresh": False},
}


@pytest.mark.parametrize(("gate", "argv", "function", "code", "returns_two"), GATES)
def test_each_gate_prints_its_verified_result(
    gate, argv, function, code, returns_two, monkeypatch, capsys
):
    monkeypatch.setattr(gate, function, lambda **kwargs: dict(RESULT))
    assert gate.main(argv) == 0
    out = capsys.readouterr().out
    assert out == json.dumps(RESULT, sort_keys=True, separators=(",", ":")) + "\n"
    assert json.loads(out) == RESULT


@pytest.mark.parametrize(("gate", "argv", "function", "code", "returns_two"), GATES)
def test_a_result_json_cannot_carry_fails_the_gate_with_nothing_printed(
    gate, argv, function, code, returns_two, monkeypatch, capsys
):
    monkeypatch.setattr(gate, function, lambda **kwargs: {"keys": {"a", "b"}})
    if returns_two:
        assert gate.main(argv) == 2
    else:
        with pytest.raises(RuntimeError, match=f"{code}_RESULT_NOT_JSON"):
            gate.main(argv)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(("gate", "argv", "function", "code", "returns_two"), GATES)
def test_a_failed_verification_prints_nothing(
    gate, argv, function, code, returns_two, monkeypatch, capsys
):
    def refused(**kwargs):
        gate._fail(f"{code}_REFUSED_FOR_TEST")

    monkeypatch.setattr(gate, function, refused)
    if returns_two:
        assert gate.main(argv) == 2
    else:
        with pytest.raises(RuntimeError, match=f"{code}_REFUSED_FOR_TEST"):
            gate.main(argv)
    assert capsys.readouterr().out == ""
