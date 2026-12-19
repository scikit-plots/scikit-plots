"""
``_hf_spaces_proxy/gate.py``: release gates start inside their package, hermetically.

Notes
-----
**Developer.** Every check runs ``gate.py`` in a fresh ``python -I`` process
from an unrelated working directory, as a release operator would. The
failure-path checks use a throw-away proxy folder (``gate.py`` copied next to
a stub ``security`` package), so no real gate is edited.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from .._paths import RUNTIME_ROOT

PROXY = RUNTIME_ROOT / "_hf_spaces_proxy"
GATE = PROXY / "gate.py"


def _run(gate: Path, *args: str, cwd: Path, env=None):
    return subprocess.run(
        [sys.executable, "-I", str(gate), *args],
        cwd=cwd, env=env, capture_output=True, encoding="utf-8", timeout=120, check=False,
    )  # fmt: skip


def _gates() -> list[str]:
    names = []
    for package in ("security", "ci"):
        for path in sorted((PROXY / package).glob("[a-z]*.py")):
            if 'if __name__ == "__main__":' in path.read_text(encoding="utf-8"):
                names.append(f"{package}.{path.stem}")
    return names


def test_list_names_every_gate_with_a_main_block(tmp_path):
    done = _run(GATE, "--list", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == _gates()
    assert "security.verify_release_gate" in done.stdout.split()


@pytest.mark.parametrize("name", _gates())
def test_every_gate_starts_in_a_fresh_isolated_process(tmp_path, name):
    # A module in the working directory and on PYTHONPATH must not be seen:
    # -I drops both, and the bootstrap adds nothing to sys.path.
    (tmp_path / "source_tree.py").write_text("raise RuntimeError('shadow')\n", encoding="utf-8")
    (tmp_path / "verify_release_evidence.py").write_text("raise RuntimeError('shadow')\n", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    done = _run(GATE, name, "--help", cwd=tmp_path, env=env)
    assert done.returncode == 0, done.stderr
    assert "shadow" not in done.stderr


@pytest.mark.parametrize(
    "name",
    ["os.path", "tests.test_gate", "security", "security.Bad", "security._private",
     "security.no_such_gate", "security.verify_release_gate.x", "../security.x",
     "security.source_tree;rm"],
)  # fmt: skip
def test_names_outside_the_gate_packages_are_refused(tmp_path, name):
    done = _run(GATE, name, cwd=tmp_path)
    assert done.returncode == 2
    assert "not a runnable gate" in done.stderr


def test_usage_without_a_name(tmp_path):
    assert _run(GATE, cwd=tmp_path).returncode == 2
    assert _run(GATE, "--help", cwd=tmp_path).returncode == 0


def _stub_proxy(tmp_path: Path, sibling: str) -> Path:
    proxy = tmp_path / "proxy"
    (proxy / "security").mkdir(parents=True)
    shutil.copy2(GATE, proxy / "gate.py")
    (proxy / "__init__.py").write_text("", encoding="utf-8")
    (proxy / "security" / "__init__.py").write_text("", encoding="utf-8")
    (proxy / "security" / "sibling.py").write_text(sibling, encoding="utf-8")
    (proxy / "security" / "stage.py").write_text(
        "import json, sys\n"
        "from . import sibling\n"
        "if __name__ == '__main__':\n"
        "    print(json.dumps({'name': __spec__.name, 'argv': sys.argv[1:],\n"
        "                      'path': sys.path, 'value': sibling.VALUE}))\n"
        "    raise SystemExit(int(sys.argv[1]) if sys.argv[1:] else 0)\n",
        encoding="utf-8",
    )
    return proxy / "gate.py"


def test_a_gate_runs_as_a_package_module_and_keeps_its_exit_status(tmp_path):
    gate = _stub_proxy(tmp_path, "VALUE = 7\n")
    done = _run(gate, "security.stage", "3", cwd=tmp_path)
    assert done.returncode == 3, done.stderr
    report = json.loads(done.stdout)
    assert report["name"] == "_hf_spaces_proxy.security.stage"
    assert report["argv"] == ["3"] and report["value"] == 7
    # Nothing the bootstrap could resolve the proxy by is on sys.path.
    proxy = gate.parent.resolve()
    assert not any(Path(p or ".").resolve() in (proxy, proxy.parent, tmp_path) for p in report["path"])


def test_a_sibling_that_fails_to_import_fails_the_gate_with_its_own_error(tmp_path):
    gate = _stub_proxy(tmp_path, "raise RuntimeError('sibling broke at import')\n")
    done = _run(gate, "security.stage", cwd=tmp_path)
    assert done.returncode != 0
    assert "RuntimeError: sibling broke at import" in done.stderr
    # No fallback ran: the gate never reached its body.
    assert done.stdout == ""


def test_a_gate_run_as_a_bare_file_does_not_fall_back(tmp_path):
    done = subprocess.run(
        [sys.executable, "-I", str(PROXY / "security" / "verify_release_gate.py"), "--help"],
        cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode != 0
    assert "relative import" in done.stderr


def test_register_refuses_a_name_already_taken(tmp_path):
    gate = _stub_proxy(tmp_path, "VALUE = 1\n")
    code = (
        "import importlib.util, sys, types\n"
        "sys.modules['_hf_spaces_proxy'] = types.ModuleType('_hf_spaces_proxy')\n"
        "sys.modules['_hf_spaces_proxy'].__path__ = ['/elsewhere']\n"
        f"spec = importlib.util.spec_from_file_location('g', {str(gate)!r})\n"
        "g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)\n"
        "try:\n    g.register()\nexcept ImportError as exc:\n    print('refused:', exc)\n"
        "g.main(['security.stage'])\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path,
                          capture_output=True, encoding="utf-8", timeout=120, check=False)
    assert "refused:" in done.stdout and "already imported" in done.stdout
    assert "already imported" in done.stderr  # main() refuses too
