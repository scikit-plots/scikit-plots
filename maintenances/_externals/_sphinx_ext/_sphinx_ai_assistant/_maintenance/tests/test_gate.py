# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
The release-gate bootstrap: gates start inside their package, hermetically.

``../../_hf_spaces_proxy/gate.py`` joins the runtime proxy folder
(``scikitplot/.../_hf_spaces_proxy``) and its maintenance mirror into one
package, ``_hf_spaces_proxy``, and starts one gate in it.

Notes
-----
**Developer.** Every check runs ``gate.py`` in a fresh ``python -I`` process
from an unrelated working directory, as a release operator would. The
failure-path checks use a throw-away checkout (``gate.py`` copied under
``maintenances/`` and a stub proxy under ``scikitplot/``), so no real gate is
edited. These tests need only the standard library and pytest, as CI's
maintenance-test job provides: nothing here imports a real gate. That every
real gate starts through the bootstrap is checked with the proxy's own tests
(``tests/_hf_spaces_proxy/test___init__.py``), where its dependencies are
installed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import importlib.util

import pytest

GATE = Path(__file__).resolve().parents[2] / "_hf_spaces_proxy" / "gate.py"
_SPEC = importlib.util.spec_from_file_location("_gate_under_test", GATE)
gate_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate_module)
#: The real runtime proxy folder, as the bootstrap finds it.
PROXY = gate_module.runtime_folder()
#: The stub checkout's path from ``scikitplot/`` (and ``maintenances/``) to the proxy.
_STUB = Path("_x", "_hf_spaces_proxy")


def _run(gate: Path, *args: str, cwd: Path, env=None):
    return subprocess.run(
        [sys.executable, "-I", str(gate), *args],
        cwd=cwd, env=env, capture_output=True, encoding="utf-8", timeout=120, check=False,
    )  # fmt: skip


def _gates() -> list[str]:
    """Read independently of the bootstrap: each ``__main__`` module of either folder."""
    names = []
    for package in ("security", "ci"):
        stems = set()
        for folder in (PROXY, GATE.parent):
            if (folder / package / "__init__.py").is_file():
                stems.update(
                    path.stem
                    for path in sorted((folder / package).glob("[a-z]*.py"))
                    if 'if __name__ == "__main__":' in path.read_text(encoding="utf-8")
                )
        names += [f"{package}.{stem}" for stem in sorted(stems)]
    return names


def test_list_names_every_gate_with_a_main_block(tmp_path):
    done = _run(GATE, "--list", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == _gates()
    assert "security.verify_release_gate" in done.stdout.split()


def test_the_package_is_the_runtime_folder_then_this_mirror():
    assert gate_module.folders() == [PROXY, GATE.parent]
    assert (PROXY / "_space" / "__init__.py").is_file()
    assert gate_module.overlap(gate_module.folders()) == []


def test_a_stray_module_on_pythonpath_or_in_the_cwd_is_not_seen(tmp_path):
    # -I drops both, and the bootstrap adds nothing to sys.path.
    gate = _stub_proxy(tmp_path, "VALUE = 5\n")
    (tmp_path / "sibling.py").write_text("raise RuntimeError('shadow')\n", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    done = _run(gate, "security.stage", cwd=tmp_path, env=env)
    assert done.returncode == 0, done.stderr
    assert "shadow" not in done.stderr and json.loads(done.stdout)["value"] == 5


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


def _stub_checkout(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A checkout: ``(gate, runtime folder, maintenance folder)``."""
    runtime = tmp_path / "co" / "scikitplot" / _STUB
    maintenance = tmp_path / "co" / "maintenances" / _STUB
    (runtime / "_space").mkdir(parents=True)
    maintenance.mkdir(parents=True)
    (runtime / "__init__.py").write_text("", encoding="utf-8")
    (runtime / "_space" / "__init__.py").write_text("VALUE = 11\n", encoding="utf-8")
    shutil.copy2(GATE, maintenance / "gate.py")
    return maintenance / "gate.py", runtime, maintenance


def _stub_proxy(tmp_path: Path, sibling: str) -> Path:
    gate, proxy, _ = _stub_checkout(tmp_path)
    (proxy / "security").mkdir(parents=True)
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
    return gate


def test_a_gate_runs_as_a_package_module_and_keeps_its_exit_status(tmp_path):
    gate = _stub_proxy(tmp_path, "VALUE = 7\n")
    done = _run(gate, "security.stage", "3", cwd=tmp_path)
    assert done.returncode == 3, done.stderr
    report = json.loads(done.stdout)
    assert report["name"] == "_hf_spaces_proxy.security.stage"
    assert report["argv"] == ["3"] and report["value"] == 7
    # Nothing the bootstrap could resolve the proxy by is on sys.path.
    folders = (gate.parent.resolve(), (tmp_path / "co" / "scikitplot" / _STUB).resolve())
    assert not any(
        Path(p or ".").resolve() in (*folders, *(f.parent for f in folders), tmp_path)
        for p in report["path"]
    )


def test_a_gate_kept_in_the_maintenance_folder_imports_the_runtime_space(tmp_path):
    """One package, two folders: the gate is maintenance-only, ``_space`` is the Space's."""
    gate, runtime, maintenance = _stub_checkout(tmp_path)
    (maintenance / "ci").mkdir()
    (maintenance / "ci" / "__init__.py").write_text("", encoding="utf-8")
    (maintenance / "ci" / "probe.py").write_text(
        "import json\n"
        "from .. import _space\n"
        "if __name__ == '__main__':\n"
        "    print(json.dumps({'value': _space.VALUE, 'space': _space.__file__}))\n",
        encoding="utf-8",
    )
    assert _run(gate, "--list", cwd=tmp_path).stdout.split() == ["ci.probe"]
    done = _run(gate, "ci.probe", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["value"] == 11
    assert Path(report["space"]).resolve() == (runtime / "_space" / "__init__.py").resolve()


def test_a_module_in_both_folders_is_refused(tmp_path):
    gate = _stub_proxy(tmp_path, "VALUE = 1\n")
    copy = gate.parent / "security"
    copy.mkdir()
    (copy / "__init__.py").write_text("", encoding="utf-8")
    done = _run(gate, "security.stage", cwd=tmp_path)
    assert done.returncode != 0
    assert "security exist in both" in done.stderr
    assert done.stdout == ""


def test_outside_a_checkout_nothing_runs_and_it_says_why(tmp_path):
    alone = tmp_path / "alone"
    alone.mkdir()
    shutil.copy2(GATE, alone / "gate.py")
    for args in (["--list"], ["security.verify_release_gate"]):
        done = _run(alone / "gate.py", *args, cwd=tmp_path)
        assert done.returncode == 2
        assert "not inside a source checkout" in done.stderr


def test_a_mirror_that_is_not_the_proxy_is_refused(tmp_path):
    gate, runtime, _ = _stub_checkout(tmp_path)
    shutil.rmtree(runtime / "_space")
    done = _run(gate, "--list", cwd=tmp_path)
    assert done.returncode == 2
    assert "is not the proxy's runtime folder" in done.stderr


def test_a_sibling_that_fails_to_import_fails_the_gate_with_its_own_error(tmp_path):
    gate = _stub_proxy(tmp_path, "raise RuntimeError('sibling broke at import')\n")
    done = _run(gate, "security.stage", cwd=tmp_path)
    assert done.returncode != 0
    assert "RuntimeError: sibling broke at import" in done.stderr
    # No fallback ran: the gate never reached its body.
    assert done.stdout == ""


def test_a_gate_run_as_a_bare_file_does_not_fall_back(tmp_path):
    done = subprocess.run(
        [sys.executable, "-I", str(GATE.parent / "security" / "verify_release_gate.py"), "--help"],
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
