"""
Tests for tools/meson_features_sweep.py and the invariants of the vendored module.

No Meson, network or build: the sweep's commands go through a fake runner,
and the repository checks read files only.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TOOL = HERE.parent / "tools" / "meson_features_sweep.py"
SPEC = importlib.util.spec_from_file_location("meson_features_sweep", TOOL)
assert SPEC is not None and SPEC.loader is not None
M = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = M
SPEC.loader.exec_module(M)
REPO = M.REPO
PACKAGE = REPO / "scikitplot" / "_build_utils" / "_meson_features"


def fake_runner(fail_at=None, meson_version="1.12.1"):
    calls = []

    def run(argv, env=None):
        calls.append(list(argv))
        if argv[0] == "uv":
            step = "venv" if argv[1] == "venv" else "install"
        elif argv[-1] == "--version":
            return subprocess.CompletedProcess(argv, 0, stdout=meson_version + "\n", stderr="")
        elif argv[1:2] == ["setup"]:
            step = "setup"
        elif argv[1:2] == ["compile"]:
            step = "compile"
        else:
            step = "features"
        if step == fail_at:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="boom: line 1\nTypeError: missing 'env'\n")
        out = "Message: multi_targets: ok\n" if step == "setup" else ""
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    run.calls = calls
    return run


class TestRequirement:
    def test_minor_and_exact(self):
        assert M.requirement("1.10") == "meson==1.10.*"
        assert M.requirement("1.10.2") == "meson==1.10.2"

    def test_latest_is_the_newest_release(self):
        assert M.requirement("latest") == "meson"

    @pytest.mark.parametrize("bad", ["1", "1.x", ">=1.10", "1.10; rm -rf /", "", "Latest", "latest; x", "newest"])
    def test_refuses_other_forms(self, bad):
        with pytest.raises(ValueError):
            M.requirement(bad)


class TestHarness:
    def test_writes_project_from_the_repository(self, tmp_path):
        dest = M.write_harness(tmp_path / "h")
        text = (dest / "meson.build").read_text(encoding="utf-8")
        assert "import('features')" in text and "subdir('meson_cpu')" in text
        assert "multi_targets(" in text and "X86_V3" in text
        assert (dest / "meson_cpu" / "meson.build").is_file()
        assert (dest / M.CHECKS / "cpu_avx512_icl.c").is_file()
        assert (dest / "meson.options").is_file()

    def test_refuses_existing_destination(self, tmp_path):
        (tmp_path / "h").mkdir()
        with pytest.raises(FileExistsError):
            M.write_harness(tmp_path / "h")


class TestSweep:
    def test_all_steps_pass(self, tmp_path):
        runner = fake_runner()
        report = M.run(["1.10", "1.12"], PACKAGE, tmp_path / "w", runner=runner)
        assert report["ok"] and [r["status"] for r in report["results"]] == ["PASS", "PASS"]
        assert report["results"][0]["installed"] == "1.12.1"
        assert report["results"][0]["messages"] == ["multi_targets: ok"]
        installs = [c for c in runner.calls if c[:3] == ["uv", "pip", "install"]]
        assert [c[-2] for c in installs] == ["meson==1.10.*", "meson==1.12.*"]
        installer = [c for c in runner.calls if c[-2:-1] and c[-2].endswith("install_meson_features.py")]
        assert installer and installer[0][-1] == str(PACKAGE.resolve())

    @pytest.mark.parametrize("step", ["venv", "install", "features", "setup", "compile"])
    def test_failing_step_is_named_with_its_tail(self, tmp_path, step):
        report = M.run(["1.9"], PACKAGE, tmp_path / "w", runner=fake_runner(fail_at=step))
        result = report["results"][0]
        assert not report["ok"] and result["status"] == "FAIL" and result["step"] == step
        assert result["tail"][-1] == "TypeError: missing 'env'"

    def test_workdir_safety(self, tmp_path):
        foreign = tmp_path / "foreign"
        foreign.mkdir()
        (foreign / "keep.txt").write_text("x", encoding="utf-8")
        with pytest.raises(ValueError, match="not created by this tool"):
            M.run(["1.12"], PACKAGE, foreign, runner=fake_runner())
        assert (foreign / "keep.txt").is_file()
        M.run(["1.12"], PACKAGE, tmp_path / "w", runner=fake_runner())
        M.run(["1.12"], PACKAGE, tmp_path / "w", runner=fake_runner())  # its own: reused

    def test_bad_inputs(self, tmp_path):
        with pytest.raises(ValueError):
            M.run(["one"], PACKAGE, tmp_path / "w", runner=fake_runner())
        with pytest.raises(ValueError, match="not a package"):
            M.run(["1.12"], tmp_path, tmp_path / "w", runner=fake_runner())

    def test_cli_json_and_exit_status(self, tmp_path, monkeypatch, capsys):
        real_run = M.run
        monkeypatch.setattr(
            M, "run", lambda specs, package, workdir, python: real_run(
                specs, package, workdir, python, runner=fake_runner(fail_at="setup")
            )
        )
        argv = ["run", "--package", str(PACKAGE), "--workdir", str(tmp_path / "w")]
        assert M.main([*argv, "--meson", "1.9", "--json"]) == 1
        assert json.loads(capsys.readouterr().out)["results"][0]["step"] == "setup"
        assert M.main([*argv, "--meson", "x"]) == 2

    def test_tool_imports_nothing_from_scikitplot(self):
        assert not any(name.startswith("scikitplot") for name in M.__dict__)


class TestRepositoryInvariants:
    """What the vendoring PR establishes, checked on the committed tree."""

    def test_meson_floor_is_the_same_everywhere(self):
        floors = set()
        floors |= set(re.findall(r'"meson>=([0-9.]+)"', (REPO / "pyproject.toml").read_text(encoding="utf-8")))
        floors |= set(re.findall(r"^meson>=([0-9.]+)", (REPO / "requirements" / "build.txt").read_text(encoding="utf-8"), re.M))
        floors |= set(re.findall(r"meson_version: '>= ([0-9.]+)'", (REPO / "meson.build").read_text(encoding="utf-8")))
        # import('features') needs Meson 1.10 (sweep: 1.5-1.9 fail in has_multi_arguments).
        assert floors == {"1.10.0"}

    def test_vendored_copy_is_inert_outside_meson(self):
        namespace = {"__package__": "scikitplot._build_utils._meson_features", "__name__": "x"}
        exec(compile((PACKAGE / "__init__.py").read_text(encoding="utf-8"), "__init__.py", "exec"), namespace)
        assert "initialize" not in namespace and "Module" not in namespace

    def test_vendored_copy_is_locked_and_has_no_local_fallbacks(self):
        lock = json.loads((PACKAGE / "vendor.lock.json").read_text(encoding="utf-8"))
        assert lock["repository"] == "https://github.com/numpy/meson.git"
        assert re.fullmatch(r"[0-9a-f]{40}", lock["commit_hash"])
        assert not (PACKAGE / "decorators.py").exists()
        assert (PACKAGE / "COPYING").is_file()
        for name in ("__init__.py", "feature.py", "module.py", "utils.py"):
            assert (PACKAGE / name).read_text(encoding="utf-8").startswith("# fmt: off\n")
