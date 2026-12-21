#!/usr/bin/env python3
"""
Configure and build scikit-plots' CPU-feature setup with several stock Meson versions.

Why this exists
---------------
``import('features')`` is not part of stock Meson: it is NumPy's module
(``mesonbuild/modules/features`` in numpy/meson), copied by scikit-plots to
``scikitplot/_build_utils/_meson_features`` and installed into the active
Meson by ``install_meson_features.py`` at configure time. The module reaches
into Meson internals (compiler checks, build targets), which change between
Meson releases, while ``pyproject.toml`` accepts any ``meson>=1.5.0``. Whether
a given copy of the module works with a given Meson is therefore a question
for a build, not for reading the code; this tool asks it.

For each requested Meson version it creates a fresh environment, installs
that Meson and ninja, installs the module with the repository's own
``install_meson_features.py``, and runs ``meson setup`` and ``meson compile``
on a small project made of the repository's ``meson_cpu/`` (which calls
``features.new``, ``test`` and ``implicit_c`` for every architecture) plus one
``multi_targets`` dispatch target on x86-64 (compiled with each target's
flags).

Usage
-----
::

    python -B maintenances/_build_utils/_maintenance/tools/meson_features_sweep.py \\
        run --package scikitplot/_build_utils/_meson_features \\
        --meson 1.5 1.8 1.11 1.12 --workdir /tmp/sweep [--python 3.12] [--json]
    python -B .../meson_features_sweep.py harness DEST     # write the project only

``--meson 1.5`` installs ``meson==1.5.*`` (the newest 1.5 release);
``--meson latest`` installs the newest release (no pre-releases), so a run
on a schedule meets each new Meson as it comes out. Exit
status: 0 when every version configures and builds, 1 when one fails, 2 on
bad arguments. Needs ``uv``, a C/C++ compiler and network access to PyPI.

Notes
-----
User note
    A failing version means the module, as given by ``--package``, does not
    work with that Meson; the report shows the last lines of the failing
    step.

Developer note
    Standard library only, no import of ``scikitplot``. Commands go through
    one ``runner`` callable, so the tests replace it and need neither Meson
    nor network. The work directory is created by this tool and marked; an
    existing directory without the marker is refused, never deleted.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

REPORT_VERSION = 1
MARKER = ".meson-features-sweep"
REPO = Path(__file__).resolve().parents[4]
INSTALLER = Path("scikitplot") / "_build_utils" / "install_meson_features.py"
#: Feature-test C sources that meson_cpu/ names relative to the project root.
CHECKS = Path("scikitplot") / "_core" / "src" / "_simd" / "checks"
_SPEC = re.compile(r"^\d+\.\d+(\.\d+)?$")

#: The harness's root meson.build. meson_cpu/ defines CPU_FEATURES; on x86-64
#: one multi_targets() call compiles a dispatch source for X86_V3 (AVX2
#: level) and X86_V2 (SSE4.2 level), the levels meson_cpu/x86 defines.
ROOT_MESON = """\
project('meson-features-harness', 'c', 'cpp', meson_version: '>=1.5.0')
cc = meson.get_compiler('c')
cpp = meson.get_compiler('cpp')
py = import('python').find_installation(pure: false)  # meson_cpu installs into it
mod_features = import('features')
subdir('meson_cpu')
if host_machine.cpu_family() == 'x86_64' and not get_option('disable-optimization')
  harness_targets = mod_features.multi_targets(
    'harness.dispatch.h', 'harness.dispatch.c',
    dispatch: [CPU_FEATURES['X86_V3'], CPU_FEATURES['X86_V2']],
    baseline: [],
    prefix: 'HARNESS_',
  )
  message('multi_targets: ok')
else
  message('multi_targets: skipped on ' + host_machine.cpu_family())
endif
"""
#: Compiled once per dispatch target; defines nothing that could clash.
DISPATCH_SOURCE = "typedef int harness_unused;\n"


def requirement(spec: str) -> str:
    """
    Return the pip requirement for a version spec.

    ``"1.5"`` -> ``"meson==1.5.*"``; ``"1.5.0"`` -> ``"meson==1.5.0"``;
    ``"latest"`` -> ``"meson"`` (the newest release; the result line shows
    which one was installed).

    Raises
    ------
    ValueError
        For anything else.
    """
    if spec == "latest":
        return "meson"
    if not _SPEC.match(spec):
        raise ValueError(f"meson version must look like 1.5, 1.5.0 or latest, got {spec!r}")
    return f"meson=={spec}" + (".*" if spec.count(".") == 1 else "")


def write_harness(dest: Path, repo: Path = REPO) -> Path:
    """
    Write the harness project to ``dest`` (created; must not exist).

    Returns
    -------
    Path
        ``dest``.
    """
    dest = Path(dest)
    dest.mkdir(parents=True)
    shutil.copytree(repo / "meson_cpu", dest / "meson_cpu")
    # meson_cpu/ reads its feature-test sources from the project root.
    shutil.copytree(repo / CHECKS, dest / CHECKS)
    shutil.copyfile(repo / "meson.options", dest / "meson.options")
    (dest / "meson.build").write_text(ROOT_MESON, encoding="utf-8")
    (dest / "harness.dispatch.c").write_text(DISPATCH_SOURCE, encoding="utf-8")
    return dest


def _default_runner(argv: Sequence[str], env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess:
    return subprocess.run(list(argv), capture_output=True, text=True, env=env, check=False)


def _tail(done: subprocess.CompletedProcess, lines: int = 15) -> List[str]:
    text = (done.stdout or "") + (done.stderr or "")
    return [line for line in text.splitlines() if line.strip()][-lines:]


def _bin(venv: Path, name: str) -> str:
    folder = "Scripts" if os.name == "nt" else "bin"
    suffix = ".exe" if os.name == "nt" else ""
    return str(venv / folder / f"{name}{suffix}")


def sweep_one(
    spec: str,
    package: Path,
    harness: Path,
    workdir: Path,
    python: str = "3.12",
    runner: Callable = _default_runner,
    repo: Path = REPO,
) -> dict:
    """
    Install one Meson, install the module, configure and build the harness.

    Returns
    -------
    dict
        ``{"meson": spec, "installed": version or None, "status": "PASS" |
        "FAIL", "step": failing step or None, "tail": [...], "messages": [...]}``.
    """
    venv = workdir / f"venv-{spec}"
    build = workdir / f"build-{spec}"
    result = {"meson": spec, "installed": None, "status": "FAIL", "step": None, "tail": [], "messages": []}
    env = dict(os.environ)
    env["PATH"] = str(Path(_bin(venv, "python")).parent) + os.pathsep + env.get("PATH", "")
    env.pop("VIRTUAL_ENV", None)
    steps = [
        ("venv", ["uv", "venv", "-q", "-p", python, str(venv)]),
        ("install", ["uv", "pip", "install", "-q", "-p", _bin(venv, "python"), requirement(spec), "ninja"]),
        ("features", [_bin(venv, "python"), str(repo / INSTALLER), str(package)]),
        ("setup", [_bin(venv, "meson"), "setup", str(build), str(harness)]),
        ("compile", [_bin(venv, "meson"), "compile", "-C", str(build)]),
    ]
    for name, argv in steps:
        done = runner(argv, env=env)
        if name == "install" and done.returncode == 0:
            version = runner([_bin(venv, "meson"), "--version"], env=env)
            result["installed"] = (version.stdout or "").strip() or None
        if name == "setup":
            result["messages"] = [
                line.split("Message:", 1)[1].strip()
                for line in (done.stdout or "").splitlines()
                if "Message:" in line and "multi_targets" in line
            ]
        if done.returncode != 0:
            result["step"] = name
            result["tail"] = _tail(done)
            return result
    result["status"] = "PASS"
    return result


def run(specs: Sequence[str], package: Path, workdir: Path, python: str = "3.12",
        runner: Callable = _default_runner, repo: Path = REPO) -> dict:
    """
    Sweep every version; return the report.

    Raises
    ------
    ValueError
        For a bad version spec, a missing package, or a work directory that
        exists and was not made by this tool.
    """
    for spec in specs:
        requirement(spec)
    package = Path(package).resolve()
    if not (package / "__init__.py").is_file():
        raise ValueError(f"{package}: not a package (no __init__.py)")
    workdir = Path(workdir)
    if workdir.exists():
        if any(workdir.iterdir()) and not (workdir / MARKER).is_file():
            raise ValueError(f"{workdir} exists and was not created by this tool; refusing to use it")
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    (workdir / MARKER).write_text("meson_features_sweep work directory; safe to delete\n", encoding="utf-8")
    harness = write_harness(workdir / "harness", repo)
    results = [sweep_one(s, package, harness, workdir, python, runner, repo) for s in specs]
    return {
        "version": REPORT_VERSION,
        "package": str(package),
        "machine": platform.machine(),
        "ok": all(r["status"] == "PASS" for r in results),
        "results": results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; return the exit status."""
    parser = argparse.ArgumentParser(prog="meson_features_sweep.py", description=__doc__.split("\n\n")[0].strip())
    sub = parser.add_subparsers(dest="command", required=True)
    rn = sub.add_parser("run", help="install each Meson and configure/build the harness")
    rn.add_argument("--package", type=Path, required=True)
    rn.add_argument("--meson", nargs="+", required=True, metavar="X.Y[.Z]|latest")
    rn.add_argument("--workdir", type=Path, required=True)
    rn.add_argument("--python", default="3.12")
    rn.add_argument("--json", action="store_true")
    hs = sub.add_parser("harness", help="write the harness project only")
    hs.add_argument("dest", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "harness":
            print(write_harness(args.dest))
            return 0
        report = run(args.meson, args.package, args.workdir, args.python)
    except (ValueError, FileExistsError) as exc:
        print(f"meson_features_sweep.py: error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for r in report["results"]:
            line = f"{r['status']:4}  meson {r['meson']:7} ({r['installed'] or '-'})"
            if r["status"] != "PASS":
                line += f"  failed at {r['step']}"
            print(line + ("  " + "; ".join(r["messages"]) if r["messages"] else ""))
            for tail in r["tail"]:
                print("      " + tail)
        print("sweep=" + ("PASS" if report["ok"] else "FAIL"))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
