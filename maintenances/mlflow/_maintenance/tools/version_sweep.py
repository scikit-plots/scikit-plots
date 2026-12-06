#!/usr/bin/env python3
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Measure which MLflow releases work with ``scikitplot.mlflow``.

For each requested MLflow version, create a fresh environment with ``uv``,
install that release with the dependencies available shortly after its
release date (``uv pip install --exclude-newer``), then run the
``scikitplot.mlflow`` unit tests and ``probe_security.py --live`` (a real
managed server, one logged parameter, teardown) against a stand-in.

Parameters
----------
versions : str, one or more
    MLflow versions, for example ``2.7.1 2.8.0 3.18.0``.
--root : path
    Directory with an importable ``scikitplot`` (a stand-in from
    ``python tools/maint_tools/submodule_check.py standin mlflow DEST
    --with-auto``).
--workdir : path, default: a new temporary folder
    Where the environments are created (one ``env-<version>`` each).
--python : str, default "3.11"
    Python version for ``uv venv``.
--days-after : int, default 14
    Dependencies uploaded up to this many days after the release are allowed.
--releases : path, optional
    The JSON of ``https://pypi.org/pypi/mlflow/json``, read instead of
    fetching it (offline or pinned runs).
--activate : flag
    Put each environment's ``bin`` (``Scripts`` on Windows) first on ``PATH``,
    as an activated environment does. Off by default: many IDEs and Jupyter
    kernels run an environment's Python without activating it.
--json : flag
    Print the report as JSON.

Notes
-----
**User notes.** Needs ``uv`` and network access to PyPI; each version takes
about one minute. Exit status is 0 when every version passes both checks.

**Developer notes.** Today's dependencies are not a fair test of an old
release: MLflow 3.0.1 allows any SQLAlchemy below 3, and a later SQLAlchemy
removed a class it imports, so its server fails for a reason unrelated to
scikit-plots. ``--exclude-newer`` (release date plus ``--days-after``) makes
each run reproducible and era-correct. The resulting floor is
``scikitplot.mlflow._compat._TESTED_MLFLOW_MIN``; scikit-plots declares no
install floor and warns below it instead. ``scikitplot`` is never imported
here; only subprocesses do.

Examples
--------
.. code-block:: bash

   python tools/maint_tools/submodule_check.py standin mlflow /tmp/mlsi --with-auto
   python maintenances/mlflow/_maintenance/tools/version_sweep.py \\
       --root /tmp/mlsi 2.7.1 2.8.0 3.0.1 3.18.0
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

logger = logging.getLogger("version_sweep")

PYPI_URL = "https://pypi.org/pypi/mlflow/json"
PROBE = Path(__file__).resolve().parent / "probe_security.py"
_VERSION_RE = re.compile(r"^[0-9]+(\.[0-9A-Za-z]+)*$")
_TIMEOUT = 1800


def release_dates(releases: Mapping[str, Any]) -> Dict[str, str]:
    """
    Map each version to the date (``YYYY-MM-DD``) of its first upload.

    Parameters
    ----------
    releases : mapping
        The ``releases`` object of the PyPI JSON: version to list of files,
        each with ``upload_time`` (ISO 8601).

    Returns
    -------
    dict
        Versions that have at least one file.
    """
    out = {}
    for version, files in releases.items():
        times = [f["upload_time"] for f in files or () if f.get("upload_time")]
        if times:
            out[version] = min(times)[:10]
    return out


def exclude_newer(release_date: str, days_after: int) -> str:
    """
    Return the ``--exclude-newer`` date: *release_date* plus *days_after*.

    Raises
    ------
    ValueError
        If the date is not ``YYYY-MM-DD`` or *days_after* is negative.
    """
    if days_after < 0:
        raise ValueError("days_after must be >= 0")
    day = dt.date.fromisoformat(release_date)
    return (day + dt.timedelta(days=days_after)).isoformat()


def plan(versions: Sequence[str], dates: Mapping[str, str], days_after: int) -> List[Dict[str, str]]:
    """
    One step per version, in the order given, each with its cut-off date.

    Raises
    ------
    ValueError
        Naming every version that is malformed or not on PyPI.
    """
    bad = [v for v in versions if not _VERSION_RE.match(v) or v not in dates]
    if bad:
        raise ValueError(f"unknown MLflow version(s): {', '.join(bad)}")
    return [
        {"version": v, "released": dates[v], "exclude_newer": exclude_newer(dates[v], days_after)}
        for v in dict.fromkeys(versions)
    ]


def summarize_pytest(output: str) -> str:
    """The last non-empty line of a ``pytest -q`` run (``N passed ...``)."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[-1] if lines else "(no output)"


def probe_verdict(output: str) -> Dict[str, str]:
    """
    Read ``probe_security.py --live`` output.

    Returns
    -------
    dict
        ``live`` (the benign live case's line, or ``"missing"``) and
        ``verdict`` (``GREEN``, ``RED`` or ``UNKNOWN``).
    """
    live = next((l.strip() for l in output.splitlines() if " live-benign" in l), "missing")
    verdict = next(
        (l.split("=", 1)[1].strip() for l in output.splitlines() if l.startswith("verdict=")),
        "UNKNOWN",
    )
    return {"live": live, "verdict": verdict}


def _env_bin(env: Path) -> Path:
    return env / ("Scripts" if os.name == "nt" else "bin")


def _run(cmd: Sequence[str], *, cwd: Optional[Path] = None, env: Optional[dict] = None) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 - fixed argument lists
        list(cmd), cwd=None if cwd is None else str(cwd), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        timeout=_TIMEOUT, check=False,
    )


def sweep_one(step: Mapping[str, str], *, root: Path, workdir: Path, python: str, activate: bool) -> Dict[str, Any]:
    """Create the environment, install, run the unit tests and the live probe."""
    env_dir = workdir / f"env-{step['version']}"
    record: Dict[str, Any] = dict(step)
    made = _run(["uv", "venv", "-q", "--clear", "-p", python, str(env_dir)])
    py = _env_bin(env_dir) / ("python.exe" if os.name == "nt" else "python")
    if made.returncode == 0:
        made = _run(["uv", "pip", "install", "-q", "-p", str(py), "--exclude-newer",
                     step["exclude_newer"], f"mlflow=={step['version']}", "pytest", "setuptools"])
    if made.returncode != 0:
        record.update(install="FAIL", detail=summarize_pytest(made.stdout), ok=False)
        return record
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    if activate:
        env["PATH"] = str(_env_bin(env_dir)) + os.pathsep + env.get("PATH", "")
    unit = _run([str(py), "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", os.devnull,
                 "--rootdir=.", "scikitplot/mlflow/tests"], cwd=root, env=env)
    live = _run([str(py), "-B", str(PROBE), "--root", str(root), "--live"], cwd=root, env=env)
    found = probe_verdict(live.stdout)
    record.update(
        install="ok",
        unit=summarize_pytest(unit.stdout),
        unit_ok=unit.returncode == 0,
        live=found["live"],
        live_ok=found["verdict"] == "GREEN",
    )
    record["ok"] = record["unit_ok"] and record["live_ok"]
    return record


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("versions", nargs="+", help="MLflow versions, e.g. 2.8.0 3.18.0")
    parser.add_argument("--root", required=True, type=Path, help="stand-in with scikitplot")
    parser.add_argument("--workdir", type=Path, default=None)
    parser.add_argument("--python", default="3.11")
    parser.add_argument("--days-after", type=int, default=14)
    parser.add_argument("--releases", type=Path, default=None, help="PyPI JSON for mlflow")
    parser.add_argument("--activate", action="store_true", help="put the env's bin first on PATH")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the sweep; exit 0 when every version passes, 1 otherwise, 2 on bad input."""
    args = _parser().parse_args(argv)
    try:
        if args.releases is not None:
            data = json.loads(args.releases.read_text(encoding="utf-8"))
        else:
            with urllib.request.urlopen(PYPI_URL, timeout=60) as response:  # noqa: S310 - fixed https URL
                data = json.load(response)
        steps = plan(args.versions, release_dates(data["releases"]), args.days_after)
    except (OSError, ValueError, KeyError) as exc:
        sys.stderr.write(f"version_sweep.py: {exc}\n")
        return 2
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="mlflow-sweep-"))
    records = [
        sweep_one(step, root=args.root.resolve(), workdir=workdir, python=args.python, activate=args.activate)
        for step in steps
    ]
    report = {"python": args.python, "days_after": args.days_after, "activate": args.activate,
              "records": records, "ok": all(r["ok"] for r in records)}
    if args.json:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    else:
        for r in records:
            if r["install"] != "ok":
                sys.stdout.write(f"{r['version']:9} install FAIL: {r['detail']}\n")
                continue
            sys.stdout.write(
                f"{r['version']:9} deps<={r['exclude_newer']}  unit: {r['unit']}  "
                f"live: {'GREEN' if r['live_ok'] else 'RED'}\n"
            )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
