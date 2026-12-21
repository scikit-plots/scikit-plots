#!/usr/bin/env python3
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Run the docstring examples of every first-party module, as a ratchet.

The examples in a docstring are documentation that can be executed, and
nothing else checks that they still work: pytest collects ``--doctest-rst``
files, not module doctests. This helper runs them and compares the result with
a committed baseline, so a change that breaks an example, or a new module whose
examples do not run, fails, while the modules that do not pass yet are listed
and only ever shrink.

Usage
-----
::

    python -B tools/maint_tools/doctest_ratchet.py scan  --python PY [--submodule NAME ...] [--json OUT]
    python -B tools/maint_tools/doctest_ratchet.py check --python PY [--changed-from REF] [--json OUT]
    python -B tools/maint_tools/doctest_ratchet.py write --python PY
    python -B tools/maint_tools/doctest_ratchet.py init  --python PY   # first baseline only

``scan`` prints each module's state. ``check`` exits 1 when a module has more
failing examples than the baseline allows (0 for a module not in it, so every
new module is checked from its first commit); with ``--strict`` also when the
baseline still lists a module, or a count, that has improved (run ``write``). ``write``
lowers the baseline to what passes now and never raises it; ``check`` reports
an improvement without failing unless ``--strict`` is given. ``init`` writes
the first baseline (it refuses to replace one): each failing module with its
count, and each module that cannot be imported there as ``null`` (pending,
count not measured), which ``check`` lets pass and ``write`` measures where
the module imports. ``--changed-from``
checks only the top-level submodules with files changed since that git ref.
``--results FILE`` makes ``init`` and ``write`` use a saved scan, such as the
one CI publishes, because the baseline is meant to be measured where it is
enforced: optional dependencies and versions change some counts.
Exit status: 0 clean, 1 findings, 2 usage or environment errors.

Notes
-----
**User notes.** Fix a module's examples, then run ``write``: its entry leaves
the baseline. An example that needs the network or an optional dependency
carries ``# doctest: +SKIP`` with the reason beside it. A module that cannot be
imported where the check runs (an optional dependency) is reported and left
alone, not counted as passing or failing.

**Developer notes.** Standard library only, and the package is never imported
here (lesson CI-12): each top-level submodule runs in its own child
interpreter (``--python``), so state an example leaves behind (a registry, a
global setting) stays inside that submodule. Every module runs in a fresh
temporary folder (an example that needs a file writes it) with
``ELLIPSIS | NORMALIZE_WHITESPACE`` and with network access disabled, so a
count does not depend on where it runs. Vendored code is excluded: a folder with a
``vendor.lock.json`` and the roots in the baseline's ``exclude`` (its examples
are its upstream's). Modules and submodules are processed in sorted order, so
two runs on the same tree give the same report. Python 3.8 and newer.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "scikitplot"
BASELINE = Path(__file__).resolve().parent / "doctest_baseline.json"
SCHEMA = 1
#: Seconds one submodule's child may take.
CHILD_TIMEOUT = 900

# --------------------------------------------------------------- the child
_CHILD = r'''
import contextlib, doctest, importlib, io, json, os, pkgutil, socket, sys, tempfile, warnings

def offline():
    # Every run is offline, so a count cannot depend on where it runs; an
    # example that needs the network carries ``# doctest: +SKIP``.
    def refuse(*args, **kwargs):
        raise OSError("network access is disabled while docstring examples run")
    socket.getaddrinfo = refuse
    socket.create_connection = refuse
    socket.socket.connect = refuse
    socket.socket.connect_ex = refuse

def run(submodule, skip, walk=True):
    warnings.simplefilter("ignore")
    out = {}
    finder = doctest.DocTestFinder(exclude_empty=True)
    flags = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
    try:
        top = importlib.import_module(submodule)
    except BaseException as exc:
        return {submodule: {"state": "import-error", "error": f"{type(exc).__name__}: {exc}"[:200]}}
    names = [submodule]
    if walk and hasattr(top, "__path__"):
        names += sorted(i.name for i in pkgutil.walk_packages(top.__path__, submodule + ".", onerror=lambda n: None))
    for name in names:
        leaf = name.rsplit(".", 1)[-1]
        # ``__main__`` is skipped: importing it runs the command line.
        if ".tests" in name or leaf.startswith("test") or leaf in ("conftest", "__main__") or any(name == s or name.startswith(s + ".") for s in skip):
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                module = importlib.import_module(name)
            tests = [t for t in finder.find(module, name) if t.examples]
        except BaseException as exc:
            out[name] = {"state": "import-error", "error": f"{type(exc).__name__}: {exc}"[:200]}
            continue
        if not tests:
            continue
        cwd = os.getcwd()
        runner = doctest.DocTestRunner(optionflags=flags)
        report = []
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    for test in sorted(tests, key=lambda t: t.name):
                        runner.run(test, out=report.append)
            finally:
                os.chdir(cwd)
        result = runner.summarize(verbose=False)
        out[name] = {"state": "ok" if result.failed == 0 else "fail", "failed": result.failed,
                     "attempted": result.attempted, "report": "".join(report)[-4000:]}
    return out

request = json.loads(sys.argv[1])
offline()
result = run(request["submodule"], request["skip"], request["walk"])
# A file, not stdout: whatever a module prints (at import or at exit) cannot
# corrupt the result.
with open(request["out"], "w", encoding="utf-8") as handle:
    json.dump(result, handle)
'''


def vendored(root: Path = ROOT, extra: Sequence[str] = (), package: str = PACKAGE) -> List[str]:
    """
    Return the dotted names of vendored packages, sorted.

    A folder under the package holding ``vendor.lock.json`` is vendored, and
    so is each dotted name in *extra* (the baseline's ``exclude``).
    """
    found = set(extra)
    for lock in sorted((root / package).rglob("vendor.lock.json")):
        found.add(".".join(lock.parent.relative_to(root).parts))
    return sorted(found)


def submodules(root: Path = ROOT, package: str = PACKAGE) -> List[str]:
    """Return the top-level submodules of the package (folders and modules), sorted."""
    names = []
    for entry in sorted((root / package).iterdir(), key=lambda e: e.name):
        if entry.name.startswith(("test", ".")) or entry.name in ("conftest.py", "__pycache__", "__main__.py"):
            continue
        if entry.is_dir() and (entry / "__init__.py").is_file():
            names.append(f"{package}.{entry.name}")
        elif entry.suffix == ".py" and entry.name != "__init__.py":
            names.append(f"{package}.{entry.stem}")
    return names


def run_submodule(python: str, submodule: str, skip: Sequence[str], cwd: Optional[Path] = None,
                  walk: bool = True) -> Dict[str, Any]:
    """
    Run *submodule*'s examples in a child interpreter; return ``{module: result}``.

    The child starts in *cwd* (default: the checkout's parent, so the package
    is imported as installed, never as an unbuilt source tree). With
    ``walk=False`` only *submodule* itself is run, not its children (the top
    package, whose children are their own units).
    """
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0")
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "result.json"
        request = json.dumps({"submodule": submodule, "skip": list(skip), "walk": walk, "out": str(out)})
        try:
            proc = subprocess.run(
                [python, "-B", "-c", _CHILD, request],
                capture_output=True, text=True, timeout=CHILD_TIMEOUT,
                cwd=str(cwd if cwd is not None else ROOT.parent), env=env,
            )
        except subprocess.TimeoutExpired:
            return {submodule: {"state": "error", "error": f"timed out after {CHILD_TIMEOUT} s"}}
        try:
            return json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["no output"]
            return {submodule: {"state": "error", "error": f"exit {proc.returncode}: {tail[0][:200]}"}}


def scan(python: str, only: Optional[Iterable[str]] = None, root: Path = ROOT,
         baseline: Optional[Dict[str, Any]] = None, package: str = PACKAGE,
         cwd: Optional[Path] = None) -> Dict[str, Any]:
    """
    Run the examples of every first-party module.

    Parameters
    ----------
    python : str
        Interpreter with the package importable.
    only : iterable of str or None
        Top-level submodules to run; ``None`` runs all.
    root : Path
        Repository checkout.
    baseline : dict or None
        Its ``exclude`` adds vendored roots.
    package : str
        Top-level package name under *root*.
    cwd : Path or None
        Folder the children start in (see :func:`run_submodule`).

    Returns
    -------
    dict
        ``{module: {"state": "ok" | "fail" | "import-error" | "error", ...}}``.
    """
    skip = vendored(root, (baseline or {}).get("exclude", []), package)
    chosen = submodules(root, package) if only is None else sorted(set(only))
    results: Dict[str, Any] = {}
    if only is None:  # the top package's own examples (``__init__.py``)
        results.update(run_submodule(python, package, skip, cwd, walk=False))
    for name in chosen:
        if any(name == s or name.startswith(s + ".") for s in skip):
            continue
        results.update(run_submodule(python, name, skip, cwd))
    return dict(sorted(results.items()))


# --------------------------------------------------------------- baseline
def load_baseline(path: Path = BASELINE) -> Dict[str, Any]:
    """Read and validate the baseline (``{"schema", "exclude", "pending"}``)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{path.name}: schema must be {SCHEMA}")
    pending = data.get("pending", {})
    def count_or_null(v: Any) -> bool:
        return v is None or (isinstance(v, int) and not isinstance(v, bool) and v > 0)
    if not isinstance(pending, dict) or not all(count_or_null(v) for v in pending.values()):
        raise ValueError(
            f"{path.name}: 'pending' maps a module to its positive count of failing examples,"
            " or to null (not measured yet)"
        )
    exclude = data.get("exclude", [])
    if not isinstance(exclude, list) or not all(isinstance(e, str) for e in exclude):
        raise ValueError(f"{path.name}: 'exclude' is a list of dotted names")
    return data


def compare(results: Dict[str, Any], baseline: Dict[str, Any], only: Optional[Iterable[str]] = None) -> Dict[str, List]:
    """
    Compare a scan with the baseline.

    Returns
    -------
    dict
        ``worse``: ``(module, failed, allowed)`` with more failures than the
        baseline allows; ``better``: ``(module, failed, allowed)`` the baseline
        overstates (``write`` lowers it); ``unmeasured``: ``(module, failed)``
        whose baseline count is ``null`` (``write`` records it);
        ``unknown``: ``(module, reason)`` that could not run here; ``gone``:
        pending modules no longer found.
    """
    pending = baseline.get("pending", {})
    scope = None if only is None else tuple(only)
    def in_scope(name: str) -> bool:
        return scope is None or any(name == s or name.startswith(s + ".") for s in scope)
    out: Dict[str, List] = {"worse": [], "better": [], "unmeasured": [], "unknown": [], "gone": []}
    for name, r in sorted(results.items()):
        allowed = pending.get(name, 0)
        if r["state"] in ("import-error", "error"):
            out["unknown"].append((name, r.get("error", "")))
            continue
        failed = r.get("failed", 0)
        if allowed is None:
            out["unmeasured"].append((name, failed))
        elif failed > allowed:
            out["worse"].append((name, failed, allowed))
        elif failed < allowed:
            out["better"].append((name, failed, allowed))
    out["gone"] = sorted(n for n in pending if in_scope(n) and n not in results)
    return out


def lowered(results: Dict[str, Any], baseline: Dict[str, Any], only: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Return the baseline with every count lowered to the scan's; nothing is raised."""
    report = compare(results, baseline, only)
    pending = dict(baseline.get("pending", {}))
    for name, failed, _allowed in report["better"]:
        if failed:
            pending[name] = failed
        else:
            pending.pop(name)
    for name, failed in report["unmeasured"]:
        if failed:
            pending[name] = failed
        else:
            pending.pop(name)
    for name in report["gone"]:
        pending.pop(name)
    return {**baseline, "pending": dict(sorted(pending.items()))}


def initial(results: Dict[str, Any], exclude: Sequence[str]) -> Dict[str, Any]:
    """Return a first baseline: failing modules with their counts, unimportable ones as ``null``."""
    pending: Dict[str, Any] = {}
    for name, r in sorted(results.items()):
        if r["state"] == "fail":
            pending[name] = r["failed"]
        elif r["state"] in ("import-error", "error"):
            pending[name] = None
    return {"schema": SCHEMA, "exclude": sorted(exclude), "pending": pending}


#: Files whose change makes ``--changed-from`` check every submodule.
SELF = ("tools/maint_tools/doctest_ratchet.py", "tools/maint_tools/doctest_baseline.json")


def changed_submodules(ref: str, root: Path = ROOT, package: str = PACKAGE) -> Optional[List[str]]:
    """
    Return the top-level submodules with files changed since *ref* (``git diff ref...HEAD``).

    Returns ``None`` (check everything) when the ratchet itself or its
    baseline changed (:data:`SELF`): a new rule or baseline must hold for all
    submodules, not only the ones a pull request touches.
    """
    diff = subprocess.run(["git", "diff", "--name-only", f"{ref}...HEAD"], cwd=root,
                          capture_output=True, text=True, check=True).stdout.split()
    if any(path in SELF for path in diff):
        return None
    found = set()
    known = set(submodules(root, package))
    for path in diff:
        parts = Path(path).parts
        if len(parts) >= 2 and parts[0] == package:
            name = f"{package}.{Path(parts[1]).stem}"
            if name in known:
                found.add(name)
    return sorted(found)


def _saved_results(path: Path) -> Dict[str, Any]:
    """Read the ``results`` of a ``--json`` file written by an earlier run."""
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, dict) or not all(isinstance(r, dict) and "state" in r for r in results.values()):
        raise ValueError(f"{path}: not a results file written by `check --json` or `scan --json`")
    return results


# --------------------------------------------------------------- command line
def _print_report(report: Dict[str, List]) -> None:
    for name, failed, allowed in report["worse"]:
        print(f"WORSE   {name}: {failed} failing example(s), {allowed} allowed")
    for name, failed, allowed in report["better"]:
        print(f"BETTER  {name}: {failed} failing example(s), baseline says {allowed}: run `write`")
    for name in report["gone"]:
        print(f"GONE    {name}: in the baseline but not found: run `write`")
    for name, failed in report["unmeasured"]:
        print(f"MEASURE {name}: {failed} failing example(s), baseline count not measured: run `write` here")
    for name, reason in report["unknown"]:
        print(f"SKIPPED {name}: cannot run here ({reason})")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description="Run every first-party module's docstring examples, as a ratchet.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("scan", "check", "write", "init"):
        p = sub.add_parser(name)
        p.add_argument("--python", default=sys.executable, help="interpreter with the package importable")
        p.add_argument("--baseline", type=Path, default=BASELINE)
        p.add_argument("--submodule", action="append", metavar="NAME", help="top-level submodule (repeatable)")
        p.add_argument("--json", type=Path, metavar="OUT", help="write the results as JSON")
        if name == "init":
            p.add_argument("--exclude", action="append", default=[], metavar="NAME",
                           help="vendored root without a vendor.lock.json (repeatable)")
        if name in ("init", "write"):
            p.add_argument("--results", type=Path, metavar="JSON",
                           help="use a saved scan (`check --json`, e.g. CI's artifact) instead of scanning here")
        if name == "check":
            p.add_argument("--baseline-out", type=Path, metavar="PATH",
                           help="also write the baseline lowered to this run's results (CI publishes it)")
        if name == "check":
            p.add_argument("--changed-from", metavar="REF", help="check only submodules changed since REF")
            p.add_argument("--strict", action="store_true", help="also fail when the baseline can be lowered")
    args = parser.parse_args(argv)
    if args.command == "init":
        if args.baseline.exists():
            print(f"doctest_ratchet: {args.baseline} exists; `init` writes the first baseline only", file=sys.stderr)
            return 2
        try:
            if args.results:
                results = _saved_results(args.results)
            else:
                results = scan(args.python, args.submodule, root=ROOT, baseline={"exclude": args.exclude}, package=PACKAGE)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(f"doctest_ratchet: {exc}", file=sys.stderr)
            return 2
        new = initial(results, args.exclude)
        args.baseline.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.baseline.name}: {len(new['pending'])} pending")
        return 0
    try:
        baseline = load_baseline(args.baseline)
        only = args.submodule
        if getattr(args, "changed_from", None):
            only = changed_submodules(args.changed_from, ROOT, PACKAGE)
            if only is None:
                print("the ratchet or its baseline changed: checking every submodule")
            elif not only:
                print("no first-party submodule changed: nothing to check")
                return 0
        if getattr(args, "results", None):
            results = _saved_results(args.results)
        else:
            results = scan(args.python, only, root=ROOT, baseline=baseline, package=PACKAGE)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"doctest_ratchet: {exc}", file=sys.stderr)
        return 2
    report = compare(results, baseline, only)
    if args.json:
        args.json.write_text(json.dumps({"results": results, "report": report}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    counts = {s: sum(r["state"] == s for r in results.values()) for s in ("ok", "fail", "import-error", "error")}
    if args.command == "scan":
        for name, r in results.items():
            print(f"{r['state']:13s} {name}" + (f"  ({r['failed']}/{r['attempted']})" if r["state"] == "fail" else ""))
        print(f"modules: {counts}")
        return 0
    if args.command == "write":
        new = lowered(results, baseline, only)
        args.baseline.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.baseline.name}: {len(new['pending'])} pending (was {len(baseline.get('pending', {}))})")
        return 0
    if args.baseline_out:
        new = lowered(results, baseline, only)
        args.baseline_out.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    _print_report(report)
    worse = report["worse"]
    stale = report["better"] or report["gone"]
    print(f"modules: {counts}; worse: {len(worse)}, baseline to lower: {len(report['better']) + len(report['gone'])}")
    if worse:
        for name, _failed, _allowed in worse:
            print(f"\n--- {name}\n{results[name].get('report', '')}")
    return 1 if worse or (stale and args.strict) else 0


if __name__ == "__main__":
    sys.exit(main())
