"""Structural checker for ``scikitplot.levenshtein``."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
RUNTIME = ROOT / "scikitplot" / "levenshtein"
MAINT = ROOT / "maintenances" / "levenshtein"
DOCS = ROOT / "docs" / "source" / "user_guide" / "levenshtein"
GALLERY = ROOT / "galleries" / "examples" / "levenshtein"
SKILL = ROOT / "plugins/scikitplot-dev/skills" / "scikitplot-levenshtein-dev" / "SKILL.md"

REQUIRED_RUNTIME = {
    "__init__.py",
    "_core.py",
    "_dtw.py",
    "meson.build",
    "tests/test__dtw.py",
    "tests/test_levenshtein.py",
}
REQUIRED_DOCS = {
    "index.rst",
    "getting_started.rst",
    "how_it_works.rst",
    "backends_and_fallbacks.rst",
    "ranking_and_matching.rst",
    "dynamic_time_warping.rst",
    "corpus_integration.rst",
    "python_api.rst",
    "performance_and_limits.rst",
    "troubleshooting.rst",
    "test_user_guide_sync.py",
}
REQUIRED_GALLERY = {
    "README.txt",
    "plot_levenshtein_basics_script.py",
    "plot_levenshtein_backends_script.py",
    "plot_levenshtein_ranking_script.py",
    "plot_levenshtein_sequences_script.py",
    "plot_levenshtein_corpus_script.py",
}


def tree_fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if not item.is_file() or "__pycache__" in item.parts or item.suffix in {".pyc", ".pyo"}:
            continue
        rel = item.relative_to(path).as_posix().encode()
        h.update(rel + b"\0" + item.read_bytes() + b"\0")
    return h.hexdigest()


def _public_names() -> list[str]:
    return _names_of("_core.py") + _names_of("_dtw.py")


def _names_of(name: str) -> list[str]:
    tree = ast.parse((RUNTIME / name).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    return [ast.literal_eval(item) for item in node.value.elts]
    raise AssertionError(f"{name}: __all__ not found")


def _corpus_boundary_errors() -> list[str]:
    """Corpus depends on Levenshtein, never the reverse (invariant L8)."""
    errors = []
    if "make_corpus_scorer" in _public_names():
        errors.append("make_corpus_scorer is back; the Corpus adapter belongs to Corpus")
    for path in sorted(RUNTIME.rglob("*.py")):
        if "tests" in path.relative_to(RUNTIME).parts:
            continue
        if "scikitplot.corpus" in path.read_text(encoding="utf-8"):
            errors.append(f"{path.relative_to(ROOT).as_posix()} mentions scikitplot.corpus")
    return errors

def check() -> dict[str, object]:
    runtime_errors: list[str] = []
    maintenance_errors: list[str] = []

    runtime_files = {
        p.relative_to(RUNTIME).as_posix()
        for p in RUNTIME.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    for required in sorted(REQUIRED_RUNTIME):
        if required not in runtime_files:
            runtime_errors.append(f"missing runtime file: {required}")

    source = (RUNTIME / "_core.py").read_text(encoding="utf-8")
    if '("internal", "rapidfuzz", "python")' not in source:
        runtime_errors.append("auto backend order no longer visibly excludes GPL Levenshtein")
    runtime_errors.extend(_corpus_boundary_errors())

    docs_files = {p.name for p in DOCS.glob("*") if p.is_file()}
    gallery_files = {p.name for p in GALLERY.glob("*") if p.is_file()}
    for required in sorted(REQUIRED_DOCS - docs_files):
        maintenance_errors.append(f"missing user-guide file: {required}")
    for required in sorted(REQUIRED_GALLERY - gallery_files):
        maintenance_errors.append(f"missing gallery file: {required}")
    if not SKILL.is_file():
        maintenance_errors.append("missing plugins/scikitplot-dev/skills/scikitplot-levenshtein-dev/SKILL.md")

    guide_index = ROOT / "docs" / "source" / "user_guide" / "index.rst"
    if guide_index.is_file():
        guide_text = guide_index.read_text(encoding="utf-8")
        if "Levenshtein <./levenshtein/index.rst>" not in guide_text:
            maintenance_errors.append("root user-guide index does not link Levenshtein")
    else:
        maintenance_errors.append("missing root user-guide index")

    current_fp = tree_fingerprint(RUNTIME)
    evidence_path = MAINT / "_maintenance" / "EVIDENCE.json"
    state_path = MAINT / "_maintenance" / "STATE.json"
    if evidence_path.is_file():
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        if evidence.get("runtime_tree_fingerprint") != current_fp:
            maintenance_errors.append("EVIDENCE runtime_tree_fingerprint is stale")
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("runtime_tree_fingerprint") != current_fp:
            maintenance_errors.append("STATE runtime_tree_fingerprint is stale")

    return {
        "subsystem": "scikitplot.levenshtein",
        "runtime_status": "PASS" if not runtime_errors else "FAIL",
        "maintenance_status": "PASS" if not maintenance_errors else "FAIL",
        "release_status": "UNVERIFIED" if not runtime_errors and not maintenance_errors else "BLOCKED",
        "runtime_tree_fingerprint": current_fp,
        "public_names": _public_names(),
        "runtime_errors": runtime_errors,
        "maintenance_errors": maintenance_errors,
    }


def update(result: dict) -> None:
    """Record the fingerprint of *result* in EVIDENCE.json and STATE.json, as the other areas do with ``--update``."""
    drift = {f"{name} runtime_tree_fingerprint is stale" for name in ("EVIDENCE", "STATE")}
    if result["runtime_errors"] or set(result["maintenance_errors"]) - drift:
        raise SystemExit("refusing --update while the runtime contract is FAIL or maintenance has other errors")
    for name in ("EVIDENCE.json", "STATE.json"):
        path = MAINT / "_maintenance" / name
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            record["runtime_tree_fingerprint"] = result["runtime_tree_fingerprint"]
            path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--update", action="store_true", help="record the fingerprint after a review")
    args = parser.parse_args()
    result = check()
    if args.update:
        update(result)
        result = check()
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"runtime={result['runtime_status']} "
            f"maintenance={result['maintenance_status']} "
            f"release={result['release_status']}"
        )
        for key in ("runtime_errors", "maintenance_errors"):
            for item in result[key]:
                print(f"- {item}")
    return 0 if result["runtime_status"] == result["maintenance_status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
