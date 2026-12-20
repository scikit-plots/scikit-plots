# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Canonical mirrored-test layout and stale-test regression guards.

The test tree is architecture, not release-history storage. Runtime ownership is
encoded by directory + filename; run chronology belongs under ``maintenances``.
"""
from __future__ import annotations

import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import pytest

from .._paths import (
    MAINTENANCE_ROOT,
    RUNTIME_ROOT,
    TESTS_ROOT,
)

_EXECUTABLE_SUFFIXES = {".py", ".mjs", ".js"}
_HISTORICAL_RUN_FILE = re.compile(r"^test_run\d+", re.IGNORECASE)
_ALLOWED_RUN_SOURCE_TESTS: set = set()  # ci/run_redis_chaos.py and its test moved to the maintenance plane
_BACKUP_MARKERS = (".bak", ".orig", ".rej", "~", ".pre-", ".backup")


def _test_files() -> list[Path]:
    return sorted(
        p
        for p in TESTS_ROOT.rglob("test_*")
        if p.is_file() and p.suffix in _EXECUTABLE_SUFFIXES
    )


def test_every_runtime_package_init_has_explicit_mirrored_test_init() -> None:
    runtime_inits = sorted(
        p
        for p in RUNTIME_ROOT.rglob("__init__.py")
        if TESTS_ROOT not in p.parents
    )
    missing: list[str] = []
    for source in runtime_inits:
        rel_dir = source.parent.relative_to(RUNTIME_ROOT)
        target = TESTS_ROOT / rel_dir / "test___init__.py"
        if not target.is_file():
            missing.append(str(rel_dir / "test___init__.py"))
    assert missing == [], "missing explicit __init__ test mirrors: " + ", ".join(missing)


def test_canonical_test_filenames_do_not_encode_historical_run_numbers() -> None:
    stale = [
        str(p.relative_to(TESTS_ROOT))
        for p in _test_files()
        if _HISTORICAL_RUN_FILE.match(p.name) and p.name not in _ALLOWED_RUN_SOURCE_TESTS
    ]
    assert stale == [], "release chronology belongs in maintenance, not filenames: " + ", ".join(stale)


def test_no_plain_javascript_or_stale_backup_tests_remain_canonical() -> None:
    plain_js = [str(p.relative_to(TESTS_ROOT)) for p in TESTS_ROOT.rglob("test_*.js")]
    # Python creates __pycache__ while this very test executes, so cache
    # presence is packaging hygiene rather than a runnable-tree invariant.
    # Backups/rejects, however, are static source debris and must never be
    # canonical test inputs.
    debris = [
        str(p.relative_to(TESTS_ROOT))
        for p in TESTS_ROOT.rglob("*")
        if p.is_file() and any(marker in p.name for marker in _BACKUP_MARKERS)
    ]
    assert plain_js == [], "Node tests must use the collected .mjs harness contract: " + ", ".join(plain_js)
    assert debris == [], "test tree contains generated/stale debris: " + ", ".join(debris)


def test_executable_test_files_are_byte_unique() -> None:
    by_digest: dict[str, list[str]] = defaultdict(list)
    for path in _test_files():
        by_digest[hashlib.sha256(path.read_bytes()).hexdigest()].append(
            str(path.relative_to(TESTS_ROOT))
        )
    duplicates = [paths for paths in by_digest.values() if len(paths) > 1]
    assert duplicates == [], f"duplicate canonical tests detected: {duplicates!r}"


def test_test_sources_do_not_derive_runtime_from_parent_depth() -> None:
    offenders: list[str] = []
    forbidden = re.compile(r"(?:Path\([^\n]*__file__[^\n]*\)|\b_THIS|\bROOT|\bHERE)\.parents\[\d+\]")
    for path in TESTS_ROOT.rglob("*.py"):
        if path.name == "test_test_layout.py":
            continue
        text = path.read_text(encoding="utf-8")
        if "pathlib.RUNTIME_ROOT" in text or forbidden.search(text):
            offenders.append(str(path.relative_to(TESTS_ROOT)))
    assert offenders == [], "use tests._paths authorities instead of parent-depth inference: " + ", ".join(offenders)


def test_node_harnesses_live_under_runtime_owner_planes() -> None:
    bad: list[str] = []
    allowed = (
        TESTS_ROOT / "_static" / "ai_assistant",
        TESTS_ROOT / "_static" / "isolation",
        TESTS_ROOT / "_cf_worker",
    )
    for path in TESTS_ROOT.rglob("test_*.mjs"):
        if not any(parent == path.parent for parent in allowed):
            bad.append(str(path.relative_to(TESTS_ROOT)))
    assert bad == [], "Node harness outside an explicit runtime owner plane: " + ", ".join(bad)


def test_python_module_tests_have_exact_canonical_owner_names() -> None:
    bad: list[str] = []
    for path in TESTS_ROOT.rglob("test_*.py"):
        rel = path.relative_to(TESTS_ROOT)
        if rel.parts[0] in {"_architecture", "_integration"}:
            continue
        # Python adapters for ai-assistant.js/CSS intentionally belong to the
        # browser owner rather than to a Python runtime module.
        if rel.parts[:2] == ("_static", "ai_assistant"):
            continue
        owner_dir = RUNTIME_ROOT.joinpath(*rel.parts[:-1])
        candidates = []
        for source in owner_dir.glob("*.py"):
            expected = "test___init__.py" if source.name == "__init__.py" else f"test_{source.stem}.py"
            if path.name == expected:
                candidates.append(source)
        if len(candidates) != 1:
            bad.append(str(rel))
    assert bad == [], (
        "Python tests must use exact source ownership names "
        "(foo.py -> test_foo.py; __init__.py -> test___init__.py): "
        + ", ".join(bad)
    )


_CASE_LOADERS = {"export_case_tests", "_export_case_tests"}


def _declared_case_packages(directory: Path) -> dict[str, list[tuple[str, tuple[str, ...]]]]:
    """
    Return the case packages the owner tests in *directory* declare.

    Parameters
    ----------
    directory : Path
        A test directory that holds a ``_cases`` root.

    Returns
    -------
    dict
        ``{"_cases.<package>": [(owner file name, cases), ...]}``, read from each
        owner's ``export_case_tests(..., case_package=..., cases=...)`` call.
    """
    found: dict[str, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
    for owner in sorted(directory.glob("test_*.py")):
        tree = ast.parse(owner.read_text(encoding="utf-8"), filename=str(owner))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") in _CASE_LOADERS):
                continue
            keywords = {keyword.arg: keyword.value for keyword in node.keywords}
            package = ast.literal_eval(keywords["case_package"])
            cases = tuple(ast.literal_eval(keywords["cases"]))
            found[package].append((owner.name, cases))
    return found


def _owner_subject(owner: str) -> str:
    """``test__storage.py`` -> ``storage``; ``test___init__.py`` -> ``init``."""
    return owner[len("test_") : -len(".py")].strip("_")


def test_large_contract_case_fragments_are_hidden_and_have_one_canonical_owner() -> None:
    """
    Every case package is a regular package that exactly one owner declares.

    Notes
    -----
    The owner beside the ``_cases`` root names the package in its
    ``export_case_tests`` call, which is the link this test checks, so the
    package name is free to be short: the owner module's name without its
    leading underscore, or its trailing words (``_provider_artifact_lifecycle``
    -> ``lifecycle``), which keeps every fragment inside the Windows checkout
    path budget (``tools/maint_tools/check_path_lengths.py``). Every public
    fragment must be listed in ``cases``, so a fragment cannot be left out of
    collection silently; a private helper (``_name.py``) is imported by the
    fragments and is not listed.
    """
    bad: list[str] = []
    for case_root in sorted(TESTS_ROOT.rglob("_cases")):
        if not case_root.is_dir():
            continue
        declared = _declared_case_packages(case_root.parent)
        packages = sorted(p for p in case_root.iterdir() if p.is_dir() and p.name != "__pycache__")
        for package in packages:
            rel = package.relative_to(TESTS_ROOT)
            if not (package / "__init__.py").is_file():
                bad.append(f"{rel} has no __init__.py")
            fragments = sorted(p for p in package.glob("*.py") if p.name != "__init__.py")
            if any(p.name.startswith("test_") for p in fragments):
                bad.append(f"directly collectable case fragment under {rel}")
            owners = declared.get(f"_cases.{package.name}", [])
            if len(owners) != 1:
                bad.append(f"{rel} is declared by {len(owners)} owners, not exactly one")
                continue
            owner, cases = owners[0]
            subject = _owner_subject(owner).split("_")
            if package.name not in {"_".join(subject[i:]) for i in range(len(subject))}:
                bad.append(f"{rel} is not named after its owner {owner}")
            public = sorted(p.stem for p in fragments if not p.stem.startswith("_"))
            if sorted(cases) != public:
                bad.append(f"{owner} lists cases {sorted(cases)}, {rel} holds {public}")
        names = {f"_cases.{p.name}" for p in packages}
        for package in sorted(set(declared) - names):
            bad.append(f"{case_root.relative_to(TESTS_ROOT)} has no {package.split('.', 1)[1]} for {declared[package][0][0]}")
    assert bad == [], "invalid hidden case-fragment ownership: " + "; ".join(bad)


def test_recorded_python_migration_targets_exist_and_old_flat_files_are_gone() -> None:
    manifest = MAINTENANCE_ROOT / "_maintenance" / "schemas" / "TEST_OWNERSHIP_MAP.json"
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    assert doc["schemaVersion"] >= 1
    missing: list[str] = []
    stale: list[str] = []
    # Release-tooling tests moved to the maintenance plane with the tooling;
    # their old flat names must not come back here either.
    maintenance_tests = MAINTENANCE_ROOT / "_maintenance" / "tests"
    for key, root in (("pythonMoves", TESTS_ROOT), ("maintenancePythonMoves", maintenance_tests)):
        for old, new in doc.get(key, {}).items():
            if not (root / new).is_file():
                missing.append(f"{key}:{new}")
            if old != new and (TESTS_ROOT / old).exists():
                stale.append(old)
    assert missing == [], "recorded migration target missing: " + ", ".join(missing)
    assert stale == [], "stale pre-migration flat tests remain: " + ", ".join(stale)


#: Directories whose test modules are also loaded by file path, as fixtures of
#: one another (``spec_from_file_location``). A module loaded that way has no
#: parent package, so a relative import cannot resolve there; these import the
#: stack by its canonical installed name instead. ``_hf_spaces_proxy/security``
#: left this list in PR 909: its modules import one another relatively, so each
#: runs once per process (see ``_hf_spaces_proxy/security/_stages.py``).
_PATH_LOADED_TEST_DIRS: tuple = ()

#: Test modules that also run as scripts (``python <file> ...``), for the same
#: reason: a script has no parent package. None is left: a test module that
#: runs as a program is started by its package name instead (below).
_SCRIPT_RUN_TEST_MODULES: tuple = ()

#: Test modules that also run as programs, started by package name
#: (``[sys.executable, "-m", __spec__.name, ...]``): they keep their package,
#: so they import relatively like every other test.
_MODULE_RUN_TEST_MODULES = ("_hf_spaces_proxy/_space/_utils/_cases/lifecycle/redis_cluster.py",)

_CANONICAL_STACK = "scikitplot._externals._sphinx_ext"
_SOURCE_STACK = "_sphinx_ext"


def _stack_imports(path: Path) -> list[tuple[int, str]]:
    """Return ``(line, module)`` for every absolute import of the extension stack."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            if name == _SOURCE_STACK or name.startswith(
                (_SOURCE_STACK + ".", _CANONICAL_STACK)
            ):
                found.append((node.lineno, name))
    return found


def test_tests_import_the_extension_stack_relatively() -> None:
    """
    A test reaches its runtime with ``from . import`` / ``from .. import``.

    A relative import resolves against the package the test was collected
    in, so it works whichever name the stack is importable under. The bare
    ``_sphinx_ext`` name exists only when a docs source directory happens to
    be on ``sys.path``; one test imported through it and the whole suite
    stopped at collection wherever that directory was not on the path.
    """
    offenders: list[str] = []
    for path in sorted(TESTS_ROOT.rglob("*.py")):
        rel = path.relative_to(TESTS_ROOT).as_posix()
        path_loaded = (
            rel.startswith(tuple(d + "/" for d in _PATH_LOADED_TEST_DIRS))
            or rel in _SCRIPT_RUN_TEST_MODULES
        )
        for line, name in _stack_imports(path):
            if path_loaded and name.startswith(_CANONICAL_STACK):
                continue
            offenders.append(f"{rel}:{line} imports {name}")
    assert offenders == [], (
        "import the extension stack relatively (path-loaded fixtures: by the "
        "canonical name, never bare '_sphinx_ext'): " + "; ".join(offenders)
    )


def test_path_loaded_fixture_directories_exist() -> None:
    """An exemption for a directory that is gone is an exemption for nothing."""
    missing = [d for d in _PATH_LOADED_TEST_DIRS if not (TESTS_ROOT / d).is_dir()]
    missing += [m for m in _SCRIPT_RUN_TEST_MODULES if not (TESTS_ROOT / m).is_file()]
    missing += [m for m in _MODULE_RUN_TEST_MODULES if not (TESTS_ROOT / m).is_file()]
    assert missing == [], "stale path-loaded exemption: " + ", ".join(missing)


def _has_main_guard(path: Path) -> bool:
    for node in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == "__main__"
        ):
            return True
    return False


def _self_commands(tree: ast.AST) -> list[ast.AST]:
    """Return every command list or tuple whose first item is ``sys.executable``."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.List, ast.Tuple))
        and node.elts
        and isinstance(node.elts[0], ast.Attribute)
        and node.elts[0].attr == "executable"
        and isinstance(node.elts[0].value, ast.Name)
        and node.elts[0].value.id == "sys"
    ]


def _is_by_package_name(command: ast.AST) -> bool:
    """Return whether ``command`` is ``[sys.executable, "-m", __spec__.name, ...]``."""
    elts = command.elts
    return (
        len(elts) >= 3
        and isinstance(elts[1], ast.Constant)
        and elts[1].value == "-m"
        and isinstance(elts[2], ast.Attribute)
        and elts[2].attr == "name"
        and isinstance(elts[2].value, ast.Name)
        and elts[2].value.id == "__spec__"
    )


def _starts_itself_by_package_name(tree: ast.AST) -> bool:
    """Return whether every ``sys.executable`` command is ``"-m", __spec__.name``.

    One such command is not enough: a module can start itself correctly in
    one place (a check of its own identity) and as a file in another (the
    workers of a race), and the second is the one that fails late.
    """
    commands = _self_commands(tree)
    return bool(commands) and all(_is_by_package_name(c) for c in commands)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('cmd = [sys.executable, "-m", __spec__.name, "--x"]', True),
        ('a = [sys.executable, "-m", __spec__.name]\nb = [sys.executable, str(_THIS), "--w"]', False),
        ('cmd = [sys.executable, __file__]', False),
        ('cmd = [sys.executable, "-m", "pkg.mod"]', False),
        ('cmd = ["python", "-m", __spec__.name]', False),
        ("x = 1", False),
    ],
    ids=["by-name", "one-of-two-as-a-file", "as-a-file", "fixed-name", "not-this-interpreter", "no-command"],
)
def test_the_start_rule_checks_every_command(source: str, expected: bool) -> None:
    assert _starts_itself_by_package_name(ast.parse(source)) is expected


def test_a_test_module_that_runs_as_a_program_keeps_its_package() -> None:
    """
    A module with a ``__main__`` block also runs as a program.

    Run as a file (``python <file>``) it has no package, so a relative import
    passes collection and every test that imports it, then fails inside the
    subprocess that runs it. That only shows when the test reaches the
    subprocess (here, when a Redis server happens to be installed), so the
    rule is checked statically: a module run as a file imports nothing
    relatively, and a module run by package name starts itself with
    ``[sys.executable, "-m", __spec__.name, ...]``.
    """
    programs = sorted(
        path.relative_to(TESTS_ROOT).as_posix()
        for path in TESTS_ROOT.rglob("*.py")
        if _has_main_guard(path)
    )
    assert programs == sorted(_SCRIPT_RUN_TEST_MODULES + _MODULE_RUN_TEST_MODULES), programs
    offenders: list[str] = []
    for rel in programs:
        tree = ast.parse((TESTS_ROOT / rel).read_text(encoding="utf-8"))
        if rel in _SCRIPT_RUN_TEST_MODULES:
            offenders += [
                f"{rel}:{node.lineno}: relative import in a module run as a file"
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.level > 0
            ]
        elif not _starts_itself_by_package_name(tree):
            offenders.append(f'{rel}: start it as [sys.executable, "-m", __spec__.name, ...]')
    assert offenders == [], "; ".join(offenders)
