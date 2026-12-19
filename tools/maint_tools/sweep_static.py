#!/usr/bin/env python3
"""
Sweep first-party scikit-plots code for known risk patterns, with file:line evidence.

Why this exists
---------------
A review of one submodule finds what its reviewer looks for; a sweep finds
the same class of problem in every submodule at once, and repeats exactly.
This tool walks ``scikitplot/`` (vendored code and tests left out), parses
each file once, and reports every match of a fixed set of checks
(``CATEGORIES``): code a Python floor cannot run, files opened without an
encoding, unsafe deserialisation and shell use, network calls without a
time limit, archive extraction without a filter, silent exception handling,
``print`` and ``assert`` in library code, mutable default arguments, and
how modules name each other in the areas whose import resolution is held
(``IMPORT_CATEGORIES``).

Usage
-----
::

    python -B tools/maint_tools/sweep_static.py                  # summary
    python -B tools/maint_tools/sweep_static.py --list pickle-load
    python -B tools/maint_tools/sweep_static.py --json /tmp/sweep.json
    python -B tools/maint_tools/sweep_static.py --floor 3.9 --fail-on floor-isinstance-union

    python -B tools/maint_tools/sweep_static.py --import-areas all
    python -B tools/maint_tools/sweep_static.py --write-import-policy [--allow-new]

``--root DIR`` sweeps another checkout (default: this one). ``--floor X.Y``
is the Python version the code must run on (default 3.8, the package's
``requires-python``). ``--list CATEGORY`` prints every finding of one
category; ``--fail-on CATEGORY`` (repeatable) exits 1 when that category
has a finding that no ``# noqa`` acknowledges, so a fixed class of problem
can be kept fixed. ``--exclude GLOB`` (repeatable) leaves files out.

Notes
-----
**Acknowledged findings.** A finding whose line carries ``# noqa`` with the
matching ruff code (``S301`` for pickle, ``T201`` for print, ...; bare
``# noqa`` for any) is counted as acknowledged, not new: someone decided
about it. The summary shows both counts.

**What a check cannot know.** Each check matches a syntactic pattern. A
``pickle.load`` of a file the package wrote itself, or a ``print`` in a
command-line entry point, may be right; the sweep lists candidates for a
reviewer, it does not judge them. ``floor-syntax`` uses ``ast.parse(...,
feature_version=...)``, which Python documents as best effort: it refuses
``match``, ``except*`` and type parameters but accepts parenthesised
context managers (3.10), so run the code on the floor too (Rule 137).

**Import resolution.** The ``import-*`` categories run where
``import_resolution_policy.json`` says (its ``enforced`` folders; every
first-party file with ``--import-areas all``, as a report), and on test
files there too. A site is acknowledged only when the policy lists its file
and category with the exact count and a reason, never by ``# noqa``; a
count that differs, or an entry with no site left, is a finding, so the
policy and the code stay equal. ``--write-import-policy`` rewrites the
counts from the sweep and refuses to add or raise one without
``--allow-new``. A relative import decided by ``__package__`` is the form
that is not a finding: catching an exception to choose the import mode
replaces any error the module raises and can load it under two names.

**Developer notes.** Standard library only; the package is never imported
(lesson CI-12). Python 3.8 and newer (Rule 137). Output is sorted, so two
sweeps of the same tree are identical.
"""

from __future__ import annotations

import argparse
import ast
import codecs
import fnmatch
import json
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

#: Version of the JSON this tool writes.
FORMAT = 1

#: Vendored third-party code: findings there belong upstream.
VENDORED = ("scikitplot/externals/", "scikitplot/cexternals/")

#: Category -> (lowest Python the construct needs or None, ruff codes that
#: acknowledge it, what it is).
CATEGORIES: Dict[str, Tuple[Any, Tuple[str, ...], str]] = {
    "floor-syntax": (None, (), "a file the floor's parser refuses"),
    "encoding-lookalike": (None, (), "line 1 or 2 matches PEP 263's coding[:=]NAME with a NAME that is no codec; Python reads only comments there, but tools applying the pattern to any line (the CodeQL Python extractor) take NAME as the file's encoding and cannot parse it"),
    "floor-annotation": (None, (), "an annotation evaluated at definition time using list[...] (3.9) or X | Y (3.10), without `from __future__ import annotations`"),
    "floor-isinstance-union": ((3, 10), (), "isinstance/issubclass with an X | Y type (3.10)"),
    "floor-zip-strict": ((3, 10), (), "zip(..., strict=...) (3.10)"),
    "floor-str-removeprefix": ((3, 9), (), "str.removeprefix/removesuffix (3.9)"),
    "numpy-floor-name": (None, (), "a NumPy name newer than --numpy-floor (default 1.20: np.isdtype 2.0, np.exceptions 1.25, ...) outside a hasattr/try guard (table NUMPY_SINCE, extend with --numpy-names)"),
    "numpy-removed-name": (None, (), "a NumPy name that NumPy 2 removed (np.float_, np.NaN, np.product, ...) outside a hasattr/try guard (table NUMPY_REMOVED)"),
    "floor-stdlib-name": (None, (), "an import-time import of a standard-library module or name newer than the floor (typing.Self 3.11, tomllib 3.11, ...; table STDLIB_SINCE, extend with --stdlib-since)"),
    "open-without-encoding": (None, ("PLW1514",), "open() in text mode without encoding= (the locale's encoding; cp1252 on Windows)"),
    "path-text-without-encoding": (None, ("PLW1514",), "Path.read_text/write_text without encoding="),
    "pickle-load": (None, ("S301",), "pickle/cloudpickle/dill load: runs code from the file"),
    "joblib-load": (None, ("S301",), "joblib.load: unpickles, runs code from the file"),
    "numpy-allow-pickle": (None, ("S301",), "numpy.load(allow_pickle=...) not False"),
    "torch-load-without-weights-only": (None, ("S614",), "torch.load without weights_only="),
    "yaml-unsafe-load": (None, ("S506",), "yaml.load without Loader="),
    "eval-exec": (None, ("S102", "S307"), "eval/exec"),
    "subprocess-shell": (None, ("S602", "S604"), "a subprocess call with shell= not False"),
    "os-system": (None, ("S605", "S607"), "os.system/os.popen"),
    "tempfile-mktemp": (None, ("S306",), "tempfile.mktemp (a race)"),
    "extractall-without-filter": (None, ("S202",), "extractall without filter= (path traversal on old Pythons)"),
    "requests-without-timeout": (None, ("S113",), "requests call without timeout= (can wait forever)"),
    "urlopen-without-timeout": (None, (), "urlopen without timeout (can wait forever)"),
    "weak-hash": (None, ("S324",), "md5/sha1 without usedforsecurity=False"),
    "stdlib-xml-parse": (None, ("S314", "S318", "S320"), "xml.etree/minidom parsing (untrusted XML needs a hardened parser)"),
    "silent-broad-except": (None, ("S110", "BLE001", "SIM105"), "except Exception/bare except whose body is only pass/continue"),
    "bare-except": (None, ("E722",), "except: with no type (also catches KeyboardInterrupt)"),
    "print-in-library": (None, ("T201",), "print() inside a function: bypasses logging"),
    "lazy-package-init": (None, (), "a package __init__.py resolves names in a module __getattr__ without an entry in the lazy-init policy (Rule 176: the simple form is the default), or an entry whose package no longer does"),
    "doctest-type-checking-name": (None, (), "a docstring example uses a name the module imports only under `if TYPE_CHECKING:`: the doctest raises NameError (Rule 175; ruff does not read doctests)"),
    "argparse-help-percent": (None, (), "an argparse help= (or usage=) text with a % that is not %% or %(name)s: --help crashes or garbles it, and Python 3.14 refuses the parser"),
    "assert-in-library": (None, ("S101",), "assert outside tests: removed by python -O"),
    "mutable-default": (None, ("B006",), "a list/dict/set default argument (shared between calls)"),
    "regex-unbounded-scan": (None, (), "a regex whose scan from an unclosed opener runs to the end (<[^>]*>, (.*?)</): quadratic on text full of openers"),
    "import-absolute-self": (None, (), "an absolute scikitplot import in a module that sits in an unbroken chain of packages: the relative form names the same module without depending on where the package is installed or copied"),
    "import-fallback-by-exception": (None, (), "an import retried in the other form (relative then absolute, or absolute then relative) when an exception is raised: any error raised while the module runs is replaced by the fallback's, and the module can load twice under two names; decide by __package__ instead"),
    "import-sys-path-edit": (None, (), "sys.path changed at run time: every later import in the process can resolve differently"),
    "import-by-file-path": (None, (), "a module loaded from a file path (spec_from_file_location, SourceFileLoader, runpy.run_path): it gets a name the caller picks, not its package name"),
    "import-module-absolute-string": (None, (), "import_module/__import__ of a 'scikitplot.' name from inside the package: a relative name with package=__package__ names the same module"),
}

#: Standard-library module -> name -> the Python that added it; the name
#: ``""`` is the module itself. Imported at import time on an older Python,
#: each raises ImportError. Extend or override with ``--stdlib-since FILE``
#: (the same JSON shape, versions as ``"3.11"``).
STDLIB_SINCE: Dict[str, Dict[str, Tuple[int, int]]] = {
    "typing": {
        "Annotated": (3, 9),
        "TypeAlias": (3, 10), "ParamSpec": (3, 10), "ParamSpecArgs": (3, 10), "ParamSpecKwargs": (3, 10),
        "Concatenate": (3, 10), "TypeGuard": (3, 10), "is_typeddict": (3, 10),
        "Self": (3, 11), "Never": (3, 11), "LiteralString": (3, 11), "Required": (3, 11),
        "NotRequired": (3, 11), "Unpack": (3, 11), "TypeVarTuple": (3, 11), "assert_never": (3, 11),
        "assert_type": (3, 11), "reveal_type": (3, 11), "dataclass_transform": (3, 11),
        "get_overloads": (3, 11), "clear_overloads": (3, 11),
        "override": (3, 12), "TypeAliasType": (3, 12),
        "ReadOnly": (3, 13), "TypeIs": (3, 13), "NoDefault": (3, 13),
        "get_protocol_members": (3, 13), "is_protocol": (3, 13),
    },
    "zoneinfo": {"": (3, 9)},
    "graphlib": {"": (3, 9)},
    "tomllib": {"": (3, 11)},
    "functools": {"cache": (3, 9)},
    "math": {"lcm": (3, 9), "nextafter": (3, 9), "ulp": (3, 9), "cbrt": (3, 11), "exp2": (3, 11), "sumprod": (3, 12), "fma": (3, 13)},
    "itertools": {"pairwise": (3, 10), "batched": (3, 12)},
    "enum": {"StrEnum": (3, 11), "ReprEnum": (3, 11), "verify": (3, 11), "EnumCheck": (3, 11), "global_enum": (3, 11)},
    "datetime": {"UTC": (3, 11)},
    "contextlib": {"aclosing": (3, 10), "chdir": (3, 11)},
    "dataclasses": {"KW_ONLY": (3, 10)},
    "inspect": {"get_annotations": (3, 10), "markcoroutinefunction": (3, 12)},
    "types": {"NoneType": (3, 10), "EllipsisType": (3, 10), "NotImplementedType": (3, 10), "UnionType": (3, 10), "get_original_bases": (3, 12)},
    "asyncio": {"TaskGroup": (3, 11), "timeout": (3, 11), "Runner": (3, 11), "to_thread": (3, 9)},
    "importlib.resources": {"files": (3, 9), "as_file": (3, 9)},
    "importlib.metadata": {"packages_distributions": (3, 10)},
    "collections.abc": {"Buffer": (3, 12)},
    "operator": {"call": (3, 11)},
    "statistics": {"correlation": (3, 10), "covariance": (3, 10), "linear_regression": (3, 10), "kde": (3, 13)},
}


#: NumPy name (``linalg.vector_norm`` for a submodule's) -> the NumPy that
#: added it. Names newer than ``--numpy-floor`` break the oldest NumPy each
#: supported Python can install (Rule 174). Extend with ``--numpy-names``.
NUMPY_SINCE: Dict[str, Tuple[int, int]] = {
    "typing.NDArray": (1, 21), "exceptions": (1, 25), "dtypes": (1, 25),
    "isdtype": (2, 0), "unique_values": (2, 0), "unique_counts": (2, 0), "unique_inverse": (2, 0),
    "unique_all": (2, 0), "trapezoid": (2, 0), "concat": (2, 0), "permute_dims": (2, 0),
    "matrix_transpose": (2, 0), "vecdot": (2, 0), "bitwise_count": (2, 0), "pow": (2, 0),
    "acos": (2, 0), "asin": (2, 0), "atan": (2, 0), "acosh": (2, 0), "asinh": (2, 0),
    "atanh": (2, 0), "atan2": (2, 0), "bitwise_left_shift": (2, 0), "bitwise_right_shift": (2, 0),
    "bitwise_invert": (2, 0), "long": (2, 0), "ulong": (2, 0), "strings": (2, 0),
    "astype": (2, 1), "cumulative_sum": (2, 1), "cumulative_prod": (2, 1), "unstack": (2, 1),
    "matvec": (2, 2), "vecmat": (2, 2),
    "linalg.vector_norm": (2, 0), "linalg.matrix_norm": (2, 0), "linalg.vecdot": (2, 0),
    "linalg.svdvals": (2, 0), "linalg.cross": (2, 0), "linalg.diagonal": (2, 0),
    "linalg.trace": (2, 0), "linalg.outer": (2, 0), "linalg.matrix_transpose": (2, 0),
    "linalg.tensordot": (2, 0), "lib.array_utils": (2, 0), "lib.introspect": (2, 0),
}

#: NumPy name -> the NumPy that removed it (NEP 52 and later): such a name
#: breaks the newest NumPy. Extend with ``--numpy-names``.
NUMPY_REMOVED: Dict[str, Tuple[int, int]] = {
    name: (2, 0)
    for name in (
        "float_", "complex_", "string_", "unicode_", "longfloat", "singlecomplex", "cfloat",
        "longcomplex", "clongfloat", "Inf", "Infinity", "infty", "NaN", "NINF", "PINF", "NZERO",
        "PZERO", "product", "cumproduct", "alltrue", "sometrue", "round_", "asfarray",
        "find_common_type", "cast", "source", "lookfor", "who", "msort", "issubclass_",
        "deprecate", "deprecate_with_doc", "safe_eval", "set_string_function", "mat",
        "recfromcsv", "recfromtxt", "disp", "byte_bounds", "compare_chararrays", "format_parser",
        "add_newdoc_ufunc", "int0", "uint0", "bool8", "object0", "str0", "bytes0", "void0",
        "compat", "trapz", "in1d", "row_stack",
    )
}


#: Why a package ``__init__.py`` may resolve names lazily (Rule 176).
LAZY_INIT_KINDS = frozenset({"import-cost", "memory", "optional-dependency", "guard", "delegation"})
#: The reviewed policy, relative to the checkout root.
LAZY_INIT_POLICY = "tools/maint_tools/lazy_package_inits.json"


def load_lazy_inits(path: Path) -> Dict[str, Dict[str, str]]:
    """
    Read the lazy package-init policy (Rule 176).

    Parameters
    ----------
    path : pathlib.Path
        ``{"format": 1, "packages": {"scikitplot/x/__init__.py": {"kind": KIND,
        "why": "..."}}}``; ``KIND`` is one of :data:`LAZY_INIT_KINDS`.

    Returns
    -------
    dict
        ``{path: {"kind", "why"}}``.

    Raises
    ------
    ValueError
        If the file cannot be read or is not that shape: an unknown key or
        kind, an empty ``why``, or a path that is not a package
        ``__init__.py`` under ``scikitplot/``.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"lazy-init policy {path}: {exc}") from None
    if not isinstance(data, dict) or set(data) - {"format", "about", "packages"} or data.get("format") != 1:
        raise ValueError(f"lazy-init policy {path}: expected {{'format': 1, 'packages': {{...}}}}")
    packages = data.get("packages", {})
    if not isinstance(packages, dict):
        raise ValueError(f"lazy-init policy {path}: 'packages' must be an object")
    for name, entry in packages.items():
        if not (name.startswith("scikitplot/") and name.endswith("/__init__.py")):
            raise ValueError(f"lazy-init policy {path}: {name!r} is not a package __init__.py under scikitplot/")
        if not isinstance(entry, dict) or set(entry) != {"kind", "why"}:
            raise ValueError(f"lazy-init policy {path}: {name}: needs exactly 'kind' and 'why'")
        if entry["kind"] not in LAZY_INIT_KINDS:
            raise ValueError(f"lazy-init policy {path}: {name}: kind must be one of {sorted(LAZY_INIT_KINDS)}")
        if not isinstance(entry["why"], str) or not entry["why"].strip():
            raise ValueError(f"lazy-init policy {path}: {name}: 'why' must say why")
    return packages


#: The import-resolution categories. They run on test files too (a test's
#: imports decide which module identity it exercises), and only in the areas
#: the import policy enforces, unless ``--import-areas all``.
IMPORT_CATEGORIES = (
    "import-absolute-self",
    "import-fallback-by-exception",
    "import-sys-path-edit",
    "import-by-file-path",
    "import-module-absolute-string",
)

#: Why a site may keep an import-resolution pattern.
IMPORT_SITE_KINDS = frozenset({"ratchet", "entry-point", "isolation"})

#: The reviewed import-resolution policy, relative to the checkout root.
IMPORT_POLICY = "tools/maint_tools/import_resolution_policy.json"

#: The ``why`` given to a site that ``--write-import-policy --allow-new`` adds.
IMPORT_RATCHET_WHY = "present when the area was enforced; fix it, or record the kind and why"

#: Calls that load a module from a file path rather than by its package name.
_FILE_LOADERS = frozenset(
    {"spec_from_file_location", "SourceFileLoader", "SourcelessFileLoader", "ExtensionFileLoader", "run_path", "load_source"}
)


def load_import_policy(path: Path) -> Dict[str, Any]:
    """
    Read the import-resolution policy.

    Parameters
    ----------
    path : pathlib.Path
        ``{"format": 1, "enforced": ["scikitplot/<area>/", ...], "sites":
        {"scikitplot/<area>/x.py": {CATEGORY: {"kind": KIND, "count": N,
        "why": "..."}}}}``. ``CATEGORY`` is one of :data:`IMPORT_CATEGORIES`,
        ``KIND`` one of :data:`IMPORT_SITE_KINDS`, ``N`` a positive integer.

    Returns
    -------
    dict
        ``{"enforced": tuple of str, "sites": dict}``.

    Raises
    ------
    ValueError
        If the file cannot be read or is not that shape: an unknown key,
        category or kind, a count that is not a positive integer, an empty
        ``why``, an enforced prefix that is not a folder under
        ``scikitplot/`` ending in ``/``, or a site outside every enforced
        prefix (its count could never be checked).
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"import policy {path}: {exc}") from None
    if not isinstance(data, dict) or set(data) - {"format", "about", "enforced", "sites"} or data.get("format") != 1:
        raise ValueError(f"import policy {path}: expected {{'format': 1, 'enforced': [...], 'sites': {{...}}}}")
    enforced = data.get("enforced", [])
    if not isinstance(enforced, list) or not all(
        isinstance(p, str) and p.startswith("scikitplot/") and p.endswith("/") for p in enforced
    ):
        raise ValueError(f"import policy {path}: 'enforced' must list folders such as 'scikitplot/<area>/'")
    sites = data.get("sites", {})
    if not isinstance(sites, dict):
        raise ValueError(f"import policy {path}: 'sites' must be an object")
    for name, entries in sites.items():
        if not (isinstance(name, str) and name.endswith(".py") and name.startswith(tuple(enforced)) and enforced):
            raise ValueError(f"import policy {path}: {name!r} is not a .py file inside an enforced area")
        if not isinstance(entries, dict) or not entries:
            raise ValueError(f"import policy {path}: {name}: needs at least one category")
        for category, entry in entries.items():
            where = f"import policy {path}: {name}: {category}"
            if category not in IMPORT_CATEGORIES:
                raise ValueError(f"{where}: category must be one of {list(IMPORT_CATEGORIES)}")
            if not isinstance(entry, dict) or set(entry) != {"kind", "count", "why"}:
                raise ValueError(f"{where}: needs exactly 'kind', 'count' and 'why'")
            if entry["kind"] not in IMPORT_SITE_KINDS:
                raise ValueError(f"{where}: kind must be one of {sorted(IMPORT_SITE_KINDS)}")
            count = entry["count"]
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError(f"{where}: 'count' must be a positive integer")
            if not isinstance(entry["why"], str) or not entry["why"].strip():
                raise ValueError(f"{where}: 'why' must say why")
    return {"enforced": tuple(enforced), "sites": sites}


def _relative_possible(path: Path, package: Path) -> bool:
    """Return whether every folder from ``package`` down to ``path`` is a package."""
    folder = path.parent
    while True:
        if not (folder / "__init__.py").is_file():
            return False
        if folder == package:
            return True
        folder = folder.parent


def _is_self(name: str) -> bool:
    return name == "scikitplot" or name.startswith("scikitplot.")


def _caught(node: Any) -> str:
    """Name what an ``except`` clause catches (``ast.unparse`` needs Python 3.9)."""
    if node is None:
        return "everything"
    if isinstance(node, ast.Tuple):
        return "(" + ", ".join(_dotted(e) or "?" for e in node.elts) + ")"
    return _dotted(node) or "?"


def _is_sys_path(node: Any) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "path" and _dotted(node.value) == "sys"


def _is_relative_import(node: ast.AST) -> bool:
    """Return whether *node* is ``from .x import y`` (any number of dots)."""
    return isinstance(node, ast.ImportFrom) and node.level > 0


def _is_absolute_import(node: ast.AST) -> bool:
    """Return whether *node* is ``import x`` or ``from x import y``."""
    return isinstance(node, ast.Import) or (isinstance(node, ast.ImportFrom) and node.level == 0)


def _import_resolution(tree: ast.AST, emit: Any, relative_possible: bool) -> None:
    """
    Emit the import-resolution findings of one parsed file.

    Parameters
    ----------
    tree : ast.AST
        The parsed module.
    emit : callable
        :func:`sweep`'s ``emit``.
    relative_possible : bool
        Whether the file sits in an unbroken chain of packages under
        ``scikitplot/``; only then can an absolute self-import be relative.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and _is_self(node.module):
            if relative_possible:
                emit("import-absolute-self", node, f"from {node.module} import ...: use the relative form")
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names if _is_self(a.name)]
            if names and relative_possible:
                emit("import-absolute-self", node, f"import {', '.join(names)}: use the relative form")
        elif isinstance(node, ast.Try):
            # Either order: a relative import retried absolute, or an absolute
            # (flat) import retried relative. Two absolute alternatives
            # (``tomllib`` then ``tomli``) are a version shim, not this.
            body_relative = any(_is_relative_import(s) for s in node.body)
            body_absolute = any(_is_absolute_import(s) for s in node.body)
            for handler in node.handlers:
                caught = _caught(handler.type)
                if body_relative and any(_is_absolute_import(s) for s in handler.body):
                    emit(
                        "import-fallback-by-exception",
                        handler,
                        f"relative import retried absolute when {caught} is raised: decide by __package__; "
                        "an error raised inside the module is replaced, and the module can load under two names",
                    )
                elif body_absolute and any(_is_relative_import(s) for s in handler.body):
                    emit(
                        "import-fallback-by-exception",
                        handler,
                        f"absolute import retried relative when {caught} is raised: import relatively only; "
                        "where the flat name resolves, the module loads a second time under that name",
                    )
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and _is_sys_path(func.value) and func.attr in {"insert", "append", "extend", "remove"}:
                emit("import-sys-path-edit", node, f"sys.path.{func.attr}(...)")
            name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
            if name in _FILE_LOADERS:
                emit("import-by-file-path", node, f"{name}(...): the module gets a name of the caller's choosing")
            elif (
                name in {"import_module", "__import__"}
                and relative_possible
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and _is_self(node.args[0].value)
            ):
                emit("import-module-absolute-string", node, f"{name}({node.args[0].value!r}): a relative name with package=__package__")
        elif isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if _is_sys_path(target) or (isinstance(target, ast.Subscript) and _is_sys_path(target.value)):
                    emit("import-sys-path-edit", node, "sys.path assigned")


def _apply_import_policy(findings: List[Dict[str, Any]], policy: Dict[str, Any], exclude: Sequence[str]) -> None:
    """
    Acknowledge import findings the policy lists with the same count; report the rest.

    A file and category the policy lists acknowledge their findings only when
    the count matches the code exactly, so the policy can neither hide a new
    site nor keep an entry for one that is gone. ``# noqa`` does not
    acknowledge these categories: each kept site needs a recorded reason.
    """
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for f in findings:
        if f["category"] in IMPORT_CATEGORIES:
            f["acknowledged"] = False
            groups[(f["file"], f["category"])].append(f)
    listed = {(file, category): entry for file, entries in policy["sites"].items() for category, entry in entries.items()}
    for key, group in groups.items():
        entry = listed.get(key)
        if entry is None:
            continue
        if entry["count"] == len(group):
            for f in group:
                f["acknowledged"] = True
        else:
            for f in group:
                f["detail"] += f" (the import policy lists {entry['count']} here, the code has {len(group)})"
    for (file, category), entry in sorted(listed.items()):
        if (file, category) not in groups and not any(fnmatch.fnmatchcase(file, p) for p in exclude):
            findings.append(
                {"category": category, "area": area_of(file), "file": file, "line": 0, "code": "",
                 "detail": f"stale import-policy entry: the policy lists {entry['count']}, the code has none; remove it",
                 "acknowledged": False}
            )


def load_numpy_names(path: Path) -> Tuple[Dict[str, Tuple[int, int]], Dict[str, Tuple[int, int]]]:
    """
    :data:`NUMPY_SINCE` and :data:`NUMPY_REMOVED` merged with a JSON file.

    Parameters
    ----------
    path : pathlib.Path
        ``{"since": {"name": "X.Y"}, "removed": {"name": "X.Y"}}``; either
        key may be left out.

    Returns
    -------
    tuple of dict
        New ``(since, removed)`` tables; the module's are not changed.

    Raises
    ------
    ValueError
        If the file is not that shape.
    """
    try:
        extra = json.loads(path.read_text(encoding="utf-8"))
        since, removed = dict(NUMPY_SINCE), dict(NUMPY_REMOVED)
        for name, version in extra.get("since", {}).items():
            since[name] = _version(version)
        for name, version in extra.get("removed", {}).items():
            removed[name] = _version(version)
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        raise ValueError(f"--numpy-names {path}: expected {{'since': {{name: 'X.Y'}}, 'removed': {{...}}}} ({exc})") from None
    return since, removed


def _numpy_aliases(tree: ast.AST) -> Dict[str, str]:
    """Names a module binds to ``numpy`` or one of its submodules: name -> dotted module."""
    aliases: Dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "numpy" or alias.name.startswith("numpy."):
                    if alias.asname:
                        aliases[alias.asname] = alias.name
                    elif alias.name == "numpy":
                        aliases["numpy"] = "numpy"
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "numpy":
            for alias in node.names:
                if alias.name in ("linalg", "lib", "random", "fft", "ma", "testing", "polynomial"):
                    aliases[alias.asname or alias.name] = f"numpy.{alias.name}"
    return aliases


def _version(text: str) -> Tuple[int, int]:
    major, minor = text.split(".")
    return int(major), int(minor)


def load_stdlib_since(path: Path) -> Dict[str, Dict[str, Tuple[int, int]]]:
    """
    :data:`STDLIB_SINCE` merged with a JSON file of the same shape.

    Parameters
    ----------
    path : pathlib.Path
        ``{"module": {"name": "3.11", "": "3.11"}}``; a module or name in the
        file adds to the table or replaces its version.

    Returns
    -------
    dict
        A new table; :data:`STDLIB_SINCE` is not changed.

    Raises
    ------
    ValueError
        If the file is not that shape.
    """
    try:
        extra = json.loads(path.read_text(encoding="utf-8"))
        merged = {module: dict(names) for module, names in STDLIB_SINCE.items()}
        for module, names in extra.items():
            for name, since in names.items():
                merged.setdefault(module, {})[name] = _version(since)
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        raise ValueError(f"--stdlib-since {path}: expected {{module: {{name: 'X.Y'}}}} ({exc})") from None
    return merged


_NOQA = re.compile(r"#\s*noqa(?::\s*(?P<codes>[A-Za-z0-9, ]+))?", re.IGNORECASE)
_HTTP = ("get", "post", "put", "delete", "head", "patch", "request")
_GENERIC = ("list", "dict", "tuple", "set", "frozenset", "type")


def area_of(rel: str) -> str:
    """
    Return the owning area of a repository-relative path.

    Parameters
    ----------
    rel : str
        Path such as ``scikitplot/corpus/_base.py``.

    Returns
    -------
    str
        The first folder under ``scikitplot/`` (``corpus``); a Sphinx
        extension as ``_sphinx_ext/<name>``; a top-level module as
        ``(package)``.
    """
    parts = rel.split("/")
    if len(parts) > 3 and parts[1] == "_externals" and parts[2] == "_sphinx_ext":
        return "_sphinx_ext" if parts[3].endswith(".py") else f"_sphinx_ext/{parts[3]}"
    return "(package)" if parts[1].endswith(".py") else parts[1]


#: Calls that return a module named by their first argument: their result
#: stands for that module, so ``safe_import("pickle").load`` is ``pickle.load``.
_MODULE_RETURNING = frozenset({"safe_import", "import_module", "importlib.import_module", "__import__"})


def _dotted(node: ast.AST) -> str:
    """Return ``a.b.c`` for a call's function expression, ``""`` otherwise."""
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        names.append(node.id)
        return ".".join(reversed(names))
    if (
        isinstance(node, ast.Call)
        and _dotted(node.func) in _MODULE_RETURNING
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        names.append(node.args[0].value)
        return ".".join(reversed(names))
    return ".".join(reversed(names)) if names else ""


def _keyword(node: ast.Call, name: str) -> ast.AST | None:
    for item in node.keywords:
        if item.arg == name:
            return item.value
    return None


def _encoding_given(node: ast.Call, position: int) -> bool:
    """
    Return whether a call names its encoding or may receive it.

    ``encoding=`` given, the encoding passed by position (``position`` is its
    index), or a ``**mapping`` that can supply it: a splat such as
    ``**UTF8`` (``{"encoding": "utf-8"}``) cannot be decided statically, so
    the check reports only calls whose encoding is provably missing.
    """
    if _keyword(node, "encoding") is not None or len(node.args) > position:
        return True
    return any(item.arg is None for item in node.keywords)


def _is_false(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


def _annotation_needs(annotation: ast.AST) -> Tuple[int, int] | None:
    """Return the Python an evaluated annotation needs: (3, 10) for ``X | Y``, (3, 9) for ``list[...]``."""
    needed = None
    for node in ast.walk(annotation):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return (3, 10)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in _GENERIC:
            needed = (3, 9)
    return needed


#: ``re`` functions that search every position of the text.
_RE_SEARCHING = frozenset({"compile", "sub", "subn", "findall", "finditer", "search", "split"})

#: argparse ``%``-formats ``help`` (and ``usage``) with a dict of the action's
#: fields, so the only safe ``%`` is ``%%`` or ``%(name)`` + a conversion
#: (searched after removing every ``%%``).
_ARGPARSE_PERCENT = re.compile(r"%(?!\([A-Za-z_]\w*\)[#0 +-]*\d*(?:\.\d+)?[diouxXeEfFgGcrsa])")
#: Calls whose ``help``/``usage`` argparse formats that way.
_ARGPARSE_FORMATTED = frozenset({"add_argument", "add_parser", "ArgumentParser"})


def _argparse_bad_percent(node: ast.Call) -> bool:
    """Whether an argparse call's literal ``help``/``usage`` has an unsafe ``%``."""
    for keyword in node.keywords:
        if keyword.arg not in ("help", "usage"):
            continue
        value = keyword.value
        parts = value.values if isinstance(value, ast.JoinedStr) else [value]
        for part in parts:  # f-string: only its literal pieces are known
            if isinstance(part, ast.Constant) and isinstance(part.value, str) and _ARGPARSE_PERCENT.search(part.value.replace("%%", "")):
                return True
    return False
#: An opener, then a repeated class that excludes its closer but not the
#: opener itself: a scan from each unclosed opener runs to the text's end.
_UNBOUNDED_SCAN = re.compile(r"(<|\\{)[^\[]{0,40}?\[\^(?P<cls>[^\]]*)\][*+]")
_GROUP_SYNTAX = re.compile(r"\(\?(?:P<\w+>|<[=!]|P=\w+\))")
_LAZY_TO_CLOSING_TAG = re.compile(r"\.\*\??\)?</")


def _unbounded_scan(pattern: str) -> bool:
    """
    Return whether *pattern* scans from each unclosed opener to the end.

    ``<[^>]*>`` (or ``{[^}]*}``) tried at every ``<`` of a text full of
    them scans to the end each time: quadratic. ``<[^<>]*>`` stops at the
    next opener and is linear. ``(.*?)</tag>`` under ``re.DOTALL`` does the
    same for every opening tag. A pattern anchored at the start (``^``,
    ``\\A``) is tried at one position and is not flagged. A heuristic for a
    sweep, not a proof.

    Examples
    --------
    >>> _unbounded_scan(r"<[^>]+>"), _unbounded_scan(r"<[^<>]+>")
    (True, False)
    >>> _unbounded_scan(r"<object\\b[^<>]*>(.*?)</object>"), _unbounded_scan(r"^<a[^>]*>$")
    (True, False)
    >>> _unbounded_scan(r"(?P<pre>://[^/]+)"), _unbounded_scan(r"(?<=x)[^y]+")
    (False, False)
    """
    if pattern.startswith(("^", "\\A")):
        return False
    # "<" in a group name or a lookbehind is syntax, not an opener.
    pattern = _GROUP_SYNTAX.sub("(", pattern)
    for match in _UNBOUNDED_SCAN.finditer(pattern):
        opener = "<" if match.group(1) == "<" else "{"
        if opener not in match.group("cls"):
            return True
    return bool(_LAZY_TO_CLOSING_TAG.search(pattern))


def _string_constants(tree: ast.AST) -> Dict[str, str]:
    """Return the module's ``NAME = "text"`` (or bytes) assignments, as text."""
    found: Dict[str, str] = {}
    for node in getattr(tree, "body", []):
        targets: List[ast.AST] = []
        value = None
        if isinstance(node, ast.Assign):
            targets, value = list(node.targets), node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        text = _pattern_text(value, {}) if value is not None else None
        if text is None:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                found[target.id] = text
    return found


def _pattern_text(node: ast.AST, constants: Dict[str, str]) -> str | None:
    """
    Return a regex argument's text: a str or bytes literal, or a module constant.

    Bytes are decoded as Latin-1, which maps every byte to one character,
    so the shape check sees the same pattern.
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return node.value
        if isinstance(node.value, bytes):
            return node.value.decode("latin-1")
        return None
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    return None


class _Checker(ast.NodeVisitor):
    """Collect findings of one parsed file."""

    def __init__(
        self,
        emit: Any,
        future_annotations: bool,
        xml_aliases: frozenset,
        constants: Dict[str, str] | None = None,
        stdlib_since: Dict[str, Dict[str, Tuple[int, int]]] | None = None,
        numpy: Dict[str, Any] | None = None,
    ) -> None:
        self.emit = emit
        self.future = future_annotations
        self.xml_aliases = xml_aliases  # names bound to xml.etree / xml.dom.minidom
        self.constants = constants or {}  # module-level NAME = "pattern"
        self.depth = 0  # function nesting
        self.stdlib_since = stdlib_since if stdlib_since is not None else STDLIB_SINCE
        self.shielded = 0  # inside `if TYPE_CHECKING:` or `try: ... except ImportError`
        self.gate: Tuple[int, int] = (0, 0)  # inside `if sys.version_info >= gate:`
        self.numpy = numpy or {}  # {"aliases", "since", "removed", "floor"}
        self.attr_shielded = 0  # inside `try: ... except AttributeError` or `if hasattr(...)`
        self.numpy_at_least: Tuple[int, int] = (0, 0)  # inside `if <numpy version> >= X:`
        self.numpy_below: Tuple[int, int] = (99, 0)  # inside `if <numpy version> < X:`

    def _new_stdlib(self, node: Any, module: str, names: Sequence[str]) -> None:
        if self.depth or self.shielded:
            return  # runs only when called, or never, or has a fallback
        table = self.stdlib_since.get(module)
        if not table:
            return
        if "" in table:
            if table[""] > self.gate:
                self.emit("floor-stdlib-name", node, module, table[""])
            return
        for name in names:
            if name in table and table[name] > self.gate:
                self.emit("floor-stdlib-name", node, f"{module}.{name}", table[name])

    def _numpy_name(self, node: Any, dotted: str) -> None:
        """Emit for ``dotted`` (``numpy.linalg.vector_norm``) if newer or removed."""
        if not self.numpy or self.shielded or self.attr_shielded:
            return
        parts = dotted.split(".")[1:]  # without "numpy"
        for key in (".".join(parts[:2]), parts[0] if parts else ""):
            if key in self.numpy["since"]:
                since = self.numpy["since"][key]
                if since > self.numpy["floor"] and since > self.numpy_at_least:
                    self.emit("numpy-floor-name", node, f"numpy.{key}", (99, 0))
                return
            if key in self.numpy["removed"]:
                if self.numpy_below > self.numpy["removed"][key]:  # `< X` with X <= removal is safe
                    self.emit("numpy-removed-name", node, f"numpy.{key}", (99, 0))
                return

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain, base = [], node
        while isinstance(base, ast.Attribute):
            chain.append(base.attr)
            base = base.value
        aliases = self.numpy.get("aliases", {}) if self.numpy else {}
        if isinstance(base, ast.Name) and base.id in aliases:
            self._numpy_name(node, ".".join([aliases[base.id], *reversed(chain)]))
            return  # the inner attributes are part of this name
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._new_stdlib(node, alias.name, [])
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module:
            self._new_stdlib(node, node.module, [a.name for a in node.names])
            if node.module == "numpy":
                for alias in node.names:
                    self._numpy_name(node, f"numpy.{alias.name}")
            elif node.module.startswith("numpy."):
                self._numpy_name(node, node.module)  # the submodule itself, once
                for alias in node.names:
                    key = f"{node.module}.{alias.name}"
                    if ".".join(key.split(".")[1:3]) in self.numpy.get("since", {}):
                        self._numpy_name(node, key)
        self.generic_visit(node)

    def _visit_gated(self, nodes: Sequence[Any], gate: Tuple[int, int]) -> None:
        outer, self.gate = self.gate, max(self.gate, gate)
        for child in nodes:
            self.visit(child)
        self.gate = outer

    def visit_If(self, node: ast.If) -> None:
        test = node.test
        checking = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
            isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
        )
        if _is_hasattr(test):
            # `if hasattr(np, "x"):` runs its body only where the name exists.
            self.visit(test)
            self.attr_shielded += 1
            for child in node.body:
                self.visit(child)
            self.attr_shielded -= 1
            for child in node.orelse:
                self.visit(child)
            return
        npgate = _numpy_gate(test)
        if npgate is not None:
            self.visit(test)
            newer, bound = npgate
            saved = (self.numpy_at_least, self.numpy_below)
            if newer:
                self.numpy_at_least = max(self.numpy_at_least, bound)
            else:
                self.numpy_below = min(self.numpy_below, bound)
            for child in node.body:
                self.visit(child)
            self.numpy_at_least, self.numpy_below = saved
            if newer:
                self.numpy_below = min(self.numpy_below, bound)
            else:
                self.numpy_at_least = max(self.numpy_at_least, bound)
            for child in node.orelse:
                self.visit(child)
            self.numpy_at_least, self.numpy_below = saved
            return
        gate = _version_gate(test)
        if gate is not None:
            # `if sys.version_info >= V:` runs its body on V+ only; `< V` its else.
            self.visit(test)
            newer, bound = gate
            self._visit_gated(node.body, bound if newer else self.gate)
            self._visit_gated(node.orelse, self.gate if newer else bound)
            return
        if not checking:
            self.generic_visit(node)
            return
        self.visit(test)
        self.shielded += 1
        for child in node.body:
            self.visit(child)
        self.shielded -= 1
        for child in node.orelse:
            self.visit(child)

    def visit_Try(self, node: Any) -> None:
        caught = set()
        for handler in node.handlers:
            kinds = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
            caught.update(_dotted(k) for k in kinds if k is not None)
            if handler.type is None:
                caught.add("BaseException")
        guarded = bool(caught & {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"})
        attr_guarded = bool(caught & {"AttributeError", "Exception", "BaseException"})
        self.shielded += guarded
        self.attr_shielded += attr_guarded
        for child in node.body:
            self.visit(child)
        self.shielded -= guarded
        self.attr_shielded -= attr_guarded
        for child in node.handlers + node.orelse + node.finalbody:
            self.visit(child)

    visit_TryStar = visit_Try

    def visit_Call(self, node: ast.Call) -> None:  # noqa: C901, PLR0912
        name = _dotted(node.func)
        last = name.rsplit(".", 1)[-1]
        # Decided by the call's shape, not its dotted name: ``Path(p).open``
        # has the dotted name ``open``, like the builtin.
        builtin = (isinstance(node.func, ast.Name) and node.func.id == "open") or name in ("io.open", "codecs.open")
        method = (
            not builtin
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "open"
            and (
                name.split(".")[0] in ("Path", "path", "pathlib")
                or (isinstance(node.func.value, ast.Call) and _dotted(node.func.value.func) in ("Path", "pathlib.Path"))
            )
        )
        if builtin or method:
            # open(file, mode, buffering, encoding) and io/codecs.open take the
            # file first; Path.open(mode, buffering, encoding) does not.
            first = 1 if builtin else 0
            mode = node.args[first] if len(node.args) > first else _keyword(node, "mode")
            text = mode.value if isinstance(mode, ast.Constant) else ("r" if mode is None else None)
            if isinstance(text, str) and "b" not in text and not _encoding_given(node, first + 2):
                self.emit("open-without-encoding", node)
        if last in ("read_text", "write_text") and isinstance(node.func, ast.Attribute):
            # read_text(encoding, errors); write_text(data, encoding, errors)
            if not _encoding_given(node, 0 if last == "read_text" else 1):
                self.emit("path-text-without-encoding", node)
        if name in ("pickle.load", "pickle.loads", "cloudpickle.load", "cloudpickle.loads", "dill.load", "dill.loads"):
            self.emit("pickle-load", node)
        if name == "joblib.load":
            self.emit("joblib-load", node)
        if name in ("np.load", "numpy.load") and _keyword(node, "allow_pickle") is not None and not _is_false(_keyword(node, "allow_pickle")):
            self.emit("numpy-allow-pickle", node)
        if name == "torch.load" and _keyword(node, "weights_only") is None:
            self.emit("torch-load-without-weights-only", node)
        if name in ("yaml.load", "yaml.load_all") and _keyword(node, "Loader") is None and len(node.args) < 2:
            self.emit("yaml-unsafe-load", node)
        if name in ("eval", "exec", "builtins.eval", "builtins.exec"):
            self.emit("eval-exec", node)
        if (name.startswith("subprocess.") or last in ("Popen", "check_output", "check_call")) and _keyword(node, "shell") is not None and not _is_false(_keyword(node, "shell")):
            self.emit("subprocess-shell", node)
        if name in ("os.system", "os.popen"):
            self.emit("os-system", node)
        if name in ("tempfile.mktemp", "mktemp"):
            self.emit("tempfile-mktemp", node)
        if last == "extractall" and isinstance(node.func, ast.Attribute) and _keyword(node, "filter") is None:
            self.emit("extractall-without-filter", node)
        if name.startswith("requests.") and last in _HTTP and _keyword(node, "timeout") is None:
            self.emit("requests-without-timeout", node)
        if last == "urlopen" and _keyword(node, "timeout") is None and len(node.args) < 3:
            self.emit("urlopen-without-timeout", node)
        if name in ("hashlib.md5", "hashlib.sha1") and _keyword(node, "usedforsecurity") is None:
            self.emit("weak-hash", node)
        if last in ("parse", "fromstring", "parseString", "iterparse", "XML") and (
            name.startswith(("xml.etree.", "xml.dom.minidom.")) or name.split(".")[0] in self.xml_aliases
        ):
            self.emit("stdlib-xml-parse", node)
        if name.split(".")[0] in ("re", "regex") and last in _RE_SEARCHING and node.args:
            pattern = _pattern_text(node.args[0], self.constants)
            if pattern is not None and _unbounded_scan(pattern):
                self.emit("regex-unbounded-scan", node)
        if name == "print" and self.depth:
            self.emit("print-in-library", node)
        if last in _ARGPARSE_FORMATTED and _argparse_bad_percent(node):
            self.emit("argparse-help-percent", node)
        if last in ("removeprefix", "removesuffix") and isinstance(node.func, ast.Attribute):
            self.emit("floor-str-removeprefix", node)
        if name == "zip" and _keyword(node, "strict") is not None:
            self.emit("floor-zip-strict", node)
        if name in ("isinstance", "issubclass") and len(node.args) == 2 and isinstance(node.args[1], ast.BinOp) and isinstance(node.args[1].op, ast.BitOr):
            self.emit("floor-isinstance-union", node)
        self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert) -> None:
        self.emit("assert-in-library", node)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        broad = node.type is None or (isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException"))
        if broad and len(node.body) == 1 and isinstance(node.body[0], (ast.Pass, ast.Continue)):
            self.emit("silent-broad-except", node)
        if node.type is None:
            self.emit("bare-except", node)
        self.generic_visit(node)

    def _function(self, node: Any) -> None:
        defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
        for default in defaults:
            if isinstance(default, (ast.List, ast.Dict, ast.Set)) or (
                isinstance(default, ast.Call) and _dotted(default.func) in ("list", "dict", "set") and not default.args
            ):
                self.emit("mutable-default", node, node.name)
                break
        if not self.future:
            arguments = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            annotations = [a.annotation for a in arguments if a.annotation is not None]
            annotations += [a.annotation for a in (node.args.vararg, node.args.kwarg) if a is not None and a.annotation is not None]
            if node.returns is not None:
                annotations.append(node.returns)
            needs = [n for n in map(_annotation_needs, annotations) if n is not None]
            if needs:
                self.emit("floor-annotation", node, node.name, max(needs))
        self.depth += 1
        for field, value in ast.iter_fields(node):
            if field == "returns" and self.future:
                continue  # a string, never evaluated
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.AST):
                    self.visit(child)
        self.depth -= 1

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function

    def visit_arg(self, node: ast.arg) -> None:
        if not self.future:  # with it, the annotation is a string, never evaluated
            self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        # A local variable's annotation is never evaluated; a module or class
        # one is, unless annotations are strings.
        if not (self.future or self.depth):
            self.visit(node.annotation)
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)


def _identifiers(node: Any) -> List[str]:
    """Every name and attribute in an expression, in order."""
    found = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            found.append(sub.id)
        elif isinstance(sub, ast.Attribute):
            found.append(sub.attr)
    return found


def _numpy_gate(test: Any):
    """
    Read a NumPy version test in an ``if``.

    Recognised: a comparison whose left side names NumPy (``np``, ``numpy``,
    ``np_*``, ``numpy_*``, ``NumpyVersion``) and a version (an identifier
    with ``version`` in it), against ``"X.Y[.Z]"``, a call on one
    (``parse_version("2.0")``) or a tuple ``(X, Y)``. ``np_version >=
    parse_version("1.25.0")`` and ``np.lib.NumpyVersion(np.__version__) >=
    "1.25.0"`` are two such tests.

    Returns
    -------
    tuple or None
        ``(True, (X, Y))`` when the body runs on NumPy X.Y and newer,
        ``(False, (X, Y))`` when it runs below X.Y, ``None`` otherwise.
    """
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1):
        return None
    names = [n.lower() for n in _identifiers(test.left)]
    if not (any(n in ("np", "numpy", "numpyversion") or n.startswith(("np_", "numpy_")) for n in names)
            and any("version" in n for n in names)):
        return None
    right = test.comparators[0]
    if isinstance(right, ast.Call) and right.args:
        right = right.args[0]
    if isinstance(right, ast.Constant) and isinstance(right.value, str):
        match = re.match(r"(\d+)\.(\d+)", right.value)
        if not match:
            return None
        bound = (int(match.group(1)), int(match.group(2)))
    elif isinstance(right, ast.Tuple) and len(right.elts) >= 2 and all(
        isinstance(e, ast.Constant) and isinstance(e.value, int) for e in right.elts[:2]
    ):
        bound = (right.elts[0].value, right.elts[1].value)
    else:
        return None
    op = test.ops[0]
    if isinstance(op, ast.GtE):
        return True, bound
    if isinstance(op, ast.Gt):
        return True, (bound[0], bound[1] + 1)
    if isinstance(op, ast.Lt):
        return False, bound
    if isinstance(op, ast.LtE):
        return False, (bound[0], bound[1] + 1)
    return None


def _is_hasattr(test: Any) -> bool:
    """Whether an ``if`` test is ``hasattr(...)`` (alone, or the first of an ``and``)."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) and test.values:
        test = test.values[0]
    return isinstance(test, ast.Call) and _dotted(test.func) == "hasattr"


def _version_gate(test: Any):
    """
    Read ``sys.version_info >= (X, Y)`` (or ``>``, ``<``, ``<=``) in an ``if``.

    Returns
    -------
    tuple or None
        ``(True, (X, Y))`` when the body runs only on X.Y and newer,
        ``(False, (X, Y))`` when the ``else`` does, ``None`` otherwise.
    """
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and _dotted(test.left) == "sys.version_info"):
        return None
    right = test.comparators[0]
    if not (isinstance(right, ast.Tuple) and len(right.elts) >= 2
            and all(isinstance(e, ast.Constant) and isinstance(e.value, int) for e in right.elts[:2])):
        return None
    bound = (right.elts[0].value, right.elts[1].value)
    op = test.ops[0]
    if isinstance(op, ast.GtE):
        return True, bound
    if isinstance(op, ast.Gt):
        return True, (bound[0], bound[1] + 1)
    if isinstance(op, ast.Lt):
        return False, bound
    if isinstance(op, ast.LtE):
        return False, (bound[0], bound[1] + 1)
    return None


def _xml_aliases(tree: ast.AST) -> frozenset:
    """Return the names a module binds to ``xml.etree.*`` or ``xml.dom.minidom``."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(("xml.etree", "xml.dom.minidom")) and alias.asname:
                    names.add(alias.asname)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(("xml.etree", "xml.dom")):
            names.update(alias.asname or alias.name for alias in node.names)
    return frozenset(names)


def _is_test(rel: str) -> bool:
    parts = rel.split("/")
    return "tests" in parts[:-1] or parts[-1].startswith("test_") or parts[-1] == "conftest.py"


def _excluded(rel: str, exclude: Sequence[str]) -> bool:
    if rel.startswith(VENDORED) or _is_test(rel):
        return True
    return any(fnmatch.fnmatchcase(rel, pattern) for pattern in exclude)


def _acknowledged(line: str, category: str) -> bool:
    match = _NOQA.search(line)
    if not match:
        return False
    codes = match.group("codes")
    if not codes:
        return True
    given = {c.strip().upper() for c in codes.split(",") if c.strip()}
    return bool(given & set(CATEGORIES[category][1]))


def sweep(
    root: Path,
    *,
    floor: Tuple[int, int] = (3, 8),
    exclude: Sequence[str] = (),
    stdlib_since: Dict[str, Dict[str, Tuple[int, int]]] | None = None,
    numpy_floor: Tuple[int, int] = (1, 20),
    numpy_names: Tuple[Dict[str, Tuple[int, int]], Dict[str, Tuple[int, int]]] | None = None,
    lazy_inits: Dict[str, Dict[str, str]] | None = None,
    import_policy: Dict[str, Any] | None = None,
    import_areas: str = "policy",
) -> List[Dict[str, Any]]:
    """
    Return every finding under ``root/scikitplot``, sorted by file and line.

    Parameters
    ----------
    root : pathlib.Path
        Repository checkout (holds ``scikitplot/``).
    floor : tuple of (int, int), optional
        Lowest Python the code must run on; floor checks for constructs
        that need a newer one. Default: ``(3, 8)``.
    exclude : sequence of str, optional
        ``fnmatch`` patterns of repository-relative paths to leave out.
    stdlib_since : dict, optional
        The table for ``floor-stdlib-name``; default :data:`STDLIB_SINCE`
        (see :func:`load_stdlib_since`).
    numpy_floor : tuple of (int, int), optional
        Oldest NumPy the code must run on (Rule 174); default ``(1, 20)``.
    numpy_names : tuple of dict, optional
        ``(since, removed)`` tables for the NumPy categories; default
        :data:`NUMPY_SINCE` and :data:`NUMPY_REMOVED` (see
        :func:`load_numpy_names`).
    lazy_inits : dict, optional
        The lazy package-init policy (:func:`load_lazy_inits`); default: the
        checkout's :data:`LAZY_INIT_POLICY`, or none when it has no such file.
    import_policy : dict, optional
        The import-resolution policy (:func:`load_import_policy`); default:
        the checkout's :data:`IMPORT_POLICY`, or none when it has no such file.
    import_areas : {"policy", "all"}, optional
        Where the :data:`IMPORT_CATEGORIES` run: the policy's enforced areas
        (default), or every first-party file (a report; only the policy's
        sites are acknowledged).

    Returns
    -------
    list of dict
        ``category``, ``area``, ``file``, ``line``, ``code`` (the source
        line, stripped, at most 160 characters), ``detail`` and
        ``acknowledged``.

    Raises
    ------
    ValueError
        If ``root/scikitplot`` is not a folder, or ``import_areas`` is
        neither ``"policy"`` nor ``"all"``.

    Notes
    -----
    Test files are left out of every category except the
    :data:`IMPORT_CATEGORIES`, which read test files inside the areas they run
    in: there the import names which module identity a test exercises.
    """
    package = root / "scikitplot"
    if not package.is_dir():
        raise ValueError(f"sweep_static: {package} is not a folder.")
    if import_areas not in {"policy", "all"}:
        raise ValueError(f"sweep_static: import_areas must be 'policy' or 'all', not {import_areas!r}.")
    if import_policy is None:
        path = root / IMPORT_POLICY
        import_policy = load_import_policy(path) if path.is_file() else {"enforced": (), "sites": {}}
    findings: List[Dict[str, Any]] = []
    if lazy_inits is None:
        policy = root / LAZY_INIT_POLICY
        lazy_inits = load_lazy_inits(policy) if policy.is_file() else {}
    lazy_seen: set = set()
    for path in sorted(package.rglob("*.py"), key=lambda p: p.relative_to(root).as_posix()):
        rel = path.relative_to(root).as_posix()
        imports_here = import_areas == "all" or rel.startswith(tuple(import_policy["enforced"]))
        if rel.startswith(VENDORED) or any(fnmatch.fnmatchcase(rel, pattern) for pattern in exclude):
            continue
        test_file = _is_test(rel)
        if test_file and not imports_here:
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        lines = source.splitlines()

        def emit(
            category: str,
            node: Any,
            detail: str = "",
            needed: Tuple[int, int] | None = None,
            rel: str = rel,
            lines: List[str] = lines,
        ) -> None:
            needed = needed or CATEGORIES[category][0]
            if needed is not None and tuple(floor) >= needed:
                return
            number = getattr(node, "lineno", 0)
            text = lines[number - 1] if 0 < number <= len(lines) else ""
            findings.append(
                {
                    "category": category,
                    "area": area_of(rel),
                    "file": rel,
                    "line": number,
                    "code": text.strip()[:160],
                    "detail": detail,
                    "acknowledged": _acknowledged(text, category),
                }
            )

        if test_file:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    test_tree = ast.parse(source)
            except SyntaxError:
                continue
            _import_resolution(test_tree, emit, _relative_possible(path, package))
            continue

        for number, line in _encoding_lookalikes(lines):
            emit("encoding-lookalike", _Line(number), f"read as encoding {line!r} by a loose PEP 263 match")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                tree = ast.parse(source)
            except SyntaxError as exc:
                findings.append(
                    {"category": "floor-syntax", "area": area_of(rel), "file": rel, "line": exc.lineno or 0,
                     "code": (exc.text or "").strip()[:160], "detail": f"does not parse here: {exc.msg}", "acknowledged": False}
                )
                continue
            try:
                ast.parse(source, feature_version=tuple(floor))
            except SyntaxError as exc:
                findings.append(
                    {"category": "floor-syntax", "area": area_of(rel), "file": rel, "line": exc.lineno or 0,
                     "code": (exc.text or "").strip()[:160], "detail": exc.msg, "acknowledged": False}
                )
        future = any(
            isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names)
            for n in tree.body
        )
        since, removed = numpy_names or (NUMPY_SINCE, NUMPY_REMOVED)
        numpy = {"aliases": _numpy_aliases(tree), "since": since, "removed": removed, "floor": tuple(numpy_floor)}
        _Checker(emit, future, _xml_aliases(tree), _string_constants(tree), stdlib_since, numpy).visit(tree)
        _doctest_hidden_names(tree, emit)
        if imports_here:
            _import_resolution(tree, emit, _relative_possible(path, package))
        if path.name == "__init__.py":
            lazy = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "__getattr__"), None)
            if lazy is not None:
                lazy_seen.add(rel)
                if rel not in lazy_inits:
                    emit("lazy-package-init", lazy, "not in the lazy-init policy; use the simple form, or record the kind and why")
    for rel in sorted(set(lazy_inits) - lazy_seen):
        if _excluded(rel, exclude):
            continue
        findings.append(
            {"category": "lazy-package-init", "area": area_of(rel), "file": rel, "line": 0, "code": "",
             "detail": "stale policy entry: this package __init__.py defines no __getattr__ (or is gone); remove it",
             "acknowledged": False}
        )
    _apply_import_policy(findings, import_policy, exclude)
    findings.sort(key=lambda f: (f["file"], f["line"], f["category"]))
    return findings


#: PEP 263's pattern without its "comment line" condition, as some tools apply it.
_CODING = re.compile(r"coding[:=][ \t]*([-\w.]+)")


class _Line:
    """A position for :func:`sweep`'s ``emit`` where there is no AST node."""

    def __init__(self, lineno: int) -> None:
        self.lineno = lineno


def _encoding_lookalikes(lines: Sequence[str]) -> List[Tuple[int, str]]:
    """
    Return ``(line, name)`` for each false encoding declaration in lines 1-2.

    Parameters
    ----------
    lines : sequence of str
        The file's lines.

    Returns
    -------
    list of tuple of (int, str)
        Lines whose ``coding[:=]NAME`` names no codec. Python reads a
        declaration only from a comment, so a docstring such as ``Canonical
        encoding: the rule ...`` is harmless to it; the CodeQL Python
        extractor applies the pattern to the line anyway, takes ``the`` as
        the encoding and reports the file as unparsable. A real codec name
        (``# -*- coding: utf-8 -*-``, or ``encoding: utf-8`` in prose) is
        not reported.
    """
    found = []
    for number, line in enumerate(lines[:2], start=1):
        match = _CODING.search(line)
        if match is None:
            continue
        try:
            codecs.lookup(match.group(1))
        except LookupError:
            found.append((number, match.group(1)))
    return found


def _is_type_checking(test: Any) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _bound(statements: Sequence[Any]) -> set:
    """Names a sequence of statements binds (imports, defs, classes, assignment targets)."""
    names = set()
    for node in statements:
        for sub in ast.walk(node):
            if isinstance(sub, (ast.Import, ast.ImportFrom)):
                names.update((a.asname or a.name).split(".")[0] for a in sub.names)
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(sub.name)
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                names.add(sub.id)
    return names


def _examples(text: str) -> List[Tuple[int, str]]:
    """``(offset of its first line in text, source)`` of each ``>>>`` example."""
    found: List[Tuple[int, List[str]]] = []
    for offset, line in enumerate(text.splitlines()):
        body = line.strip()
        if body.startswith(">>>"):
            found.append((offset, [body[4:] if body.startswith(">>> ") else body[3:]]))
        elif body.startswith("...") and found:
            found[-1][1].append(body[4:] if body.startswith("... ") else body[3:])
    return [(offset, "\n".join(lines)) for offset, lines in found]


def _doctest_hidden_names(tree: ast.Module, emit: Any) -> None:
    """
    Report docstring examples that load a name imported only for type checkers.

    A doctest runs with the module's globals; a name the module imports only
    under a top-level ``if TYPE_CHECKING:`` (Rule 175) is not there, so an
    example that uses it without importing it raises ``NameError``. An
    example may bind the name itself (an earlier example, or the example's
    own code, such as an import inside a function it defines).
    """
    hidden = set()
    rest = []
    for node in tree.body:
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            hidden |= _bound(node.body)
            rest.extend(node.orelse)
        else:
            rest.append(node)
    hidden -= _bound(rest)
    if not hidden:
        return
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) or not node.body:
            continue
        first = node.body[0]
        if not (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)):
            continue
        seen: set = set()
        for offset, source in _examples(first.value.value):
            try:
                example = ast.parse(source)
            except SyntaxError:
                continue  # output-only or partial lines: nothing to check
            local = _bound(example.body)  # bound by the example itself (an import in its own function, say)
            for sub in ast.walk(example):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in hidden and sub.id not in seen | local:
                    emit("doctest-type-checking-name", _At(first.lineno + offset), sub.id)
                    seen.add(sub.id)  # once per docstring
            seen |= _bound(example.body) & hidden


class _At:
    """A line number in the shape :func:`sweep`'s ``emit`` reads."""

    def __init__(self, lineno: int) -> None:
        self.lineno = lineno


def write_import_policy(
    findings: Sequence[Dict[str, Any]], path: Path, *, allow_new: bool = False
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Rewrite the import policy's ``sites`` from a sweep; counts only fall.

    Parameters
    ----------
    findings : sequence of dict
        From :func:`sweep` with the policy at ``path`` (stale entries included).
    path : pathlib.Path
        The policy file; its ``format``, ``about`` and ``enforced`` are kept,
        and so are each kept site's ``kind`` and ``why``.
    allow_new : bool, optional
        Allow a site to be added or its count to rise (starting the ratchet,
        or a decision recorded in the commit). Default ``False``.

    Returns
    -------
    data : dict
        The policy as written.
    grew : list of str
        ``file: category`` entries that would be added or rise; when
        ``allow_new`` is false and this is not empty, nothing is written.

    Raises
    ------
    ValueError
        If the policy at ``path`` is invalid (:func:`load_import_policy`).
    """
    current = load_import_policy(path)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    counts: Counter = Counter(
        (f["file"], f["category"]) for f in findings if f["category"] in IMPORT_CATEGORIES and f["line"] > 0
    )
    sites: Dict[str, Dict[str, Dict[str, Any]]] = {}
    grew: List[str] = []
    for (file, category), count in sorted(counts.items()):
        if not file.startswith(current["enforced"]):
            continue
        old = current["sites"].get(file, {}).get(category)
        if old is None or count > old["count"]:
            grew.append(f"{file}: {category}")
        entry = {"kind": old["kind"], "why": old["why"]} if old else {"kind": "ratchet", "why": IMPORT_RATCHET_WHY}
        sites.setdefault(file, {})[category] = {"kind": entry["kind"], "count": count, "why": entry["why"]}
    data = {key: raw[key] for key in ("format", "about", "enforced") if key in raw}
    data["sites"] = sites
    if grew and not allow_new:
        return data, grew
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return data, grew


def summary(findings: Sequence[Dict[str, Any]]) -> List[str]:
    """
    Return one line per category: new and acknowledged counts, top areas.

    Parameters
    ----------
    findings : sequence of dict
        From :func:`sweep`.

    Returns
    -------
    list of str
        Sorted by category name.
    """
    new: Dict[str, Counter] = defaultdict(Counter)
    known: Counter = Counter()
    for f in findings:
        if f["acknowledged"]:
            known[f["category"]] += 1
        else:
            new[f["category"]][f["area"]] += 1
    lines = []
    for category in sorted(set(new) | set(known)):
        areas = new[category]
        top = ", ".join(f"{a} {n}" for a, n in sorted(areas.items(), key=lambda kv: (-kv[1], kv[0]))[:6])
        lines.append(f"{category:32} new {sum(areas.values()):4}  acknowledged {known[category]:4}  {top}")
    return lines


def _numpy_floor(text: str) -> Tuple[int, int]:
    match = re.fullmatch(r"(\d+)\.(\d+)", text)
    if not match:
        raise argparse.ArgumentTypeError(f"NumPy floor must look like 1.20; got {text!r}")
    return int(match.group(1)), int(match.group(2))


def _floor(text: str) -> Tuple[int, int]:
    match = re.fullmatch(r"3\.(\d+)", text)
    if not match:
        raise argparse.ArgumentTypeError(f"floor must look like 3.8; got {text!r}")
    return 3, int(match.group(1))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--floor", type=_floor, default=(3, 8), metavar="X.Y")
    parser.add_argument("--exclude", action="append", default=[], metavar="GLOB")
    parser.add_argument("--json", type=Path, default=None, metavar="OUT")
    parser.add_argument("--list", choices=sorted(CATEGORIES), default=None, metavar="CATEGORY")
    parser.add_argument("--fail-on", action="append", default=[], choices=sorted(CATEGORIES), metavar="CATEGORY")
    parser.add_argument("--categories", action="store_true", help="describe every category and exit")
    parser.add_argument("--stdlib-since", type=Path, default=None, metavar="FILE.json",
                        help="extend or override the floor-stdlib-name table")
    parser.add_argument("--numpy-floor", type=_numpy_floor, default=(1, 20), metavar="X.Y",
                        help="oldest NumPy the code must run on (default 1.20, Rule 174)")
    parser.add_argument("--lazy-inits", type=Path, default=None, metavar="FILE.json",
                        help=f"lazy package-init policy (Rule 176; default: {LAZY_INIT_POLICY})")
    parser.add_argument("--numpy-names", type=Path, default=None, metavar="FILE.json",
                        help="extend or override the numpy-floor-name / numpy-removed-name tables")
    parser.add_argument("--import-policy", type=Path, default=None, metavar="FILE.json",
                        help=f"import-resolution policy (default: {IMPORT_POLICY})")
    parser.add_argument("--import-areas", choices=("policy", "all"), default="policy",
                        help="run the import-* categories in the policy's enforced areas (default) or everywhere")
    parser.add_argument("--write-import-policy", action="store_true",
                        help="rewrite the import policy's sites from this sweep; counts only fall")
    parser.add_argument("--allow-new", action="store_true",
                        help="with --write-import-policy: allow a site to be added or rise")
    args = parser.parse_args(argv)
    if args.allow_new and not args.write_import_policy:
        parser.error("--allow-new needs --write-import-policy")
    if args.write_import_policy and args.import_areas != "policy":
        parser.error("--write-import-policy reads the enforced areas only; drop --import-areas all")
    if args.categories:
        for name in sorted(CATEGORIES):
            print(f"{name:32} {CATEGORIES[name][2]}")  # noqa: T201
        return 0
    try:
        table = load_stdlib_since(args.stdlib_since) if args.stdlib_since else None
        names = load_numpy_names(args.numpy_names) if args.numpy_names else None
        lazy_inits = load_lazy_inits(args.lazy_inits) if args.lazy_inits else None
        policy_path = args.import_policy or args.root / IMPORT_POLICY
        import_policy = load_import_policy(policy_path) if args.import_policy or policy_path.is_file() else None
        findings = sweep(
            args.root, floor=args.floor, exclude=args.exclude, stdlib_since=table,
            numpy_floor=args.numpy_floor, numpy_names=names, lazy_inits=lazy_inits,
            import_policy=import_policy, import_areas=args.import_areas,
        )
        if args.write_import_policy:
            if args.exclude:
                parser.error("--write-import-policy needs the whole tree; drop --exclude")
            _, grew = write_import_policy(findings, policy_path, allow_new=args.allow_new)
            if grew and not args.allow_new:
                for entry in grew:
                    print(f"would add or raise: {entry}", file=sys.stderr)  # noqa: T201
                print(f"{len(grew)} import-policy entr(y/ies) would grow; fix them, or pass --allow-new.", file=sys.stderr)  # noqa: T201
                return 1
            print(f"wrote {policy_path}")  # noqa: T201
            return 0
    except ValueError as exc:
        parser.error(str(exc))
    if args.list:
        for f in findings:
            if f["category"] == args.list:
                mark = " (acknowledged)" if f["acknowledged"] else ""
                print(f"{f['file']}:{f['line']}: {f['code']}{mark}")  # noqa: T201
    else:
        for line in summary(findings):
            print(line)  # noqa: T201
    if args.json is not None:
        data = {"format": FORMAT, "floor": ".".join(map(str, args.floor)), "findings": findings}
        args.json.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    failing = [f for f in findings if f["category"] in args.fail_on and not f["acknowledged"]]
    if failing:
        print(f"{len(failing)} unacknowledged finding(s) in {', '.join(sorted(set(args.fail_on)))}.", file=sys.stderr)  # noqa: T201
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
