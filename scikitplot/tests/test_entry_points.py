"""
A package's ``__init__`` must not import its own ``__main__`` module.

If it does, ``python -m <package>`` imports the package (and with it
``<package>.__main__``) before runpy executes ``__main__.py`` as
``__main__``. The module then runs twice, as two module objects, and runpy
warns: ``RuntimeWarning: '<package>.__main__' found in sys.modules after
import of package ...``, an error under ``-W error``. ``scikitplot.mcp``
had this (PR 1054); this test keeps every package free of it.

Notes
-----
**Developer notes.** The check reads each ``__init__.py`` that sits next to
a ``__main__.py`` with :mod:`ast`; nothing is imported, so it needs no
optional dependency and runs on every supported Python. It looks at every
import statement, including those inside functions, because a lazy import
in ``__getattr__`` is the fix and must stay allowed: only imports that run
when the package is imported, at module scope or in a module-scope ``try``
or ``if`` block, are refused. ``if TYPE_CHECKING:`` blocks never run and
are skipped.
"""

import ast
from pathlib import Path

import pytest

_PACKAGE = Path(__file__).resolve().parents[1]


def _entry_point_packages():
    """Return each package directory that holds both ``__init__.py`` and ``__main__.py``."""
    return sorted(
        main.parent
        for main in _PACKAGE.rglob("__main__.py")
        if (main.parent / "__init__.py").is_file() and "tests" not in main.parts
    )


def _is_type_checking(test):
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _import_time_statements(body):
    """Yield statements of ``body`` that run when the module is imported."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.If):
            if not _is_type_checking(node.test):
                yield from _import_time_statements(node.body)
            yield from _import_time_statements(node.orelse)
            continue
        if isinstance(node, ast.Try):
            for block in (node.body, node.orelse, node.finalbody):
                yield from _import_time_statements(block)
            for handler in node.handlers:
                yield from _import_time_statements(handler.body)
            continue
        yield node


def own_main_imports(init_source, package):
    """
    Return the lines of ``init_source`` that import ``package``'s ``__main__``.

    Parameters
    ----------
    init_source : str
        Source of the package's ``__init__.py``.
    package : str
        Dotted name of the package, for absolute imports.

    Returns
    -------
    list of int
        Line numbers of import-time imports of the package's ``__main__``.
    """
    target = f"{package}.__main__"
    lines = []
    for node in _import_time_statements(ast.parse(init_source).body):
        if isinstance(node, ast.ImportFrom):
            relative = node.level == 1
            module = node.module or ""
            if relative and module == "__main__":
                lines.append(node.lineno)
            elif relative and not module and any(a.name == "__main__" for a in node.names):
                lines.append(node.lineno)
            elif node.level == 0 and (module == target or (
                module == package and any(a.name == "__main__" for a in node.names)
            )):
                lines.append(node.lineno)
        elif isinstance(node, ast.Import):
            if any(a.name == target for a in node.names):
                lines.append(node.lineno)
    return lines


@pytest.mark.parametrize(
    "init_source,expected",
    [
        ("from . import __main__\n", [1]),
        ("from . import _core, __main__\n", [1]),
        ("from .__main__ import *\n", [1]),
        ("import scikitplot.demo.__main__\n", [1]),
        ("from scikitplot.demo import __main__\n", [1]),
        ("from scikitplot.demo.__main__ import main\n", [1]),
        ("try:\n    from .__main__ import main\nexcept ImportError:\n    pass\n", [2]),
        ("if True:\n    from .__main__ import main\n", [2]),
        # Allowed: never run at import time.
        ("def __getattr__(name):\n    from . import __main__\n", []),
        ("if TYPE_CHECKING:\n    from .__main__ import main\n", []),
        ("from ._main import main\nfrom .sub.__main__ import x\n", []),
    ],
)
def test_detector(init_source, expected):
    assert own_main_imports(init_source, "scikitplot.demo") == expected


def test_the_check_sees_packages():
    assert len(_entry_point_packages()) >= 5  # mcp, lean, cleanprompt, _cli, ...


@pytest.mark.parametrize(
    "package_dir",
    _entry_point_packages(),
    ids=lambda p: ".".join(p.relative_to(_PACKAGE.parent).parts),
)
def test_package_does_not_import_its_own_entry_point(package_dir):
    package = ".".join(package_dir.relative_to(_PACKAGE.parent).parts)
    source = (package_dir / "__init__.py").read_text(encoding="utf-8")
    lines = own_main_imports(source, package)
    assert not lines, (
        f"{package}/__init__.py imports {package}.__main__ at line(s) {lines}; "
        f"`python -m {package}` would run it twice. Serve its names lazily "
        "(module __getattr__) or move them to another module."
    )
