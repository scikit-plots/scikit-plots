# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Tests for the AST-based import transformer (``fix_submodule_import_v2``).

Every test runs the real functions; the case tables below are the inputs.

Test Coverage
-------------
- Import rewrites: from-imports, multiline, star, nested, aliased submodules,
  TYPE_CHECKING blocks (skip / keep), external and already-relative imports.
- Unsafe forms (``import pkg``, ``import pkg.sub`` without ``as``, mixed
  ``import``) raise ``UnsafeImportError`` instead of being mangled.
- Only import heads change: comments, docstrings, strings and layout are kept
  byte for byte (``ast.unparse`` used to drop every comment).
- Future-import injection, type-hint quoting, relative-level calculation.
- Directory workflow, syntax errors, idempotency.
- Tokenizer path (Cython and ``tokens``/``auto`` modes): same rules as the AST
  path; strings, comments and ``yield from`` are never edited.
- The future import goes after the module docstring, which stays ``__doc__``.
- ``TYPE_CHECKING`` imports are rewritten by default (``--skip-type-checking``
  opts out).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from textwrap import dedent

import pytest

from ..fix_submodule_import_v2 import (
    ImportTransformer,
    TransformConfig,
    TransformMode,
    TypeHintMode,
    UnsafeImportError,
    calculate_relative_level,
    convert_types_to_strings,
    inject_future_annotations,
    process_directory,
    TokenImportTransformer,
    main,
    process_file,
    splice_import_edits,
    token_import_edits,
)

######################################################################
## Test Data
######################################################################

#: ``expected`` is the rewritten source, or ``UnsafeImportError``.
TEST_CASES = {
    "basic_import": {
        "input": "import seaborn",
        "expected": UnsafeImportError,
        "description": "The package itself has no relative spelling",
    },
    "basic_from_import": {
        "input": "from seaborn import utils",
        "expected": "from . import utils",
        "description": "Convert a from-import of the package",
    },
    "submodule_import": {
        "input": "from seaborn.utils import something",
        "expected": "from .utils import something",
        "description": "Convert a from-import of a submodule",
    },
    "aliased_import": {
        "input": "import seaborn.utils as su",
        "expected": "from . import utils as su",
        "description": "Aliased submodule import",
    },
    "aliased_nested_import": {
        "input": "import seaborn._core.plot as p  # keep me",
        "expected": "from ._core import plot as p  # keep me",
        "description": "Aliased nested submodule keeps the alias target",
    },
    "unaliased_submodule_import": {
        "input": "import seaborn.utils",
        "expected": UnsafeImportError,
        "description": "Binds 'seaborn'; no relative equivalent",
    },
    "mixed_import_statement": {
        "input": "import os, seaborn.utils as su",
        "expected": UnsafeImportError,
        "description": "Rewriting would drop 'os'",
    },
    "multiline_import": {
        "input": dedent("""
            from seaborn import (
                utils,  # first
                plots,
                colors
            )
        """).strip(),
        "expected": dedent("""
            from . import (
                utils,  # first
                plots,
                colors
            )
        """).strip(),
        "description": "Multiline imports keep their layout and comments",
    },
    "conditional_import": {
        "input": dedent("""
            if condition:
                from seaborn import utils
        """).strip(),
        "expected": dedent("""
            if condition:
                from . import utils
        """).strip(),
        "description": "Transform imports inside conditionals",
    },
    "function_import": {
        "input": dedent("""
            def my_function():
                from seaborn.utils import helper
                return helper
        """).strip(),
        "expected": dedent("""
            def my_function():
                from .utils import helper
                return helper
        """).strip(),
        "description": "Transform imports inside functions",
    },
    "star_import": {
        "input": "from seaborn import *",
        "expected": "from . import *",
        "description": "Handle star imports",
    },
    "already_relative": {
        "input": "from . import utils",
        "expected": "from . import utils",
        "description": "Don't modify already relative imports",
    },
    "external_import": {
        "input": "import numpy",
        "expected": "import numpy",
        "description": "Don't modify external imports",
    },
    "prefix_lookalike": {
        "input": "from seaborn_extra import x\nimport seabornish",
        "expected": "from seaborn_extra import x\nimport seabornish",
        "description": "Only the exact package name or its submodules",
    },
    "mixed_imports": {
        "input": dedent("""
            import numpy
            import seaborn.utils as su
            from pandas import DataFrame
            from seaborn import utils
        """).strip(),
        "expected": dedent("""
            import numpy
            from . import utils as su
            from pandas import DataFrame
            from . import utils
        """).strip(),
        "description": "Handle mixed internal and external imports",
    },
    "nested_submodule": {
        "input": "from seaborn.utils.exceptions import CustomError",
        "expected": "from .utils.exceptions import CustomError",
        "description": "Handle deeply nested submodules",
    },
    "import_with_comment": {
        "input": "from seaborn import utils  # Used for plotting",
        "expected": "from . import utils  # Used for plotting",
        "description": "Preserve inline comments",
    },
    "strings_and_docstrings_untouched": {
        "input": '"""import seaborn and from seaborn import x"""\nx = "from seaborn import y"\nfrom seaborn import z',
        "expected": '"""import seaborn and from seaborn import x"""\nx = "from seaborn import y"\nfrom . import z',
        "description": "Only real import statements change",
    },
    "multibyte_text_before_import": {
        "input": 'label = "\u00e9\u00e9"; from seaborn import utils',
        "expected": 'label = "\u00e9\u00e9"; from . import utils',
        "description": "AST columns are UTF-8 byte offsets",
    },
}

TYPE_CHECKING_CASE = {
    "input": dedent("""
        from typing import TYPE_CHECKING

        if TYPE_CHECKING:
            from seaborn._core.scales import Scale
    """).strip(),
    "expected_skip": dedent("""
        from typing import TYPE_CHECKING

        if TYPE_CHECKING:
            from seaborn._core.scales import Scale
    """).strip(),
    "expected_keep": dedent("""
        from typing import TYPE_CHECKING

        if TYPE_CHECKING:
            from ._core.scales import Scale
    """).strip(),
}

FUTURE_IMPORT_TESTS = {
    "simple_code": {
        "input": "import os\n",
        "expected": "from __future__ import annotations\n\nimport os\n",
        "should_add": True,
    },
    "with_shebang": {
        "input": "#!/usr/bin/env python\nimport os\n",
        "expected": "#!/usr/bin/env python\nfrom __future__ import annotations\n\nimport os\n",
        "should_add": True,
    },
    "with_encoding": {
        "input": "# -*- coding: utf-8 -*-\nimport os\n",
        "expected": "# -*- coding: utf-8 -*-\nfrom __future__ import annotations\n\nimport os\n",
        "should_add": True,
    },
    "with_docstring": {
        "input": '"""Module docstring."""\nimport os\n',
        "expected": '"""Module docstring."""\n\nfrom __future__ import annotations\n\nimport os\n',
        "should_add": True,
    },
    "already_present": {
        "input": "from __future__ import annotations\nimport os\n",
        "expected": "from __future__ import annotations\nimport os\n",
        "should_add": False,
    },
    "multiline_docstring": {
        "input": dedent('''
            """
            Module docstring.

            Multiple lines.
            """
            import os
        ''').strip(),
        "expected": dedent('''
            """
            Module docstring.

            Multiple lines.
            """

            from __future__ import annotations

            import os
        ''').strip(),
        "should_add": True,
    },
}


TYPE_HINT_TESTS = {
    "simple_parameter": {
        "input": "def foo(x: Quantity): pass",
        "expected": 'def foo(x: "Quantity"): pass',
        "types": ["Quantity"],
    },
    "simple_return": {
        "input": "def foo() -> Quantity: pass",
        "expected": 'def foo() -> "Quantity": pass',
        "types": ["Quantity"],
    },
    "both_param_and_return": {
        "input": "def foo(x: Quantity) -> Quantity: pass",
        "expected": 'def foo(x: "Quantity") -> "Quantity": pass',
        "types": ["Quantity"],
    },
    "already_quoted": {
        "input": 'def foo(x: "Quantity"): pass',
        "expected": 'def foo(x: "Quantity"): pass',
        "types": ["Quantity"],
    },
    "multiple_params": {
        "input": "def foo(x: Quantity, y: int, z: Quantity): pass",
        "expected": 'def foo(x: "Quantity", y: int, z: "Quantity"): pass',
        "types": ["Quantity"],
    },
    "multiple_types": {
        "input": "def foo(x: Quantity, y: Unit) -> Quantity: pass",
        "expected": 'def foo(x: "Quantity", y: "Unit") -> "Quantity": pass',
        "types": ["Quantity", "Unit"],
    },
}


PATH_CALCULATION_TESTS = [
    {
        "file": "mypackage/__init__.py",
        "root": "mypackage",
        "expected_level": 1,
        "description": "Root __init__.py",
    },
    {
        "file": "mypackage/module.py",
        "root": "mypackage",
        "expected_level": 1,
        "description": "Top-level module",
    },
    {
        "file": "mypackage/submodule/__init__.py",
        "root": "mypackage",
        "expected_level": 2,
        "description": "Submodule __init__.py",
    },
    {
        "file": "mypackage/submodule/file.py",
        "root": "mypackage",
        "expected_level": 2,
        "description": "File in submodule",
    },
    {
        "file": "mypackage/a/b/c/deep.py",
        "root": "mypackage",
        "expected_level": 4,
        "description": "Deeply nested file",
    },
]



######################################################################
## Helpers
######################################################################


def _rewrite(source, level=1, skip_type_checking=False):
    import ast

    transformer = ImportTransformer("seaborn", level, skip_type_checking)
    transformer.visit(ast.parse(source))
    return splice_import_edits(source, transformer.edits) if transformer.edits else source


######################################################################
## Test Functions
######################################################################


@pytest.mark.parametrize("name", sorted(TEST_CASES))
def test_basic_transformations(name):
    case = TEST_CASES[name]
    if case["expected"] is UnsafeImportError:
        with pytest.raises(UnsafeImportError):
            _rewrite(case["input"])
    else:
        assert _rewrite(case["input"]) == case["expected"], case["description"]


@pytest.mark.parametrize(("skip", "key"), [(True, "expected_skip"), (False, "expected_keep")])
def test_type_checking_block(skip, key):
    got = _rewrite(TYPE_CHECKING_CASE["input"], skip_type_checking=skip)
    assert got == TYPE_CHECKING_CASE[key]


def test_relative_level_sets_the_dots():
    assert _rewrite("from seaborn.utils import x", level=3) == "from ...utils import x"
    assert _rewrite("import seaborn.a.b as c", level=2) == "from ..a import b as c"


@pytest.mark.parametrize("name", sorted(FUTURE_IMPORT_TESTS))
def test_future_import_injection(name):
    case = FUTURE_IMPORT_TESTS[name]
    got, added = inject_future_annotations(case["input"])
    assert added is case["should_add"]
    assert got.strip() == case["expected"].strip()


@pytest.mark.parametrize("name", sorted(TYPE_HINT_TESTS))
def test_type_hint_conversion(name):
    case = TYPE_HINT_TESTS[name]
    got, _ = convert_types_to_strings(case["input"], case["types"])
    assert got == case["expected"]


@pytest.mark.parametrize("case", PATH_CALCULATION_TESTS, ids=lambda c: c["description"])
def test_path_calculation(case):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / case["root"]
        path = Path(tmp) / case["file"]
        assert calculate_relative_level(path, root) == case["expected_level"]


def test_edge_cases():
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "bad.py"
        bad.write_text("def foo(:\n")
        cfg = TransformConfig(target_module="seaborn", root_dir=Path(tmp), mode=TransformMode.AST)
        code, modified, error = process_file(bad, cfg)
        assert code is None and modified is False and "Syntax error" in error

        unsafe = Path(tmp) / "unsafe.py"
        unsafe.write_text("import seaborn\n")
        code, modified, error = process_file(unsafe, cfg)
        assert code is None and modified is False and "imports the package itself" in error


def test_splice_rejects_foreign_positions():
    with pytest.raises(ValueError, match="expected 'from <module>'"):
        splice_import_edits("x = 1\n", [(1, 0, 1, 5, "from-head", "from .")])


def test_idempotency():
    source = "from seaborn import utils\nimport seaborn.a as a  # c\n"
    once = _rewrite(source)
    assert _rewrite(once) == once


def _make_package(tmp):
    root = Path(tmp) / "testpkg"
    (root / "sub").mkdir(parents=True)
    (root / "__init__.py").write_text("# Package init\n")
    (root / "sub" / "__init__.py").write_text("")
    module = root / "sub" / "module.py"
    module.write_text(dedent("""
        # Header comment kept.
        from seaborn import utils  # why

        from seaborn.utils import (
            helper,  # first
        )
        x = "from seaborn import y"
    """).lstrip())
    return root, module


def test_full_workflow():
    with tempfile.TemporaryDirectory() as tmp:
        root, module = _make_package(tmp)
        before = module.read_text()
        cfg = TransformConfig(
            target_module="seaborn",
            root_dir=root,
            mode=TransformMode.AST,
            type_hint_mode=TypeHintMode.NONE,
        )
        stats = process_directory(cfg)
        after = module.read_text()
        assert stats["errors"] == 0 and stats["modified"] == 1
        assert after == before.replace("from seaborn import utils", "from .. import utils").replace(
            "from seaborn.utils import (", "from ..utils import ("
        )
        # A second run changes nothing.
        stats = process_directory(cfg)
        assert stats["modified"] == 0 and module.read_text() == after


def test_cross_platform():
    with tempfile.TemporaryDirectory() as tmp:
        root, module = _make_package(tmp)
        assert calculate_relative_level(Path(str(module)), Path(str(root))) == 2


######################################################################
## Tokenizer path, docstring-safe future import, defaults (2026-12-06)
######################################################################

CYTHON_SOURCE = dedent("""\
    # cython: language_level=3
    \"\"\"from astropy.x import y (docstring text, kept)\"\"\"
    cimport numpy as np
    from astropy.utils cimport helpers  # comment kept
    from astropy import units as u
    cimport astropy.stats._stats as st
    s = "import astropy"
    cdef int f(double* x) except? -1:
        return <int>x[0]
    def g():
        yield from h()
        try: from astropy.a import b
        except ImportError: pass
""")


def test_token_path_rewrites_cython_like_the_ast_path():
    got, modified = TokenImportTransformer("astropy", 2).transform(CYTHON_SOURCE)
    assert modified
    assert got == (
        CYTHON_SOURCE.replace("from astropy.utils cimport", "from ..utils cimport")
        .replace("from astropy import units", "from .. import units")
        .replace("cimport astropy.stats._stats as st", "from ..stats cimport _stats as st")
        .replace("try: from astropy.a import b", "try: from ..a import b")
    )
    # Strings, the docstring and ``yield from`` are untouched.
    assert '"import astropy"' in got and "from astropy.x import y" in got
    assert "yield from h()" in got


@pytest.mark.parametrize(
    "source",
    ["import astropy\n", "cimport astropy.x\n", "import os, astropy.x as y\n"],
)
def test_token_path_rejects_unsafe_forms(source):
    with pytest.raises(UnsafeImportError):
        token_import_edits(source, "astropy", 1)


def test_token_path_leaves_other_packages_and_relative_imports():
    source = "from astropy_iers_data import x\nfrom . import astropy\nimport astropyx\n"
    assert token_import_edits(source, "astropy", 1) == []


def test_token_path_columns_are_utf8_bytes():
    source = 'x = "\u00e9\u00e9"; from astropy.a import b\n'
    got, _ = TokenImportTransformer("astropy", 1).transform(source)
    assert got == 'x = "\u00e9\u00e9"; from .a import b\n'


def test_process_file_cython_gets_imports_only():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "astropy"
        (root / "stats").mkdir(parents=True)
        (root / "__init__.py").write_text("")
        (root / "stats" / "__init__.py").write_text("")
        pyx = root / "stats" / "_stats.pyx"
        pyx.write_text(CYTHON_SOURCE, encoding="utf-8")
        cfg = TransformConfig(target_module="astropy", root_dir=root)
        new, modified, error = process_file(pyx, cfg)
    assert error is None and modified
    assert "__future__" not in new  # no future import, no ast validation
    assert "from ..utils cimport helpers" in new


def test_auto_mode_falls_back_to_tokens_on_syntax_error():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "pkg"
        root.mkdir()
        bad = root / "mod.py"
        bad.write_text("from pkg.a import b\ncdef int x\n")
        ast_cfg = TransformConfig(target_module="pkg", root_dir=root, type_hint_mode=TypeHintMode.NONE)
        assert process_file(bad, ast_cfg)[2].startswith("Syntax error")
        auto_cfg = TransformConfig(
            target_module="pkg", root_dir=root, mode=TransformMode.AUTO, type_hint_mode=TypeHintMode.NONE
        )
        new, modified, error = process_file(bad, auto_cfg)
    # Nothing to validate against: the input itself did not parse.
    assert error is None and modified and new == "from .a import b\ncdef int x\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('# L\n"""Doc."""\n\nimport os\n', '# L\n"""Doc."""\n\nfrom __future__ import annotations\n\nimport os\n'),
        ('"""Doc."""\nx = 1\n', '"""Doc."""\n\nfrom __future__ import annotations\n\nx = 1\n'),
        ("#!/usr/bin/env python\nimport os\n", "#!/usr/bin/env python\nfrom __future__ import annotations\n\nimport os\n"),
        ("# c\n@dec\ndef f(): pass\n", "# c\nfrom __future__ import annotations\n\n@dec\ndef f(): pass\n"),
        ('"""D."""', '"""D."""\n\nfrom __future__ import annotations\n'),
        ('"""D."""\r\nimport os\r\n', '"""D."""\r\n\r\nfrom __future__ import annotations\r\n\r\nimport os\r\n'),
        ("# from __future__ import annotations\nx = 1\n",
         "# from __future__ import annotations\nfrom __future__ import annotations\n\nx = 1\n"),
    ],
)
def test_future_import_keeps_the_docstring(source, expected):
    import ast

    got, added = inject_future_annotations(source)
    assert added and got == expected
    assert ast.get_docstring(ast.parse(got)) == ast.get_docstring(ast.parse(source))
    assert inject_future_annotations(got) == (got, False)


def test_type_checking_imports_are_rewritten_by_default():
    assert TransformConfig(target_module="x", root_dir=Path(".")).skip_type_checking is False
    assert ImportTransformer("seaborn", 1).skip_type_checking is False


def test_cli_skip_type_checking_flag(monkeypatch, tmp_path):
    root = tmp_path / "seaborn"
    root.mkdir()
    mod = root / "m.py"
    source = "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from seaborn.a import b\n"
    for flag, expected in ((None, "from .a import b"), ("--skip-type-checking", "from seaborn.a import b")):
        mod.write_text(source)
        argv = ["fix", "-m", "seaborn", "-r", str(root), "--type-mode", "none"]
        monkeypatch.setattr("sys.argv", argv + ([flag] if flag else []))
        try:
            main()
        except SystemExit as exc:
            assert not exc.code
        assert expected in mod.read_text()
