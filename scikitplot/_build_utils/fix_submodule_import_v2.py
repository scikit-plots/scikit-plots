#!/usr/bin/env python

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause


"""
Modern AST-Based Import Transformer for Python Packages.

This tool converts absolute imports to relative imports within a Python package
using Abstract Syntax Tree (AST) parsing for robust, syntax-aware transformations.

Features
--------
- AST-based transformation (default); a tokenizer-based path for Cython
  (``.pyx``, ``.pxd``, ``.pxi``) and, in ``auto`` mode, unparsable files
- Handles all Python import patterns (multiline, conditional, nested,
  ``TYPE_CHECKING`` blocks)
- Injects `from __future__ import annotations` for modern type handling
- Optional string-based type hint conversion
- Diff mode for preview before applying changes
- Dry-run mode for safety
- Supports .py, .pyi, .pyx, .pxd, .pxi files
- Python 3.8-3.15+ compatible
- OS-independent
- Idempotent operations
- Comprehensive validation

Architecture
------------
Multi-pass transformation:

1. Parse: AST parsing with syntax validation
2. Transform: Import rewriting with depth calculation
3. Future: Inject `from __future__ import annotations`
4. Types: Optional type hint handling
5. Validate: Re-parse to ensure valid syntax
6. Diff/Write: Output changes or write files
"""

from __future__ import annotations

import argparse
import ast
import difflib
import io
import os
import re
import sys
import tokenize
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

######################################################################
## Configuration and Types
######################################################################


class TransformMode(Enum):
    """Transformation mode selection."""

    AST = "ast"  # AST-based (default, recommended)
    TOKENS = "tokens"  # Tokenizer-based (any file; Cython always uses it)
    AUTO = "auto"  # Try AST, fall back to the tokenizer


class TypeHintMode(Enum):
    """Type hint handling strategy."""

    FUTURE = "future"  # Use `from __future__ import annotations` (recommended)
    STRING = "string"  # Convert types to strings
    BOTH = "both"  # Use future + string conversion
    NONE = "none"  # Don't touch type hints


@dataclass
class TransformConfig:
    """
    Configuration for import transformation.

    Attributes
    ----------
    target_module : str
        Name of the module to convert (e.g., 'seaborn', 'astropy')
    root_dir : Path
        Root directory of the package
    mode : TransformMode
        Transformation mode (ast, tokens, auto)
    type_hint_mode : TypeHintMode
        Type hint handling strategy
    file_extensions : Set[str]
        File extensions to process
    exclude_patterns : List[str]
        Patterns to exclude from processing
    dry_run : bool
        If True, don't write files
    show_diff : bool
        If True, show diffs instead of writing
    skip_type_checking : bool
        If True, leave imports inside ``if TYPE_CHECKING:`` blocks absolute.
        Default False: a vendored copy must not name its upstream anywhere
        (a type checker otherwise resolves the installed package).
    guard_typing : bool
        If True, move imports of :data:`FLOOR_TYPING_NAMES` that are used
        only in annotations under ``if TYPE_CHECKING:``
        (:func:`guard_typing_imports`), so the copy imports on the oldest
        Python and NumPy scikit-plots supports.
    raw_types : List[str]
        List of type names to convert to strings (when using STRING mode)
    verbose : bool
        Enable verbose logging
    """

    target_module: str
    root_dir: Path
    mode: TransformMode = TransformMode.AST
    type_hint_mode: TypeHintMode = TypeHintMode.FUTURE
    file_extensions: Set[str] = field(
        default_factory=lambda: {".py", ".pyi", ".pyx", ".pxd", ".pxi"}
    )
    exclude_patterns: List[str] = field(default_factory=list)
    dry_run: bool = False
    show_diff: bool = False
    skip_type_checking: bool = False
    guard_typing: bool = False
    raw_types: List[str] = field(default_factory=lambda: ["Quantity"])
    verbose: bool = False


######################################################################
## AST-Based Transformer
######################################################################


class UnsafeImportError(ValueError):
    """An import statement has no package-relative equivalent."""


_FROM_HEAD = re.compile(r"from\s+[A-Za-z_][\w.]*")


def splice_import_edits(source_code: str, edits) -> str:
    """
    Apply :attr:`ImportTransformer.edits` to the original source text.

    Parameters
    ----------
    source_code : str
        The source the edits were computed from.
    edits : iterable of tuple
        ``(lineno, col_offset, end_lineno, end_col_offset, kind, text)``.

    Returns
    -------
    str
        The source with only the edited statements changed; comments,
        blank lines, quoting and layout are kept byte for byte.

    Raises
    ------
    ValueError
        If a ``from-head`` edit does not start with ``from <module>`` (the
        positions do not belong to this source).

    Notes
    -----
    AST columns are UTF-8 byte offsets, so positions are resolved on the
    encoded lines. Edits are applied last-first so earlier positions stay
    valid.
    """
    lines = source_code.splitlines(keepends=True)
    encoded = [line.encode("utf-8") for line in lines]
    starts = [0]
    for line in encoded:
        starts.append(starts[-1] + len(line))
    data = b"".join(encoded)
    for lineno, col, end_lineno, end_col, kind, text in sorted(edits, reverse=True):
        a = starts[lineno - 1] + col
        b = starts[end_lineno - 1] + end_col
        old = data[a:b].decode("utf-8")
        if kind == "from-head":
            m = _FROM_HEAD.match(old)
            if m is None:
                raise ValueError(
                    f"line {lineno}: expected 'from <module>', found {old[:40]!r}"
                )
            new = text + old[m.end() :]
        else:
            new = text
        data = data[:a] + new.encode("utf-8") + data[b:]
    return data.decode("utf-8")


class ImportTransformer(ast.NodeTransformer):
    """
    AST NodeTransformer to convert absolute imports to relative imports.

    This transformer walks the AST and modifies import nodes that match
    the target module, converting them to relative imports based on
    the module's depth in the package hierarchy.

    Parameters
    ----------
    target_module : str
        The module name to transform (e.g., 'seaborn')
    relative_level : int
        The depth of relative imports (number of dots)
    skip_type_checking : bool, default=False
        If True, leave imports inside ``if TYPE_CHECKING:`` blocks absolute.

    Attributes
    ----------
    modified : bool
        True if any modifications were made
    in_type_checking : bool
        Track if currently inside a TYPE_CHECKING block
    edits : list of tuple
        One ``(lineno, col_offset, end_lineno, end_col_offset, kind, text)``
        per rewritten statement, in source positions of the *original* code.
        ``kind`` is ``"from-head"`` (replace only the ``from <module>`` head)
        or ``"statement"`` (replace the whole statement). Applied by
        :func:`splice_import_edits`, which leaves every other byte unchanged.

    Notes
    -----
    Developer note: the tree is only used to *locate* imports. Rebuilding the
    file with ``ast.unparse`` drops every comment and reformats the module
    (a vendored seaborn lost all 161 comment lines of ``categorical.py``), so
    callers splice :attr:`edits` into the original text instead.

    Statements without a safe relative equivalent raise
    :class:`UnsafeImportError`: ``import pkg`` (the package itself),
    ``import pkg.sub`` without ``as`` (it binds ``pkg``), and an ``import``
    that mixes the target with other modules.

    Examples
    --------
    >>> tree = ast.parse("from seaborn import utils")
    >>> transformer = ImportTransformer("seaborn", 1)
    >>> new_tree = transformer.visit(tree)
    >>> transformer.modified
    True
    """

    def __init__(
        self,
        target_module: str,
        relative_level: int,
        skip_type_checking: bool = False,
    ):
        self.target_module = target_module
        self.relative_level = relative_level
        self.skip_type_checking = skip_type_checking
        self.modified = False
        self.in_type_checking = False
        self.edits = []

    def visit_If(self, node: ast.If) -> ast.If:
        """
        Visit If nodes to track TYPE_CHECKING blocks.

        Parameters
        ----------
        node : ast.If
            The If node to visit

        Returns
        -------
        ast.If
            The potentially modified If node
        """
        # Check if this is a TYPE_CHECKING block
        is_type_checking = self._is_type_checking_block(node)

        if is_type_checking and self.skip_type_checking:
            # Don't transform imports inside TYPE_CHECKING
            old_state = self.in_type_checking
            self.in_type_checking = True
            self.generic_visit(node)
            self.in_type_checking = old_state
            return node
        else:
            return self.generic_visit(node)

    def _is_type_checking_block(self, node: ast.If) -> bool:
        """
        Check if an If node is a TYPE_CHECKING block.

        Parameters
        ----------
        node : ast.If
            The If node to check

        Returns
        -------
        bool
            True if this is a TYPE_CHECKING block
        """
        # Check for: if TYPE_CHECKING:
        if isinstance(node.test, ast.Name):
            return node.test.id == "TYPE_CHECKING"

        # Check for: if typing.TYPE_CHECKING:
        if isinstance(node.test, ast.Attribute):
            if isinstance(node.test.value, ast.Name):
                return (
                    node.test.value.id == "typing" and node.test.attr == "TYPE_CHECKING"
                )

        return False

    def visit_Import(self, node: ast.Import) -> ast.Import:
        """
        Record a relative rewrite for ``import pkg.sub as name``.

        Parameters
        ----------
        node : ast.Import
            The Import node to inspect.

        Returns
        -------
        ast.Import
            The node, unchanged (rewrites are recorded in :attr:`edits`).

        Raises
        ------
        UnsafeImportError
            For ``import pkg``, ``import pkg.sub`` without ``as``, or an
            ``import`` mixing the target with other modules: none has a
            relative equivalent that binds the same names.

        Examples
        --------
        Transform:
            import seaborn.utils as su
        To:
            from . import utils as su

        Transform:
            import seaborn._core.plot as p
        To:
            from ._core import plot as p
        """
        if self.in_type_checking and self.skip_type_checking:
            return node
        ours = [
            a
            for a in node.names
            if a.name == self.target_module
            or a.name.startswith(self.target_module + ".")
        ]
        if not ours:
            return node
        where = f"line {node.lineno}"
        if len(node.names) > 1:
            raise UnsafeImportError(
                f"{where}: 'import' mixes {self.target_module!r} with other modules; "
                "split the statement (or patch it) before rewriting."
            )
        alias = ours[0]
        if alias.name == self.target_module:
            raise UnsafeImportError(
                f"{where}: 'import {alias.name}' imports the package itself; "
                "there is no package-relative equivalent. Patch the vendored file."
            )
        if alias.asname is None:
            raise UnsafeImportError(
                f"{where}: 'import {alias.name}' binds {self.target_module!r}; "
                "a relative import cannot bind that name. Patch the vendored file."
            )
        parts = alias.name[len(self.target_module) + 1 :].split(".")
        dots = "." * self.relative_level
        text = f"from {dots}{'.'.join(parts[:-1])} import {parts[-1]} as {alias.asname}"
        self._record(node, "statement", text)
        return node

    def _record(self, node, kind, text):
        """Append one edit at ``node``'s original source position."""
        self.edits.append(
            (
                node.lineno,
                node.col_offset,
                node.end_lineno,
                node.end_col_offset,
                kind,
                text,
            )
        )
        self.modified = True

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom:
        """
        Transform `from module import name` to relative imports.

        Parameters
        ----------
        node : ast.ImportFrom
            The ImportFrom node to transform

        Returns
        -------
        ast.ImportFrom
            The transformed node or original if no match

        Examples
        --------
        Transform:
            from seaborn import utils
        To:
            from . import utils

        Transform:
            from seaborn.utils import something
        To:
            from .utils import something
        """
        if self.in_type_checking and self.skip_type_checking:
            return node

        # Skip already relative imports
        if node.level > 0:
            return node

        dots = "." * self.relative_level
        if node.module == self.target_module:
            # from seaborn import utils -> from . import utils
            self._record(node, "from-head", f"from {dots}")
        elif node.module and node.module.startswith(self.target_module + "."):
            # from seaborn.utils import something -> from .utils import something
            submodule = node.module[len(self.target_module) + 1 :]
            self._record(node, "from-head", f"from {dots}{submodule}")

        return node


######################################################################
## Module Path Resolution
######################################################################


def calculate_relative_level(file_path: Path, root_dir: Path) -> int:
    """
    Calculate the relative import level based on module depth.

    This computes the number of parent directories from the file to the
    package root, which determines the number of dots in relative imports.

    Parameters
    ----------
    file_path : Path
        Path to the Python file
    root_dir : Path
        Root directory of the package

    Returns
    -------
    int
        Number of parent levels (1 = single dot, 2 = double dot, etc.)

    Notes
    -----
    This function properly handles:
    - Symbolic links (resolves to real paths)
    - Windows vs Unix path separators
    - Namespace packages
    - Nested package structures

    Examples
    --------
    >>> root = Path("/project/mypackage")
    >>> file1 = Path("/project/mypackage/__init__.py")
    >>> calculate_relative_level(file1, root)
    1

    >>> file2 = Path("/project/mypackage/submodule/file.py")
    >>> calculate_relative_level(file2, root)
    2
    """
    try:
        # Resolve symbolic links and normalize paths
        file_path = file_path.resolve()
        root_dir = root_dir.resolve()

        # Calculate relative path
        try:
            rel_path = file_path.relative_to(root_dir)
        except ValueError:
            # File is not under root_dir
            return 1

        # Count directory depth (excluding the file itself)
        depth = len(rel_path.parts) - 1

        # Return at least 1 (single dot)
        return max(1, depth + 1)

    except Exception:
        # Fallback to single-dot import
        return 1


######################################################################
## Future Import Injection
######################################################################


def inject_future_annotations(source_code: str) -> Tuple[str, bool]:
    r"""
    Insert ``from __future__ import annotations`` after the module docstring.

    Parameters
    ----------
    source_code : str
        Python source that parses.

    Returns
    -------
    str
        The source with the import added (unchanged when present).
    bool
        True if the import was added.

    Raises
    ------
    SyntaxError
        If ``source_code`` does not parse.

    Notes
    -----
    **User notes.** The import goes after the module docstring (one blank
    line between them), or, without one, before the first statement, so leading comments (a
    license header, a shebang, an encoding line) stay above it and the
    docstring stays the module's ``__doc__``.

    **Developer notes.** Positions come from :func:`ast.parse`, not from
    matching lines: the earlier line scan put the import *above* a docstring
    that follows a comment, which turns the docstring into a plain
    expression (the vendored seaborn ``external/appdirs.py`` lost its
    ``__doc__`` that way). Presence is a parsed ``from __future__ import``
    naming ``annotations``, so the same text in a comment or string does not
    count. Idempotent: a second call changes nothing.

    Examples
    --------
    >>> new, added = inject_future_annotations('# header\n"Doc."\nimport os\n')
    >>> new
    '# header\n"Doc."\n\nfrom __future__ import annotations\n\nimport os\n'
    >>> inject_future_annotations(new)[1]
    False
    """
    tree = ast.parse(source_code)
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
        ):
            return source_code, False
    body = tree.body
    has_doc = (
        bool(body)
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    )
    lines = source_code.splitlines(keepends=True)
    newline = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    lead = []
    if has_doc:
        # One blank line between the docstring and the import (PEP 8).
        index = body[0].end_lineno
        after = index
        while after < len(lines) and not lines[after].strip():
            after += 1
        lead = [] if after > index else [newline]
        index = after
    elif body:
        index = body[0].lineno - 1  # before the first statement
        if hasattr(body[0], "decorator_list") and body[0].decorator_list:
            index = body[0].decorator_list[0].lineno - 1
    else:
        index = len(lines)  # comments only, or empty
    if index and not lines[index - 1].endswith(("\n", "\r")):
        lines[index - 1] += newline
    rest = lines[index:]
    block = lead + ["from __future__ import annotations" + newline]
    if rest and rest[0].strip():
        block.append(newline)
    return "".join(lines[:index] + block + rest), True


######################################################################
## Token-Based Transformer (Cython, unparsable files)
######################################################################

#: Cython sources: never parsed with :mod:`ast`; imports found by tokens.
CYTHON_SUFFIXES = frozenset({".pyx", ".pxd", ".pxi"})

# Tokens after which a keyword starts a statement.
_STATEMENT_BREAKS = frozenset({tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT})


#: Names used for typing that are newer than scikit-plots' floor (Python
#: 3.8, NumPy 1.20): qualified name -> the first release that has it.
FLOOR_TYPING_NAMES: Dict[str, str] = {
    "typing.Annotated": "Python 3.9",
    "typing.Concatenate": "Python 3.10",
    "typing.ParamSpec": "Python 3.10",
    "typing.TypeAlias": "Python 3.10",
    "typing.TypeGuard": "Python 3.10",
    "typing.LiteralString": "Python 3.11",
    "typing.Never": "Python 3.11",
    "typing.NotRequired": "Python 3.11",
    "typing.Required": "Python 3.11",
    "typing.Self": "Python 3.11",
    "typing.TypeVarTuple": "Python 3.11",
    "typing.Unpack": "Python 3.11",
    "typing.override": "Python 3.12",
    "typing.TypeIs": "Python 3.13",
    "typing.ReadOnly": "Python 3.13",
    "types.EllipsisType": "Python 3.10",
    "types.NoneType": "Python 3.10",
    "types.UnionType": "Python 3.10",
    "numpy.typing.NDArray": "NumPy 1.21",
}


def _annotation_only(tree: ast.Module, name: str) -> bool:
    """Return whether *name* appears only inside annotations (never in ``__all__``)."""
    in_annotations = set()
    for node in ast.walk(tree):
        annotations = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arguments = node.args
            every = arguments.posonlyargs + arguments.args + arguments.kwonlyargs
            every += [a for a in (arguments.vararg, arguments.kwarg) if a is not None]
            annotations = [a.annotation for a in every if a.annotation is not None]
            if node.returns is not None:
                annotations.append(node.returns)
        elif isinstance(node, ast.AnnAssign):
            annotations = [node.annotation]
        for annotation in annotations:
            in_annotations.update(id(sub) for sub in ast.walk(annotation))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name)
            and node.id == name
            and id(node) not in in_annotations
        ):
            return False
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
            and any(
                isinstance(c, ast.Constant) and c.value == name
                for c in ast.walk(node.value)
            )
        ):
            return False
    return True


def guard_typing_imports(
    source_code: str, names: Optional[Dict[str, str]] = None
) -> Tuple[str, bool]:
    r"""
    Move typing-only imports newer than the floor under ``if TYPE_CHECKING:``.

    Parameters
    ----------
    source_code : str
        One module's text.
    names : dict of str to str, optional
        Qualified names to guard (default :data:`FLOOR_TYPING_NAMES`).

    Returns
    -------
    tuple of (str, bool)
        The text and whether it changed.

    Notes
    -----
    User note
        Upstream code may import ``typing.Self`` (Python 3.11) or
        ``numpy.typing.NDArray`` (NumPy 1.21) for annotations only. With
        ``from __future__ import annotations`` such annotations are never
        evaluated, so the import is needed only by type checkers; guarding it
        lets the module import on Python 3.8 and NumPy 1.20.

    Developer note
        A name is guarded only when every condition holds: the module has
        ``from __future__ import annotations``; the import is a module-level
        ``from M import ...`` (not inside ``try``/``if``) on lines of its
        own; the name is listed in *names*; and the name occurs only in
        annotations, never at runtime and never in ``__all__``. Anything
        else is left unchanged. Other names of the same statement stay where
        they are. ``from typing import TYPE_CHECKING`` is added where no
        earlier module-level line binds ``TYPE_CHECKING`` (so a later run that
        guards a name above an earlier guard still works). Imports already inside
        ``if TYPE_CHECKING:`` are not module-level statements, so a second
        run changes nothing.

    Examples
    --------
    >>> src = (
    ...     "from __future__ import annotations\n"
    ...     "from numpy.typing import ArrayLike, NDArray\n"
    ...     "def f(x: NDArray) -> ArrayLike: ...\n"
    ... )
    >>> out, changed = guard_typing_imports(src)
    >>> print(out)
    from __future__ import annotations
    from numpy.typing import ArrayLike
    from typing import TYPE_CHECKING
    <BLANKLINE>
    if TYPE_CHECKING:
        from numpy.typing import NDArray
    def f(x: NDArray) -> ArrayLike: ...
    <BLANKLINE>
    >>> guard_typing_imports(out)[1]
    False
    """
    names = FLOOR_TYPING_NAMES if names is None else names
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return source_code, False
    if not any(
        isinstance(n, ast.ImportFrom)
        and n.module == "__future__"
        and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    ):
        return source_code, False
    # First module-level line that binds TYPE_CHECKING: a guard placed above
    # it needs its own import (the name would be unbound there).
    flag_line = min(
        (
            n.lineno
            for n in tree.body
            if (
                isinstance(n, ast.ImportFrom)
                and any((a.asname or a.name) == "TYPE_CHECKING" for a in n.names)
            )
            or (
                isinstance(n, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "TYPE_CHECKING"
                    for t in n.targets
                )
            )
        ),
        default=None,
    )
    lines = source_code.splitlines(keepends=True)
    replacements = []  # (first line index, last line index, new text)
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom) or not node.module or node.level:
            continue
        guarded = [
            a
            for a in node.names
            if f"{node.module}.{a.name}" in names
            and _annotation_only(tree, a.asname or a.name)
        ]
        if not guarded:
            continue
        first, last = node.lineno - 1, node.end_lineno - 1
        before = lines[first][: node.col_offset]
        after = lines[last][node.end_col_offset :]
        if before.strip() or (after.strip() and not after.strip().startswith("#")):
            continue  # shares its line with other code: leave it alone
        newline = "\r\n" if lines[last].endswith("\r\n") else "\n"
        comment = after.strip()

        def spell(alias):
            return alias.name + (f" as {alias.asname}" if alias.asname else "")

        kept = [a for a in node.names if a not in guarded]
        text = ""
        if kept:
            text += f"from {node.module} import {', '.join(spell(a) for a in kept)}"
            text += (f"  {comment}" if comment else "") + newline
            comment = ""
        if flag_line is None or flag_line > node.lineno:
            text += "from typing import TYPE_CHECKING" + newline
            flag_line = node.lineno
        text += newline + "if TYPE_CHECKING:" + newline
        text += f"    from {node.module} import {', '.join(spell(a) for a in guarded)}"
        text += (f"  {comment}" if comment else "") + newline
        replacements.append((first, last, text))
    if not replacements:
        return source_code, False
    for first, last, text in reversed(replacements):
        lines[first : last + 1] = [text]
    return "".join(lines), True


def _dotted(toks, i):
    """
    Read ``NAME ('.' NAME)*`` from ``toks[i]``.

    Returns
    -------
    tuple
        ``(name, index after it)``; ``name`` is ``""`` when ``toks[i]`` is
        not a NAME.
    """
    parts = []
    while i < len(toks) and toks[i].type == tokenize.NAME:
        parts.append(toks[i].string)
        i += 1
        if i < len(toks) and toks[i].type == tokenize.OP and toks[i].string == ".":
            i += 1
            continue
        break
    return ".".join(parts), i


def token_import_edits(source_code: str, target_module: str, relative_level: int):
    """
    Locate imports of ``target_module`` with the tokenizer, not the parser.

    Parameters
    ----------
    source_code : str
        Python or Cython source (``cimport``, ``cdef`` and casts tokenize).
    target_module : str
        Top-level package whose absolute imports become relative.
    relative_level : int
        Dots of the file's package-relative prefix (``1`` for the root).

    Returns
    -------
    list of tuple
        Edits for :func:`splice_import_edits`, kind ``"statement"``, each
        replacing only the statement head (``from <module>``, or the whole
        ``import <module> as <name>``).

    Raises
    ------
    UnsafeImportError
        For the forms :class:`ImportTransformer` rejects: ``import pkg``,
        ``import pkg.sub`` without ``as``, and an import mixing the target
        with other modules (``cimport`` alike).
    tokenize.TokenError
        If the source does not tokenize (an unterminated string or bracket).

    Notes
    -----
    **Developer notes.** Strings, comments and docstrings are single tokens,
    so text such as ``"from seaborn import x"`` is never edited: a regular
    expression could not tell them apart. A keyword counts only where a
    statement starts (file start, after NEWLINE, INDENT, DEDENT or ``;``, and
    ``from``/``import`` after ``:``), so ``yield from`` and ``raise ... from``
    are not imports. Columns are converted to UTF-8 byte offsets, the unit of
    :func:`splice_import_edits`.
    """
    lines = source_code.splitlines(keepends=True)

    def byte_col(row, col):
        return len(lines[row - 1][:col].encode("utf-8")) if row <= len(lines) else col

    toks = [
        t
        for t in tokenize.generate_tokens(io.StringIO(source_code).readline)
        if t.type not in (tokenize.COMMENT, tokenize.NL)
    ]
    dots = "." * relative_level
    target, prefix = target_module, target_module + "."
    edits = []
    at_start, after_colon = True, False
    for i, tok in enumerate(toks):
        starts = at_start or (after_colon and tok.string in ("from", "import"))
        at_start = tok.type in _STATEMENT_BREAKS or (
            tok.type == tokenize.OP and tok.string == ";"
        )
        after_colon = tok.type == tokenize.OP and tok.string == ":"
        if not starts or tok.type != tokenize.NAME:
            continue
        where = f"line {tok.start[0]}"
        if tok.string == "from":
            module, j = _dotted(toks, i + 1)
            if module == target or module.startswith(prefix):
                end = toks[j - 1].end
                edits.append(
                    (
                        tok.start[0],
                        byte_col(*tok.start),
                        end[0],
                        byte_col(*end),
                        "statement",
                        f"from {dots}{module[len(target) + 1:]}",
                    )
                )
        elif tok.string in ("import", "cimport"):
            names, j = [], i + 1
            while True:
                module, j = _dotted(toks, j)
                if not module:
                    break
                alias = None
                if (
                    j < len(toks)
                    and toks[j].type == tokenize.NAME
                    and toks[j].string == "as"
                ):
                    alias, j = toks[j + 1].string, j + 2
                names.append((module, alias))
                if (
                    j < len(toks)
                    and toks[j].type == tokenize.OP
                    and toks[j].string == ","
                ):
                    j += 1
                    continue
                break
            ours = [n for n in names if n[0] == target or n[0].startswith(prefix)]
            if not ours:
                continue
            if len(names) > 1:
                raise UnsafeImportError(
                    f"{where}: '{tok.string}' mixes {target!r} with other modules; "
                    "split the statement (or patch it) before rewriting."
                )
            module, alias = ours[0]
            if module == target:
                raise UnsafeImportError(
                    f"{where}: '{tok.string} {module}' imports the package itself; "
                    "there is no package-relative equivalent. Patch the vendored file."
                )
            if alias is None:
                raise UnsafeImportError(
                    f"{where}: '{tok.string} {module}' binds {target!r}; "
                    "a relative import cannot bind that name. Patch the vendored file."
                )
            parts = module[len(target) + 1 :].split(".")
            end = toks[j - 1].end
            edits.append(
                (
                    tok.start[0],
                    byte_col(*tok.start),
                    end[0],
                    byte_col(*end),
                    "statement",
                    f"from {dots}{'.'.join(parts[:-1])} {tok.string} {parts[-1]} as {alias}",
                )
            )
    return edits


class TokenImportTransformer:
    """
    Rewrite absolute imports of a package found by :func:`token_import_edits`.

    Parameters
    ----------
    target_module : str
        The module name to transform.
    relative_level : int
        Number of dots for the relative import.

    Notes
    -----
    Used for Cython files (always) and, in ``auto`` mode, for a Python file
    that does not parse; ``tokens`` mode uses it for every file. It replaced
    a regular-expression transformer that also edited strings and comments
    and turned ``import pkg`` into ``from . import __init__``.
    """

    def __init__(self, target_module: str, relative_level: int):
        self.target_module = target_module
        self.relative_level = relative_level

    def transform(self, source_code: str) -> Tuple[str, bool]:
        """
        Return ``(new_source, modified)``.

        Raises
        ------
        UnsafeImportError
            See :func:`token_import_edits`.
        """
        edits = token_import_edits(source_code, self.target_module, self.relative_level)
        if not edits:
            return source_code, False
        return splice_import_edits(source_code, edits), True


######################################################################
## Type Hint Handling
######################################################################


def convert_types_to_strings(
    source_code: str,
    raw_types: List[str],
) -> Tuple[str, bool]:
    """
    Convert specified type hints to string literals.

    This is a legacy approach for handling forward references. The modern
    approach is to use `from __future__ import annotations` instead.

    Parameters
    ----------
    source_code : str
        The source code to modify
    raw_types : List[str]
        List of type names to convert to strings

    Returns
    -------
    str
        Modified source code
    bool
        True if any modifications were made

    Notes
    -----
    This function uses improved regex patterns that handle:
    - Parameter type hints: `x: Type`
    - Return type hints: `-> Type`
    - Already quoted types (skips them)
    - Generic types: `List[Type]`, `Optional[Type]`

    Limitations:
    - Cannot handle all type annotation syntax
    - May miss complex nested generics
    - Regex cannot parse Python type grammar completely

    Prefer using `from __future__ import annotations` instead.

    Examples
    --------
    >>> code = "def foo(x: Quantity) -> Quantity: pass"
    >>> new_code, modified = convert_types_to_strings(code, ["Quantity"])
    >>> modified
    True
    >>> '"Quantity"' in new_code
    True
    """
    if not raw_types:
        return source_code, False

    original = source_code

    # Build pattern for matching raw types
    types_pattern = "|".join(re.escape(t) for t in raw_types)

    # Match parameter type hints: name: Type
    param_pattern = re.compile(
        rf'(\w+)\s*:\s*(?!")({types_pattern})(?!")\b',
        re.MULTILINE,
    )

    # Match return type hints: -> Type
    return_pattern = re.compile(
        rf'->\s*(?!")({types_pattern})(?!")\b',
        re.MULTILINE,
    )

    # Replace parameter types
    source_code = param_pattern.sub(r'\1: "\2"', source_code)

    # Replace return types
    source_code = return_pattern.sub(r'-> "\1"', source_code)

    return source_code, source_code != original


######################################################################
## File Processing
######################################################################


def process_file(
    file_path: Path,
    config: TransformConfig,
) -> Tuple[Optional[str], bool, Optional[str]]:
    """
    Process a single Python file with import transformations.

    This is the main processing function that orchestrates all transformation
    passes: parsing, import rewriting, future injection, type handling, and
    validation.

    Parameters
    ----------
    file_path : Path
        Path to the file to process
    config : TransformConfig
        Transformation configuration

    Returns
    -------
    str or None
        Transformed source code, or None if unchanged
    bool
        True if modifications were made
    str or None
        Error message if processing failed, None otherwise

    Notes
    -----
    Processing pipeline:
        1. Read source file
        2. Parse with AST (the tokenizer for Cython or, in auto mode, on failure)
        3. Transform imports
        4. Inject future imports (if enabled)
        5. Convert types to strings (if enabled)
        6. Validate syntax
        7. Return result

    Error handling:
        - Syntax errors in original file: error, or the tokenizer in auto mode
        - Transformation errors: return error message
        - Validation errors: return error message, don't write file

    Examples
    --------
    >>> config = TransformConfig(target_module="seaborn", root_dir=Path("."))
    >>> new_code, modified, error = process_file(Path("test.py"), config)
    >>> if error:
    ...     print(f"Error: {error}")
    >>> elif modified:
    ...     print("File was modified")
    """
    try:
        # Read source file
        with open(file_path, "r", encoding="utf-8") as f:
            source_code = f.read()

        modified = False

        # Calculate relative import level
        relative_level = calculate_relative_level(file_path, config.root_dir)

        # PASS 1: Transform imports
        cython = file_path.suffix in CYTHON_SUFFIXES
        # The output is validated only when the input parsed: an unparsable
        # (or Cython) input cannot parse afterwards either.
        parsed = not cython
        tokens = TokenImportTransformer(config.target_module, relative_level)
        if cython or config.mode == TransformMode.TOKENS:
            # Cython never parses as Python; the tokenizer finds its imports.
            source_code, modified = tokens.transform(source_code)
        else:
            try:
                tree = ast.parse(source_code, filename=str(file_path))
            except SyntaxError as e:
                if config.mode != TransformMode.AUTO:
                    return None, False, f"Syntax error: {e}"
                if config.verbose:
                    print(f"  AST parse failed, using the tokenizer: {file_path}")
                parsed = False
                source_code, modified = tokens.transform(source_code)
            else:
                transformer = ImportTransformer(
                    config.target_module,
                    relative_level,
                    config.skip_type_checking,
                )
                transformer.visit(tree)
                if transformer.modified:
                    # Splice the recorded edits into the original text; never
                    # ast.unparse (it drops comments and reformats the file).
                    source_code = splice_import_edits(source_code, transformer.edits)
                    modified = True

        # PASS 2: Inject future annotations (parsed Python only)
        if parsed and config.type_hint_mode in (TypeHintMode.FUTURE, TypeHintMode.BOTH):
            source_code, future_added = inject_future_annotations(source_code)
            modified = modified or future_added

        # PASS 2b: Guard typing-only imports newer than the floor
        if parsed and config.guard_typing:
            source_code, guarded = guard_typing_imports(source_code)
            modified = modified or guarded

        # PASS 3: Convert types to strings (parsed Python only)
        if parsed and config.type_hint_mode in (TypeHintMode.STRING, TypeHintMode.BOTH):
            source_code, types_modified = convert_types_to_strings(
                source_code,
                config.raw_types,
            )
            modified = modified or types_modified

        # PASS 4: Validate syntax (only when the input parsed)
        if modified and parsed:
            try:
                ast.parse(source_code)
            except SyntaxError as e:
                return None, False, f"Validation failed: {e}"

        # Return result
        if modified:
            return source_code, True, None
        else:
            return None, False, None

    except Exception as e:
        return None, False, f"Processing error: {e}"


######################################################################
## Main Processing Loop
######################################################################


def process_directory(config: TransformConfig) -> dict:
    """
    Process all Python files in a directory recursively.

    Parameters
    ----------
    config : TransformConfig
        Transformation configuration

    Returns
    -------
    dict
        Statistics about processed files:
        - total: Total files found
        - processed: Files successfully processed
        - modified: Files that were modified
        - errors: Files with errors
        - skipped: Files that were skipped

    Notes
    -----
    This function:
    - Walks the directory tree
    - Filters files by extension
    - Applies exclusion patterns
    - Processes each file
    - Collects statistics
    - Writes modified files (unless dry_run or show_diff)

    Examples
    --------
    >>> config = TransformConfig(
    ...     target_module="seaborn",
    ...     root_dir=Path("."),
    ...     dry_run=True,
    ... )
    >>> stats = process_directory(config)
    >>> print(f"Modified {stats['modified']} files")
    """
    stats = {
        "total": 0,
        "processed": 0,
        "modified": 0,
        "errors": 0,
        "skipped": 0,
    }

    # Walk directory
    for root, dirs, files in os.walk(config.root_dir):
        root_path = Path(root)

        # Check exclusion patterns
        if any(pattern in str(root_path) for pattern in config.exclude_patterns):
            stats["skipped"] += len(files)
            continue

        for filename in files:
            file_path = root_path / filename

            # Check file extension
            if file_path.suffix not in config.file_extensions:
                continue

            stats["total"] += 1

            if config.verbose:
                print(f"Processing: {file_path}")

            # Process file
            new_code, modified, error = process_file(file_path, config)

            if error:
                stats["errors"] += 1
                print(f"  ERROR: {error}")
                continue

            stats["processed"] += 1

            if modified:
                stats["modified"] += 1

                if config.show_diff:
                    # Show diff
                    with open(file_path, "r", encoding="utf-8") as f:
                        original_lines = f.readlines()
                    new_lines = new_code.splitlines(keepends=True)

                    diff = difflib.unified_diff(
                        original_lines,
                        new_lines,
                        fromfile=str(file_path),
                        tofile=str(file_path),
                        lineterm="",
                    )
                    print("".join(diff))

                elif config.dry_run:
                    print(f"  Would modify: {file_path}")

                else:
                    # Write modified file
                    with open(file_path, "w", encoding="utf-8") as f:
                        f.write(new_code)
                    print(f"  Modified: {file_path}")

    return stats


######################################################################
## CLI Interface
######################################################################


def main():
    """Main entry point for the command-line interface."""
    parser = argparse.ArgumentParser(
        description="Modern AST-Based Import Transformer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with AST mode (default)
  %(prog)s -m seaborn -r ./seaborn_copy

  # With future annotations (recommended)
  %(prog)s -m seaborn -r ./seaborn_copy --type-mode future

  # Preview changes with diff
  %(prog)s -m astropy -r ./astropy_stats --diff

  # Dry run (no changes)
  %(prog)s -m mymodule -r ./mymodule --dry-run

  # Tokenizer only (no ast parse)
  %(prog)s -m mymodule -r ./mymodule --mode tokens

  # Full transformation with both type strategies
  %(prog)s -m mymodule -r ./mymodule --type-mode both --types Quantity Unit
        """,
    )

    # Required arguments
    parser.add_argument(
        "-m",
        "--module",
        required=True,
        help="Target module name to convert (e.g., 'seaborn', 'astropy')",
    )
    parser.add_argument(
        "-r",
        "--root",
        required=True,
        help="Root directory of the package",
    )

    # Transformation mode
    parser.add_argument(
        "--mode",
        choices=["ast", "tokens", "auto"],
        default="ast",
        help="Transformation mode (default: ast)",
    )

    # Type hint handling
    parser.add_argument(
        "--type-mode",
        choices=["future", "string", "both", "none"],
        default="future",
        help="Type hint handling strategy (default: future)",
    )
    parser.add_argument(
        "--types",
        nargs="+",
        default=["Quantity"],
        help="Type names to convert to strings (for STRING mode)",
    )

    # File selection
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".py", ".pyi", ".pyx", ".pxd", ".pxi"],
        help="File extensions to process (default: .py .pyi .pyx .pxd .pxi)",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        default=[],
        help="Patterns to exclude from processing",
    )

    # Behavior options
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be changed without writing files",
    )
    parser.add_argument(
        "--diff",
        action="store_true",
        help="Show diffs of changes instead of writing files",
    )
    parser.add_argument(
        "--skip-type-checking",
        action="store_true",
        help="Leave imports inside TYPE_CHECKING blocks absolute "
        "(default: rewrite them too)",
    )
    parser.add_argument(
        "--guard-typing",
        action="store_true",
        help="Move annotation-only imports newer than Python 3.8 / NumPy 1.20 "
        "(typing.Self, numpy.typing.NDArray, ...) under TYPE_CHECKING",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose output",
    )

    args = parser.parse_args()

    # Build configuration
    config = TransformConfig(
        target_module=args.module,
        root_dir=Path(args.root).resolve(),
        mode=TransformMode(args.mode),
        type_hint_mode=TypeHintMode(args.type_mode),
        file_extensions=set(args.extensions),
        exclude_patterns=args.exclude,
        dry_run=args.dry_run,
        show_diff=args.diff,
        skip_type_checking=args.skip_type_checking,
        guard_typing=args.guard_typing,
        raw_types=args.types,
        verbose=args.verbose,
    )

    # Validate root directory
    if not config.root_dir.exists():
        print(f"Error: Root directory does not exist: {config.root_dir}")
        sys.exit(1)

    if not config.root_dir.is_dir():
        print(f"Error: Root path is not a directory: {config.root_dir}")
        sys.exit(1)

    # Display configuration
    print("=" * 70)
    print("Modern AST-Based Import Transformer")
    print("=" * 70)
    print(f"Target module: {config.target_module}")
    print(f"Root directory: {config.root_dir}")
    print(f"Transform mode: {config.mode.value}")
    print(f"Type hint mode: {config.type_hint_mode.value}")
    print(f"File extensions: {', '.join(config.file_extensions)}")
    print(f"Dry run: {config.dry_run}")
    print(f"Show diff: {config.show_diff}")
    print("=" * 70)
    print()

    # Process directory
    stats = process_directory(config)

    # Display results
    print()
    print("=" * 70)
    print("Processing Complete")
    print("=" * 70)
    print(f"Total files found: {stats['total']}")
    print(f"Files processed: {stats['processed']}")
    print(f"Files modified: {stats['modified']}")
    print(f"Files with errors: {stats['errors']}")
    print(f"Files skipped: {stats['skipped']}")
    print("=" * 70)

    # Exit with appropriate code
    if stats["errors"] > 0:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()
