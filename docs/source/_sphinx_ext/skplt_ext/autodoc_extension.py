# skplt_ext/autodoc_extension.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Document constants and type aliases with their own words, not with those of their type.

Notes
-----
**User note** -- ``scikitplot.corpus.CharOffset`` says "Zero-based character
offset within a source document.", not "int([x]) -> integer", and the page of
``scikitplot.corpus.MetadataDict`` is not empty.

**Developer note** -- A constant has no docstring, so Python answers with that
of its type. Its words are the ``#:`` comment beside its definition, and
autodoc looks for them only in the module that it was asked for. The public
name is an import, so :func:`_definitions` follows the imports in the source.
What is shown comes from the source alone, never from the running object: two
builds on two computers write the same words.

``numpydoc`` offers a call signature for everything that is callable and has a
docstring. ``dict[str, Any]`` is both, through ``dict``. Sphinx 9 keeps no
signature for data, fails to store the offered one, and drops the whole
description. The first answer to ``autodoc-process-signature`` counts, so
:func:`no_signature_for_data` answers for data before ``numpydoc`` is asked: no
signature. Sphinx ignores an answer that is not text, so an instance with a
signature of its own keeps it.
"""

import ast
import dataclasses
import functools
import importlib
import importlib.util
import inspect
import os
import typing
from collections.abc import Mapping

from sphinx.errors import PycodeError
from sphinx.pycode import ModuleAnalyzer
from sphinx.util.typing import restify

LONGEST_VALUE = 60
_PLAIN = {bool, int, float, complex, str}
_COPIES = {"dict", "frozenset", "list", "set", "tuple", "MappingProxyType"}


class _Bindings(ast.NodeVisitor):
    """List what gives a name a value when a module is imported.

    ``found`` holds ``(name, step)`` in the order of the source. A step is
    ``(module, name)`` for an import and the node for everything else.
    """

    def __init__(self, package, tree):
        self.package, self.found = package, []
        self.visit(tree)

    def visit_ImportFrom(self, node):
        origin = importlib.util.resolve_name("." * node.level + (node.module or ""), self.package)
        self.found += [(alias.asname or alias.name, (origin, alias.name)) for alias in node.names]

    def visit_Assign(self, node):
        self.found += [(target.id, node) for target in node.targets if isinstance(target, ast.Name)]
        for part in [node.value, *node.targets]:
            if not isinstance(part, ast.Name):
                self.visit(part)

    def visit_AnnAssign(self, node):
        if node.value is not None and isinstance(node.target, ast.Name):
            self.found.append((node.target.id, node))

    def visit_Name(self, node):
        if not isinstance(node.ctx, ast.Load):
            self.found.append((node.id, node))

    def visit_FunctionDef(self, node):
        inside = [name for part in ast.walk(node) if isinstance(part, ast.Global) for name in part.names]
        self.found += [(name, node) for name in (node.name, *inside)]

    visit_AsyncFunctionDef = visit_ClassDef = visit_FunctionDef


@functools.lru_cache(maxsize=None)
def _read(module):
    """Return the comments and the bindings of a module; ``PycodeError`` without a source."""
    analyzer = ModuleAnalyzer.for_module(module)
    comments = analyzer.find_attr_docs()
    package = importlib.import_module(module).__package__
    return comments, _Bindings(package, ast.parse(analyzer.code)).found


def _get(module, name, unknown=None):
    """Return ``module.name``; ``None`` when the module has no such name."""
    try:
        return getattr(importlib.import_module(module), name, None)
    except ImportError:
        return unknown


def _definitions(module, name, seen):
    """
    Follow the imports of ``module.name`` to every place that can define it.

    Parameters
    ----------
    module, name : str
        Where the constant is public, and its name there.
    seen : set
        The names that were followed already; imports can go in a circle.

    Returns
    -------
    list of tuple
        ``(module, name, comment, value)`` of each place: the lines of the ``#:``
        comment, and the expression that is assigned. The value is ``None`` when
        there is no assignment to read: a loop, a function, compiled code.
    """
    if (module, name) in seen:
        return []
    seen.add((module, name))
    try:
        comments, bindings = _read(module)
    except PycodeError:  # compiled
        return [(module, name, [], None)]
    comment, places, bound = comments.get(("", name), []), [], False
    for target, step in bindings:
        if target == "*":  # what cannot be imported here can define it elsewhere
            step = (step[0], name)
            if _get(*step, unknown=True) is None:
                continue
        elif target != name:
            continue
        bound = True
        if isinstance(step, tuple):
            places += _definitions(*step, seen)
        else:
            places.append((module, name, comment, getattr(step, "value", None)))
    return places if bound else [(module, name, comment, None)]


def _comment(module, name, obj):
    """Return the lines of the ``#:`` comment beside the definition; the last one counts."""
    comments = [
        place[2]
        for place in _definitions(module, name, set())
        if any(place[2]) and _get(*place[:2]) is obj
    ]
    return list(comments[-1]) if comments else []


def own_words(module, name, obj):
    """
    Return the words of a constant or a type alias.

    Parameters
    ----------
    module, name : str
        Where it is public, and its name there.
    obj : object
        The constant.

    Returns
    -------
    list of str or None
        Its ``#:`` comment. An empty list when it has no words, only those of its
        type. ``None`` when its docstring is its own and stays: a function, a
        class, an instance such as ``scikitplot.stats.tweedie``.
    """
    if inspect.isroutine(obj) or inspect.ismodule(obj):
        return None
    if isinstance(obj, type):
        if obj.__name__ == name:
            return None
        return _comment(module, name, obj) or ([] if obj.__module__ == "builtins" else None)
    of_its_type = (None, type(obj).__doc__, getattr(typing.get_origin(obj), "__doc__", None))
    if getattr(obj, "__doc__", None) not in of_its_type:
        return None
    return _comment(module, name, obj)


def value_in_words(module, name, obj):
    """
    Return the value of a constant if the source writes it out and it is short.

    Parameters
    ----------
    module, name : str
        Where it is public, and its name there.
    obj : object
        The constant.

    Returns
    -------
    str
        "Value: ``10``" for a number, a truth value, a text or a tuple of these
        with at most ``LONGEST_VALUE`` characters; "35 entries" for another
        collection; otherwise empty.

    Notes
    -----
    **Developer note** -- What is calculated, such as ``Path.home() / "x"``, or
    has two definitions (``if``, ``try``), can differ on another computer: it is
    not shown. A set has another order in every run: it is counted.
    """
    node = ast.Name(name)
    while isinstance(node, ast.Name):  # WARN = WARNING
        places = _definitions(module, node.id, set())
        if len(places) != 1:
            return ""
        module, _, _, node = places[0]
    if node is None:
        return ""
    try:
        value = ast.literal_eval(node)
    except ValueError:
        value = None
    if type(value) is type(obj) and value == obj:
        parts = value if type(value) is tuple else [value]
        text = repr(value)
        if len(text) <= LONGEST_VALUE and "`" not in text and all(type(part) in _PLAIN for part in parts):
            return f"Value: ``{text}``"
    if isinstance(node, ast.Call) and len(node.args) < 2 and not node.keywords:
        if getattr(node.func, "attr", getattr(node.func, "id", None)) in _COPIES:  # frozenset({...})
            node = node.args[0] if node.args else ast.Tuple([])
    entries = getattr(node, "elts", getattr(node, "keys", None))
    if entries is None or any(part is None or isinstance(part, ast.Starred) for part in entries):
        return ""
    if len(entries) != len(obj):  # filled later, or one entry is written twice
        return ""
    return "1 entry" if len(entries) == 1 else f"{len(entries)} entries"


def _varies(value, sorts=True):
    """
    Return whether the next build, or another computer, can print another value.

    Parameters
    ----------
    value : object
        A constant, or a part of one.
    sorts : bool
        Whether Sphinx prints this part and sorts its sets. The ``repr`` of a
        dataclass does not.

    Returns
    -------
    bool
        True for a path, a text that holds the home folder, and a set that nobody
        sorts.
    """
    if isinstance(value, os.PathLike):
        return True
    if isinstance(value, str):
        home = os.path.expanduser("~")
        return len(home) > 1 and home in value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        parts = [getattr(value, field.name) for field in dataclasses.fields(value) if field.repr]
        return any(_varies(part, sorts=False) for part in parts)
    if isinstance(value, Mapping):
        sorts = sorts and isinstance(value, dict)
        return any(_varies(part, sorts) for pair in value.items() for part in pair)
    if isinstance(value, (set, frozenset)):
        return (not sorts and len(value) > 1) or any(_varies(part, sorts) for part in value)
    return isinstance(value, (list, tuple)) and any(_varies(part, sorts) for part in value)


def words_for_data(app, what, name, obj, options, lines):
    """Show the comment of a constant on its page."""
    if what == "data":
        module, _, name = name.rpartition(".")
        lines[:] = own_words(module, name, obj) or lines


def no_words_for_data(app, what, name, obj, options, lines):
    """Empty the page of a constant without words; ``numpydoc`` left a line of its own there."""
    if what == "data":
        module, _, name = name.rpartition(".")
        if own_words(module, name, obj) == []:
            lines.clear()


def words_for_an_alias(app, name, obj, options, bases):
    """Give autodoc the comment of a class with a second name, before it looks for one."""
    module, _, name = name.rpartition(".")
    if isinstance(obj, type) and obj.__name__ != name:
        comment = _comment(module, name, obj)
        if comment:
            words = [*comment, f"alias of {restify(obj)}", ""]
            ModuleAnalyzer.for_module(module).attr_docs.setdefault(("", name), words)


def no_signature_for_data(app, what, name, obj, options, args, retann):
    """Answer for data that there is no signature, and hide a value that varies."""
    if what != "data":
        return None  # the next handler answers
    if _varies(obj):
        options.no_value = True
    return None, None


def setup(app):
    """Connect the handlers around ``numpydoc``, whose priority is the default 500."""
    app.connect("autodoc-process-signature", no_signature_for_data, priority=400)
    app.connect("autodoc-process-bases", words_for_an_alias)
    app.connect("autodoc-process-docstring", words_for_data, priority=400)
    app.connect("autodoc-process-docstring", no_words_for_data, priority=600)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
