"""
A release gate acts on the bytes it verified, never on a second read.

Pattern this file forbids, inside one function of ``_hf_spaces_proxy/security``::

    verify_something(output_dir=d, ...)   # reads and accepts d's documents
    docs = _load_output(d)                # reads d again: may be other bytes

Between the two reads another process that can write ``d`` may swap a file,
so the gate verifies one set of bytes and binds, signs or authorizes with
another. A gate copies ``d`` with ``security._frozen_input.frozen_copy`` and
verifies and reads the copy instead.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from .._paths import RUNTIME_ROOT

SECURITY = RUNTIME_ROOT / "_hf_spaces_proxy" / "security"

#: Functions that read a gate directory's documents.
READERS = frozenset(
    {
        "_read",
        "_read_json",
        "_load_output",
        "_load_witness_output",
        "_docs_from_dir",
        "_native_docs",
        "_continuity_docs",
        "_lifecycle_docs",
        "_run167_docs",
    }
)
#: A call is a directory verifier when its name says so and it takes a directory.
_VERIFIER = re.compile(r"^_?verify_|^_verify_run16[0-9]$|^_replay$")


def _base(node: ast.AST) -> str | None:
    """Return the directory a path expression starts from (``d`` in ``d / "x.json"``)."""
    while True:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            node = node.left
        elif isinstance(node, ast.Call) and ast.unparse(node.func) in {"Path", "_regular_dir"}:
            if not node.args:
                return None
            node = node.args[0]
        elif isinstance(node, ast.Name):
            return node.id
        else:
            return None


def _private_dirs(fn: ast.AST) -> set[str]:
    """Names of directories the function made itself with ``tempfile``."""
    private: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                expr = item.context_expr
                if (
                    isinstance(expr, ast.Call)
                    and ast.unparse(expr.func).endswith("TemporaryDirectory")
                    and isinstance(item.optional_vars, ast.Name)
                ):
                    private.add(item.optional_vars.id)
    assigns = sorted(
        (n for n in ast.walk(fn) if isinstance(n, ast.Assign)), key=lambda n: n.lineno
    )
    for node in assigns:
        made = "mkdtemp" in ast.unparse(node.value) or _base(node.value) in private
        if made:
            private.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return private


def _reread_sites(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        verified: dict[str, int] = {}
        # A private copy may be read after it was verified: that is the fix.
        frozen = {
            item.optional_vars.id
            for node in ast.walk(fn)
            if isinstance(node, (ast.With, ast.AsyncWith))
            for item in node.items
            if isinstance(item.context_expr, ast.Call)
            and ast.unparse(item.context_expr.func).rsplit(".", 1)[-1] == "frozen_copy"
            and isinstance(item.optional_vars, ast.Name)
        }
        frozen |= _private_dirs(fn)
        calls = sorted(
            (n for n in ast.walk(fn) if isinstance(n, ast.Call)), key=lambda n: n.lineno
        )
        # ``root = _regular_dir(d)`` / ``p = d / name``: ``root`` and ``p`` are ``d``.
        alias: dict[str, str] = {}
        # ``kwargs["output_dir"] = d`` then ``verify(**kwargs)``.
        packed: dict[str, list[str]] = {}
        for node in sorted(
            (n for n in ast.walk(fn) if isinstance(n, ast.Assign)), key=lambda n: n.lineno
        ):
            source = _base(node.value)
            for target in node.targets:
                if isinstance(target, ast.Name) and source and source != target.id:
                    alias[target.id] = alias.get(source, source)
                elif (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and isinstance(target.slice, ast.Constant)
                    and str(target.slice.value).endswith("_dir")
                    and source
                ):
                    packed.setdefault(target.value.id, []).append(source)

        def resolve(name: str | None) -> str | None:
            return alias.get(name, name) if name else None

        for call in calls:
            name = ast.unparse(call.func).rsplit(".", 1)[-1]
            if _VERIFIER.search(name):
                bases = [
                    _base(kw.value) for kw in call.keywords if kw.arg and kw.arg.endswith("_dir")
                ] + [
                    source
                    for kw in call.keywords
                    if kw.arg is None and isinstance(kw.value, ast.Name)
                    for source in packed.get(kw.value.id, [])
                ]
                for base in bases:
                    if base and base not in frozen and resolve(base) not in frozen:
                        verified.setdefault(resolve(base), call.lineno)
            elif name in READERS and call.args:
                base = resolve(_base(call.args[0]))
                if base in verified and call.lineno > verified[base]:
                    found.append(
                        f"{path.name}:{fn.name}: verified {base!r} at line "
                        f"{verified[base]}, read again at line {call.lineno}"
                    )
            elif name == "iterdir" and isinstance(call.func, ast.Attribute):
                base = resolve(_base(call.func.value))
                if base in verified and call.lineno > verified[base]:
                    found.append(f"{path.name}:{fn.name}: lists {base!r} after verifying it")
    return found


def test_no_gate_reads_a_directory_again_after_verifying_it() -> None:
    sites = [site for path in sorted(SECURITY.glob("*.py")) for site in _reread_sites(path)]
    assert sites == [], "\n".join(sites)


@pytest.mark.parametrize(
    "source, expected",
    [
        ("def f(d):\n    verify_x(output_dir=d)\n    _load_output(d)\n", 1),
        ("def f(d):\n    verify_x(output_dir=d)\n    _read_json(Path(d) / 'a.json', 'C')\n", 1),
        ("def f(d):\n    verify_x(output_dir=d)\n    {p for p in d.iterdir()}\n", 1),
        ("def f(d):\n    with frozen_copy(d, fail=f, code='C') as c:\n"
         "        verify_x(output_dir=c)\n        _load_output(c)\n", 0),
        ("def f(d):\n    _load_output(d)\n    verify_x(output_dir=d)\n", 0),
        ("def f(d):\n    verify_x(output_dir=d)\n    root = _regular_dir(d)\n"
         "    {p for p in root.iterdir()}\n", 1),
        ("def f(d):\n    verify_x(output_dir=d)\n    p = d / 'a.json'\n    _read_json(p, 'C')\n", 1),
        ("def f(d, kw):\n    kw['output_dir'] = d\n    verify_x(**kw)\n    _run167_docs(d)\n", 1),
        ("def f(d):\n    tmp = Path(tempfile.mkdtemp())\n    n = tmp / 'x'\n"
         "    verify_x(output_dir=n)\n    _load_output(n)\n", 0),
    ],
)
def test_the_rule_finds_the_pattern(tmp_path: Path, source: str, expected: int) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text(source, encoding="utf-8")
    assert len(_reread_sites(sample)) == expected
