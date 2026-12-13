# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Runtime code leaves a trace when it swallows an exception.

A handler that catches ``Exception`` (or everything) and only does ``pass``
or ``continue`` makes every failure inside it disappear: a bug, a resource
error, a provider file left behind. Best-effort cleanup still swallows,
so the error being unwound stands, but it logs the exception type.

The same definition as ``tools/maint_tools/sweep_static.py``'s
``silent-broad-except``. These tests need only ``RUNTIME_ROOT``, so they run
from an installed wheel too.
"""
from __future__ import annotations

import ast
from collections import Counter

from .._paths import RUNTIME_ROOT

#: Runtime file -> number of silent broad handlers it may still hold, and why.
#: The list only shrinks; a file not listed may hold none.
_KEPT: dict[str, tuple[int, str]] = {
    "__init__.py": (7, "each carries `# noqa: BLE001` with its reason: the Sphinx build must not break on a log path"),
    "_hf_spaces_proxy/app.py": (1, "carries `# noqa: BLE001`"),
    "_hf_spaces_proxy/_utils/_storage.py": (2, "pending: the read-back after a failed write should name the decode errors it expects"),
    "_hf_spaces_proxy/security/continue_recovered_trust.py": (1, "pending: fail-closed key-type probe should name the errors it expects"),
    "_hf_spaces_proxy/security/probe_redis_authority.py": (1, "pending: an ACL denial should be the one error it expects"),
    "_hf_spaces_proxy/security/verify_native_status_provenance.py": (1, "pending: a signature mismatch should be the one error it expects"),
}


def _silent_handlers() -> Counter:
    found: Counter = Counter()
    for path in sorted(RUNTIME_ROOT.rglob("*.py")):
        rel = path.relative_to(RUNTIME_ROOT).as_posix()
        if rel.split("/")[0] == "tests":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if not isinstance(node, ast.ExceptHandler):
                continue
            broad = node.type is None or (
                isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
            )
            if broad and len(node.body) == 1 and isinstance(node.body[0], (ast.Pass, ast.Continue)):
                found[rel] += 1
    return found


def test_runtime_swallows_exceptions_only_where_listed() -> None:
    found = _silent_handlers()
    listed = {rel: count for rel, (count, _why) in _KEPT.items()}
    assert dict(found) == listed, (
        "a broad handler whose body is only pass/continue: log the exception type "
        "(or name the exceptions it expects); lower _KEPT when one is fixed"
    )


def test_every_kept_entry_says_why() -> None:
    assert all(count > 0 and why.strip() for count, why in _KEPT.values())
