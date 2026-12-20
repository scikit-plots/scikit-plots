# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
A missing optional package skips a test module; nothing else does.

Before this rule an installed scikit-plots without the proxy's packages
reported dozens of collection errors (``ModuleNotFoundError: fastapi``,
``httpx``, ``bs4``) for a server the user never runs. ``tests/_optional.py``
names the packages that may be absent, and ``tests/conftest.py`` turns their
absence into a visible skip. These tests keep that list honest and narrow.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap

import pytest

from .. import _optional
from .._paths import RUNTIME_ROOT

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    tomllib = pytest.importorskip("tomli")


def _import_name(requirement: str) -> str:
    dist = re.split(r"[\s;<>=!~\[]", requirement.strip(), maxsplit=1)[0]
    dist = re.sub(r"[-_.]+", "-", dist).lower()
    return _optional.DISTRIBUTION_IMPORT_NAMES.get(dist, dist.replace("-", "_"))


def test_the_list_matches_the_partial_distribution_extras():
    from .._paths import REPOSITORY_ROOT  # skips outside a checkout

    meta = tomllib.loads(
        (REPOSITORY_ROOT / "libs" / "sphinx-ext" / "pyproject.toml").read_text(
            encoding="utf-8"
        )
    )
    extras = meta["project"]["optional-dependencies"]
    expected = {
        _import_name(r) for name in ("ai-assistant", "proxy") for r in extras[name]
    }
    assert _optional.OPTIONAL_IMPORTS == expected


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (ModuleNotFoundError("x", name="fastapi"), "fastapi"),
        (
            ModuleNotFoundError("x", name="redis.asyncio.cluster"),
            "redis",
        ),
        # A test requirement, not an extra: missing, it is an error, not a skip.
        (ModuleNotFoundError("x", name="cryptography.hazmat.primitives"), None),
        (ModuleNotFoundError("x", name="scikitplot._nope"), None),
        (
            ModuleNotFoundError("x", name="fastapi_extra"),
            None,
        ),  # a prefix is not the package
        (ModuleNotFoundError("x"), None),  # no name: cannot tell
        (
            ImportError("cannot import name 'X' from 'fastapi'", name="fastapi"),
            None,
        ),  # broken
        (RuntimeError("boom"), None),
        (None, None),
    ],
    ids=[
        "direct",
        "submodule",
        "test-requirement",
        "first-party",
        "prefix",
        "unnamed",
        "broken",
        "other",
        "none",
    ],
)
def test_only_a_missing_optional_package_is_recognised(exc, expected):
    assert _optional.missing_optional_import(exc) == expected


def test_the_chain_is_followed_and_stops_at_the_first_missing_module():
    def chained(inner):
        try:
            try:
                raise inner
            except ImportError as e:
                raise ImportError("attempted relative import") from e
        except ImportError as outer:
            try:
                raise RuntimeError("STORAGE_MODULE_MISSING") from outer
            except RuntimeError as wrapped:
                return wrapped

    assert (
        _optional.missing_optional_import(
            chained(ModuleNotFoundError("x", name="httpx"))
        )
        == "httpx"
    )
    assert (
        _optional.missing_optional_import(
            chained(ModuleNotFoundError("x", name="nope"))
        )
        is None
    )
    loop = RuntimeError("a")
    loop.__context__ = loop  # a cycle must not hang
    assert _optional.missing_optional_import(loop) is None


def test_require_env_turns_skips_back_into_errors(monkeypatch):
    import importlib.util

    # A name that is optional but certainly absent, so only the env var can hide it.
    monkeypatch.setattr(
        _optional, "OPTIONAL_IMPORTS", _optional.OPTIONAL_IMPORTS | {"skplt_absent_pkg"}
    )
    monkeypatch.delenv(_optional.REQUIRE_ENV, raising=False)
    assert importlib.util.find_spec("skplt_absent_pkg") is None
    assert _optional.absent_optional_imports(["skplt_absent_pkg"]) == [
        "skplt_absent_pkg"
    ]
    monkeypatch.setenv(_optional.REQUIRE_ENV, "1")
    assert (
        _optional.missing_optional_import(ModuleNotFoundError("x", name="fastapi"))
        is None
    )
    assert _optional.absent_optional_imports(["skplt_absent_pkg"]) == []


def test_absent_imports_refuses_names_that_are_not_optional(monkeypatch):
    monkeypatch.delenv(_optional.REQUIRE_ENV, raising=False)
    with pytest.raises(ValueError, match="not optional"):
        _optional.absent_optional_imports(["sphinx"])
    # A name that is always importable, made optional for this test: present
    # packages are never reported. (Real optional packages may all be absent,
    # as in the partial distributions' lanes.)
    monkeypatch.setattr(_optional, "OPTIONAL_IMPORTS", _optional.OPTIONAL_IMPORTS | {"json"})
    assert _optional.absent_optional_imports(["json"]) == []


def test_collection_and_runtime_skips_end_to_end(tmp_path):
    """A throwaway suite under this conftest: missing packages skip, the rest fail."""
    pkg = tmp_path / "suite"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "_optional.py").write_text(
        (RUNTIME_ROOT / "tests" / "_optional.py")
        .read_text(encoding="utf-8")
        .replace(
            '        "bs4",\n',
            '        "bs4",\n        "skplt_absent_optional_pkg",\n',
            1,
        ),
        encoding="utf-8",
    )
    conftest = (RUNTIME_ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    start = conftest.index("# Optional dependencies: a missing one skips the module")
    hooks = conftest[conftest.index("@pytest.hookimpl", start) :]
    (pkg / "conftest.py").write_text(
        "from typing import Any\n\nimport pytest\n\n\n" + hooks, encoding="utf-8"
    )
    tests = {
        "test_collect_optional.py": "import skplt_absent_optional_pkg\n\ndef test_x():\n    pass\n",
        "test_collect_other.py": "import skplt_absent_first_party\n\ndef test_x():\n    pass\n",
        "test_runtime.py": textwrap.dedent(
            """
            import pytest

            def test_body_optional():
                import skplt_absent_optional_pkg  # noqa: F401

            def test_body_other():
                import skplt_absent_first_party  # noqa: F401

            @pytest.mark.optional_deps("skplt_absent_optional_pkg")
            def test_marked():
                raise AssertionError("must not run")

            def test_plain():
                assert True
            """
        ),
    }
    for name, body in tests.items():
        (pkg / name).write_text(body, encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rs",
            "--continue-on-collection-errors",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:randomly",
            str(pkg),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={
            **{k: v for k, v in os.environ.items() if k != _optional.REQUIRE_ENV},
            "PYTHONPATH": str(tmp_path),
        },
    )
    out = result.stdout
    assert "1 failed, 1 passed, 3 skipped, 1 error" in out, out
    assert (
        out.count("optional dependency 'skplt_absent_optional_pkg' is not installed")
        == 3
    ), out
    assert "test_collect_other.py" in out and "ERROR" in out
