"""
Release-contract regression gates (MCP-CLOSE-001 / MCP-CLOSE-002).

The base import surface must not require pydantic (server-only dep), and the
advertised `[mcp]` extra must declare its real direct dependencies.
"""
import pathlib
import subprocess
import sys

import pytest

from ._extras import PYDANTIC_MIN, STARLETTE_MIN

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]  # contains scikitplot/


def test_import_and_discovery_without_pydantic():
    # MCP-CLOSE-002: `import scikitplot.mcp` + SDK-free discovery must work with
    # pydantic absent. Robust to a parent interpreter that preloaded pydantic: the
    # subprocess clears any preloaded pydantic modules, then installs an import
    # blocker, so a fresh import that needed pydantic would raise (and fail).
    probe = (
        "import builtins, sys\n"
        "for _m in [m for m in sys.modules if m == 'pydantic' or m.startswith('pydantic.')]:\n"
        "    del sys.modules[_m]\n"
        "_real = builtins.__import__\n"
        "def _block(name, *a, **k):\n"
        "    if name.split('.')[0] == 'pydantic':\n"
        "        raise ImportError('pydantic blocked for test')\n"
        "    return _real(name, *a, **k)\n"
        "builtins.__import__ = _block\n"
        "import scikitplot.mcp as M\n"
        "assert M.server_runtime_status()['retrieval_available'] is True\n"
        "assert M.server_capabilities()['effect_class'] == 'read_only'\n"
        "from scikitplot.mcp._hybrid import HybridRetriever\n"
        "assert 'pydantic' not in sys.modules, 'pydantic was imported by the base surface'\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True, text=True, cwd=str(_REPO_ROOT),
    )
    assert r.returncode == 0, (
        f"base import surface required pydantic: {r.stdout!r} {r.stderr[-500:]!r}"
    )


def test_cli_introspection_without_pydantic():
    # MCP-CLOSE-R3: --help / --print-effective-config / --list-capabilities must run
    # without importing the pydantic-backed server tier.
    for argv in (["--help"], ["--print-effective-config"], ["--list-capabilities"]):
        probe = (
            "import builtins, sys\n"
            "for _m in [m for m in sys.modules if m == 'pydantic' or m.startswith('pydantic.')]:\n"
            "    del sys.modules[_m]\n"
            "_real = builtins.__import__\n"
            "def _block(name, *a, **k):\n"
            "    if name.split('.')[0] in ('pydantic', 'mcp', 'mcp_types'):\n"
            "        raise ImportError('server-tier blocked for test')\n"
            "    return _real(name, *a, **k)\n"
            "builtins.__import__ = _block\n"
            "from scikitplot.mcp.__main__ import main\n"
            f"sys.exit(main({argv!r}))\n"
        )
        r = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True, text=True, cwd=str(_REPO_ROOT),
        )
        assert r.returncode == 0, (
            f"`python -m scikitplot.mcp {' '.join(argv)}` needed the server tier: "
            f"{r.stdout[-200:]!r} {r.stderr[-500:]!r}"
        )


def test_searchservice_lazily_requires_pydantic_but_is_reachable():
    # SearchService is a server-tier export: reachable from the package, backed by
    # pydantic, which is optional (the [mcp] extra).
    pytest.importorskip("pydantic", minversion=PYDANTIC_MIN)
    import scikitplot.mcp as M
    from scikitplot.mcp._demo import builtin_demo_retriever
    out = M.SearchService(builtin_demo_retriever()).search("doc", 3)
    assert out.count == len(out.passages) == len(out.citations)


def _run_probe(probe, *argv):
    return subprocess.run(
        [sys.executable, "-c", probe, *argv],
        capture_output=True, text=True, cwd=str(_REPO_ROOT),
    )


@pytest.mark.parametrize(
    ("stub", "kind", "name"),
    [
        pytest.param(
            "raise ModuleNotFoundError(\"No module named 'pydantic'\", name='pydantic')",
            "ModuleNotFoundError", "pydantic", id="missing",
        ),
        pytest.param(
            "import pydantic_core_is_absent",
            "ModuleNotFoundError", "pydantic_core_is_absent", id="half-installed",
        ),
        pytest.param("", "ImportError", "pydantic", id="too-old"),
    ],
)
def test_server_names_say_which_extra_to_install(tmp_path, stub, kind, name):
    # A stand-in ``pydantic`` fails the way a missing, a half-installed and a
    # too old one do, so the test needs no particular environment. Every server
    # name must name the extra and keep the cause. The type and ``name`` stay
    # those of the cause: libs/_tools/verify.py and ``pytest.importorskip``
    # tell a missing package from a fault by them.
    if sys.version_info < (3, 9):
        # Python 3.8 stops before pydantic: its ``typing`` has no ``Annotated``.
        kind, name = "ImportError", "typing"
    (tmp_path / "pydantic").mkdir()
    (tmp_path / "pydantic" / "__init__.py").write_text(stub + "\n", encoding="utf-8")
    probe = (
        "import sys\n"
        "stubs, kind, missing = sys.argv[1:]\n"
        "for _m in [m for m in sys.modules if m.split('.')[0] == 'pydantic']:\n"
        "    del sys.modules[_m]\n"
        "sys.path.insert(0, stubs)\n"
        "import scikitplot.mcp as M\n"
        "for public in ('CitationOutput', 'SearchDocsOutput', 'SearchService',\n"
        "               'create_server'):\n"
        "    try:\n"
        "        getattr(M, public)\n"
        "    except ImportError as exc:\n"
        "        text, cause = str(exc), exc.__cause__\n"
        "        assert 'pip install \"scikit-plots[mcp]\"' in text, (public, text)\n"
        "        assert type(exc).__name__ == kind, (public, type(exc))\n"
        "        assert exc.name == missing, (public, exc.name)\n"
        "        assert isinstance(cause, ImportError), (public, cause)\n"
        "        assert str(cause) in text, (public, text)\n"
        "    else:\n"
        "        raise AssertionError(public + ' did not raise')\n"
    )
    r = _run_probe(probe, str(tmp_path), kind, name)
    assert r.returncode == 0, r.stderr[-800:]


def test_a_fault_of_this_package_is_not_reported_as_a_missing_extra():
    # Only the imports of the server tier are guarded: a name that our own module lost is a
    # bug, and "install the extra" would send the user the wrong way.
    r = _run_probe(
        "import scikitplot.mcp as M\n"
        "del M._outcome.FAILED\n"
        "try:\n"
        "    M.SearchService\n"
        "except ImportError as exc:\n"
        "    assert exc.name == 'scikitplot.mcp._outcome', exc.name\n"
        "    assert 'pip install' not in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('did not raise')\n"
    )
    assert r.returncode == 0, r.stderr[-800:]


def test_mcp_extra_declares_server_dependencies():
    # MCP-CLOSE-001: the advertised extra must declare pydantic + the SDK range.
    pp = _REPO_ROOT / "pyproject.toml"
    if not pp.exists():
        pytest.skip("pyproject.toml not present in this layout")
    text = pp.read_text(encoding="utf-8")
    start = text.find("\nmcp = [")
    if start == -1:
        pytest.fail("no [mcp] optional-dependency group found")
    # Terminate at the array-closing ']' on its own line, not at a ']' inside a
    # comment (e.g. the literal "[mcp]" mentioned in a comment).
    body = text[start:]
    end = body.find("\n]")
    block = body[: end + 2] if end != -1 else body
    assert "pydantic" in block, "[mcp] extra must declare pydantic (server model dep)"
    assert "mcp>=2.0.0,<3" in block, "[mcp] extra must pin the SDK range mcp>=2.0.0,<3"
    assert 'python_version < "3.10"' not in block, "no <3.10 SDK fallback allowed"
    # MCP-CLOSE-R2: the SDK line must carry NO python marker, so [mcp] fails to
    # resolve on <3.10 instead of leaving a partial (pydantic-only) extra.
    import re as _re
    # MCP-M00-10, adjudicated in run M01 and re-enabled here: a marker makes pip
    # DROP the SDK on 3.8/3.9 and install a pydantic-only extra that cannot
    # serve. Without it the SDK's own Requires-Python rejects the interpreter
    # and resolution fails loudly, which is the intended behaviour.
    sdk_lines = [l for l in block.splitlines() if 'mcp>=2.0.0,<3' in l]
    assert sdk_lines and all('python_version' not in l for l in sdk_lines), (
        'the mcp SDK requirement must not carry a python_version marker')
    # M01-01: starlette is imported directly by the server layer, so it must be
    # declared rather than inherited from the SDK transitively.
    assert any('starlette' in l for l in block.splitlines()), (
        'the [mcp] extra must declare starlette explicitly')


def test_package_import_does_not_load_the_entry_point():
    # ``import scikitplot.mcp`` must not import ``scikitplot.mcp.__main__``:
    # ``python -m scikitplot.mcp`` would then find it in ``sys.modules`` and
    # run it a second time as ``__main__`` (runpy's RuntimeWarning). The entry
    # point's names stay reachable from the package, lazily.
    probe = (
        "import sys\n"
        "import scikitplot.mcp as M\n"
        "assert 'scikitplot.mcp.__main__' not in sys.modules, 'entry point imported'\n"
        "assert {'main', 'RuntimeConfig'} <= set(M.__all__) and 'main' in dir(M)\n"
        "assert M.main.__module__ == 'scikitplot.mcp.__main__'\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True, text=True, cwd=str(_REPO_ROOT),
    )
    assert r.returncode == 0, r.stderr[-500:]


def test_python_dash_m_runs_without_a_runpy_warning():
    # With ``-W error::RuntimeWarning`` the warning above is an exit status 1.
    r = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "scikitplot.mcp",
         "--print-effective-config"],
        capture_output=True, text=True, cwd=str(_REPO_ROOT),
    )
    assert r.returncode == 0, r.stderr[-500:]
    assert "found in sys.modules" not in r.stderr


def test_skip_floors_match_the_mcp_extra():
    # The tests skip below these floors (tests/_extras.py); they must be the
    # floors the extra declares, not a looser or stricter copy.
    pp = _REPO_ROOT / "pyproject.toml"
    if not pp.exists():
        pytest.skip("pyproject.toml not present in this layout")
    import re

    text = pp.read_text(encoding="utf-8")
    start = text.find("\nmcp = [")
    block = text[start: start + text[start:].find("\n]") + 2]
    declared = dict(re.findall(r"'(pydantic|starlette)>=([0-9.]+)", block))
    assert declared == {"pydantic": PYDANTIC_MIN, "starlette": STARLETTE_MIN}, declared
