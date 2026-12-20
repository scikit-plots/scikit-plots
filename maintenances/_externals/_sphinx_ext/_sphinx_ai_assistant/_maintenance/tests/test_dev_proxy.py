# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Tests of ``dev_proxy.py``: what importing it does, and what starting it needs.

``_maintenance/tools/dev_proxy.py`` is a developer script (``python
maintenances/.../_maintenance/tools/dev_proxy.py``) for a local proxy on port
8787. It does not ship with the library. Its start-up check for ``HF_TOKEN``
used to be a module-level statement, so loading it without the variable
ended the interpreter with ``SystemExit(1)``; it also checks the size of
upstream responses before and while reading them.

Notes
-----
**Developer.** A script has no package, so it is loaded from its file under a
private name, fresh for each ``HF_TOKEN`` it must read, with ``sys.path``
restored afterwards: at import it puts the runtime ``_hf_spaces_proxy``
folder on the path, and the ``_space`` modules it imports by that name are
dropped again, so this process keeps one copy of the server.
"""

from __future__ import annotations

import importlib.util
import sys

import httpx
import pytest

from ._paths import MAINTENANCE_ROOT

#: Located through the tests' path authority, never by counting parents of
#: this file (``_architecture/test_test_layout.py`` enforces that).
SOURCE = MAINTENANCE_ROOT / "_maintenance" / "tools" / "dev_proxy.py"


def _load(monkeypatch, token):
    """Load ``dev_proxy.py`` with ``HF_TOKEN`` set to ``token`` (``None``: unset)."""
    if token is None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
    else:
        monkeypatch.setenv("HF_TOKEN", token)
    monkeypatch.setattr(sys, "path", list(sys.path))
    # dev_proxy imports the server package by its Docker name
    # (``_space``); drop those modules afterwards so this process
    # keeps one copy of the server, under its package name.
    before = set(sys.modules)
    spec = importlib.util.spec_from_file_location("_dev_proxy_under_test", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in set(sys.modules) - before:
        if name.split(".")[0] == "_space":
            del sys.modules[name]
    return module


def test_importing_without_a_token_does_not_exit(monkeypatch):
    module = _load(monkeypatch, None)
    assert module.HF_TOKEN == ""
    assert callable(module.main)


def test_starting_without_a_token_exits_with_an_actionable_message(monkeypatch, caplog):
    module = _load(monkeypatch, None)

    def never(*args, **kwargs):  # the server must not be reached
        raise AssertionError("the server was started without a token")

    monkeypatch.setattr(module, "HTTPServer", never)
    with caplog.at_level("ERROR", logger="dev_proxy"), pytest.raises(SystemExit) as stopped:
        module.main()
    assert stopped.value.code == 1
    assert "HF_TOKEN environment variable is not set" in caplog.text
    assert "export HF_TOKEN=" in caplog.text


def test_starting_with_a_token_reaches_the_server(monkeypatch):
    module = _load(monkeypatch, "value-for-this-test-only")
    started = []

    class _Server:
        def __init__(self, address, handler):
            started.append(address)

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            started.append("closed")

    monkeypatch.setattr(module, "HTTPServer", _Server)
    module.main()
    assert started == [("127.0.0.1", module.PORT), "closed"]


def test_the_stub_responder_is_available_from_a_checkout():
    """dev_proxy finds the stub in the server package, as the Docker image does."""
    import subprocess

    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('dp', {str(SOURCE)!r}); "
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
        "print(m._STUB_AVAILABLE, m.CHAT_CONTRACT)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env={**__import__("os").environ, "HF_TOKEN": "hf_x"},
        capture_output=True, encoding="utf-8", timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["True", "scikitplot-chat-v1"]


class _SyncChunks(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes]):
        self._chunks = chunks

    def __iter__(self):
        yield from self._chunks


def test_b43_dev_proxy_enforces_declared_and_streamed_limits(monkeypatch):
    dev = _load(monkeypatch, "hf_test_token")
    declared = httpx.Response(
        200,
        headers={"content-length": "4097"},
        stream=_SyncChunks([b"ok"]),
        request=httpx.Request("GET", "https://upstream.example"),
    )
    with pytest.raises(dev._UpstreamResponseTooLarge):
        dev._read_upstream_limited(declared, 4096)

    invalid = httpx.Response(
        200,
        headers={"content-length": "+12"},
        stream=_SyncChunks([b"ok"]),
        request=httpx.Request("GET", "https://upstream.example"),
    )
    with pytest.raises(dev._UpstreamResponseTooLarge):
        dev._read_upstream_limited(invalid, 4096)

    chunked = httpx.Response(
        200,
        stream=_SyncChunks([b"a" * 2048, b"b" * 2049]),
        request=httpx.Request("GET", "https://upstream.example"),
    )
    with pytest.raises(dev._UpstreamResponseTooLarge):
        dev._read_upstream_limited(chunked, 4096)
