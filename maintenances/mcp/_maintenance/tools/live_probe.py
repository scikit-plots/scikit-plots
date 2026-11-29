#!/usr/bin/env python3
"""
Drive the real MCP server over a real transport with the official SDK client.

Why this exists
---------------
The ``stdio_live`` and ``http_live`` release lanes of this area need proof
that a separate ``python -m scikitplot.mcp`` process answers the MCP protocol
over that transport. In-process tests (``tests/test_protocol_in_memory.py``)
cannot give it: they never start a process or open a port. This tool starts
the server, connects with the official ``mcp`` SDK ``Client`` and runs one
fixed exchange, the same each time:

1. ``initialize`` and ``tools/list``: ``search_docs`` is listed;
2. ``search_docs`` with ``{"query": "transport", "k": 2}``, twice: no error,
   at least one passage, ``count`` equal to the number of passages and
   citations, both calls give the same structured result;
3. ``resources/read`` of ``docs://chunk/{doc_id}`` for the first citation:
   one non-empty text content.

``http`` also starts the server on a free local port, waits for its health
route and checks that it answers 200, then runs the exchange against
``http://127.0.0.1:PORT/mcp``.

Usage
-----
::

    python -B maintenances/mcp/_maintenance/tools/live_probe.py {stdio,http}
        [--python EXE] [--timeout SECONDS] [--json]

Exit status 0 when every check passes, 1 when one fails, 2 when the probe
cannot run (no ``mcp`` SDK, the server did not start).

Notes
-----
**What it does not prove.** One exchange with the built-in demo corpus: not
throughput, not authentication (the server binds 127.0.0.1 only), not a
remote client. It exercises what the lanes claim: a process, a transport,
the protocol.

**Developer notes.** The ``mcp`` SDK is imported inside the functions that
need it and ``scikitplot`` is never imported here: the server runs in its
own interpreter (``--python``, default this one), so the maintenance plane
does not import the runtime (``check_trackers.py`` checks this). Standard
library plus the SDK; Python 3.10 and newer, as the SDK requires.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

#: Version of the ``--json`` report.
FORMAT = 1

#: The query and size of the fixed exchange.
QUERY = {"query": "transport", "k": 2}

#: Default seconds to wait for the HTTP server and for each request.
TIMEOUT = 30.0

#: Seconds between health checks while the HTTP server starts.
_POLL = 0.2


class ProbeUnavailable(RuntimeError):
    """The probe cannot run here (exit status 2)."""


def check_exchange(listed: Sequence[str], first: Dict[str, Any], second: Dict[str, Any],
                   chunk_text: Optional[str]) -> List[str]:
    """
    Return the failed checks of one exchange; an empty list means it passed.

    Parameters
    ----------
    listed : sequence of str
        Tool names from ``tools/list``.
    first, second : dict
        ``{"is_error": bool, "content": dict or None}`` for the two calls.
    chunk_text : str or None
        Text of the resource read for the first citation, or ``None``.

    Returns
    -------
    list of str
        One line per failed check.
    """
    failed = []
    if "search_docs" not in listed:
        failed.append(f"tools/list does not list search_docs: {sorted(listed)}")
    for name, call in (("first", first), ("second", second)):
        if call.get("is_error"):
            failed.append(f"{name} search_docs call returned an error")
    content = first.get("content") or {}
    passages = content.get("passages") or []
    citations = content.get("citations") or []
    if not passages:
        failed.append("search_docs returned no passage for 'transport'")
    if content.get("count") != len(passages) or len(passages) != len(citations):
        failed.append(
            f"count {content.get('count')!r} does not match {len(passages)} passages "
            f"and {len(citations)} citations"
        )
    if first.get("content") != second.get("content"):
        failed.append("two identical search_docs calls gave different results")
    if not chunk_text:
        failed.append("resources/read of the first citation gave no text")
    return failed


async def _exchange(target: Any, timeout: float) -> Dict[str, Any]:
    """Run the fixed exchange against ``target`` (a URL or stdio parameters)."""
    from mcp import Client  # noqa: PLC0415

    async with Client(target, read_timeout_seconds=timeout) as client:
        tools = await client.list_tools()
        listed = [tool.name for tool in tools.tools]
        calls = []
        for _ in range(2):
            result = await client.call_tool("search_docs", dict(QUERY))
            calls.append({"is_error": bool(result.is_error), "content": result.structured_content})
        citations = (calls[0]["content"] or {}).get("citations") or []
        chunk_text = None
        if citations:
            doc_id = citations[0].get("doc_id")
            read = await client.read_resource(f"docs://chunk/{doc_id}")
            texts = [getattr(item, "text", "") for item in read.contents]
            chunk_text = texts[0] if len(texts) == 1 else None
    failed = check_exchange(listed, calls[0], calls[1], chunk_text)
    content = calls[0]["content"] or {}
    return {
        "tools": sorted(listed),
        "count": content.get("count"),
        "doc_ids": [c.get("doc_id") for c in content.get("citations") or []],
        "failed": failed,
    }


def _require_sdk() -> str:
    """Return the installed ``mcp`` SDK version, or raise :class:`ProbeUnavailable`."""
    try:
        from importlib.metadata import version  # noqa: PLC0415

        found = version("mcp")
        import mcp  # noqa: F401, PLC0415
    except Exception as exc:  # noqa: BLE001 - any failure means the lane cannot run
        raise ProbeUnavailable(f"the official mcp SDK is not importable: {exc}") from None
    return found


def probe_stdio(python: str, timeout: float) -> Dict[str, Any]:
    """Start ``python -m scikitplot.mcp`` on stdio and run the exchange."""
    from mcp.client.stdio import StdioServerParameters  # noqa: PLC0415

    params = StdioServerParameters(
        command=python,
        args=["-m", "scikitplot.mcp", "--transport", "stdio", "--log-level", "WARNING"],
        env=dict(os.environ),
    )
    return asyncio.run(_exchange(params, timeout))


def _free_port() -> int:
    """Return a TCP port on 127.0.0.1 that is free now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _health(url: str, timeout: float) -> Optional[int]:
    """Return the HTTP status of ``url``, or ``None`` when nothing answers."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 - fixed local URL
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except (urllib.error.URLError, OSError):
        return None


def probe_http(python: str, timeout: float) -> Dict[str, Any]:
    """Start the Streamable HTTP server on a free local port and run the exchange."""
    port = _free_port()
    argv = [python, "-m", "scikitplot.mcp", "--transport", "streamable-http",
            "--host", "127.0.0.1", "--port", str(port), "--log-level", "WARNING"]
    server = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
        argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    try:
        health_url = f"http://127.0.0.1:{port}/healthz"
        deadline = time.monotonic() + timeout
        status = None
        while time.monotonic() < deadline and server.poll() is None:
            status = _health(health_url, _POLL * 5)
            if status is not None:
                break
            time.sleep(_POLL)
        if status is None:
            err = server.stderr.read().decode("utf-8", "replace")[-400:] if server.poll() is not None else ""
            raise ProbeUnavailable(f"the HTTP server did not answer on port {port}. {err}".strip())
        report = asyncio.run(_exchange(f"http://127.0.0.1:{port}/mcp", timeout))
        report["health_status"] = status
        if status != 200:
            report["failed"].append(f"GET /healthz answered {status}, not 200")
        return report
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        if server.stderr is not None:
            server.stderr.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="live_probe.py",
        description="Drive the MCP server over a real transport with the official SDK client.",
    )
    parser.add_argument("transport", choices=("stdio", "http"))
    parser.add_argument("--python", default=sys.executable,
                        help="interpreter that runs the server (default: this one)")
    parser.add_argument("--timeout", type=float, default=TIMEOUT,
                        help=f"seconds to wait for the server and each request (default: {TIMEOUT:g})")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; return the exit status."""
    args = _parser().parse_args(argv)
    if args.timeout <= 0:
        sys.stderr.write("live_probe.py: --timeout must be positive\n")
        return 2
    try:
        sdk = _require_sdk()
        run = probe_stdio if args.transport == "stdio" else probe_http
        report = run(args.python, args.timeout)
    except ProbeUnavailable as exc:
        sys.stderr.write(f"live_probe.py: UNAVAILABLE: {exc}\n")
        return 2
    report = {"format": FORMAT, "transport": args.transport, "sdk": sdk, **report,
              "status": "FAIL" if report["failed"] else "PASS"}
    if args.json:
        sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    else:
        sys.stdout.write(
            f"{args.transport}: {report['status']} (mcp SDK {sdk}; tools {report['tools']}; "
            f"count {report['count']}; doc_ids {report['doc_ids']})\n"
        )
        for line in report["failed"]:
            sys.stdout.write(f"  FAIL: {line}\n")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
