#!/usr/bin/env python3
"""
Set up and check owner control of an AI proxy Space, step by step.

Why this exists
---------------
A new Space shows "Owner control is not configured": it has no
``PROXY_ADMIN_TOKEN`` secret, so ``/admin/*`` answers 404 and billed models
stay in standby. Fixing it takes a token of the right shape, a secret in the
Space's settings, a restart, and a check, and every step has a way to go
wrong (a short token, a pasted newline, a repository secret instead of a
Space secret, a Space that was not restarted). This tool does the parts a
script can do and says exactly what to do for the rest.

Usage
-----
::

    # 1. make a token (printed once; nothing is written to disk)
    python space_owner.py new

    # 2. paste it as the Space secret PROXY_ADMIN_TOKEN, restart the Space

    # 3. check, with the token in the environment (never on the command line)
    export PROXY_ADMIN_TOKEN='...'          # PowerShell: $env:PROXY_ADMIN_TOKEN = '...'
    python space_owner.py check                       # scikit-plots/ai
    python space_owner.py check --space you/your-space
    python space_owner.py check --url http://127.0.0.1:7860   # local dev_proxy

``check`` reads the token only from ``PROXY_ADMIN_TOKEN`` (a command-line
argument would land in the shell history and the process list), sends it
only to the Space being checked, over HTTPS (plain HTTP only to a loopback
address), and never prints it. ``--json`` prints the steps as data.

Notes
-----
**User note** -- ``check`` walks the same path the status page does:

1. the Space answers ``/health`` (it is awake and built);
2. ``/admin/paid-access`` without a token answers 401, which means owner
   control is configured (404: not configured; 429: locked after repeated
   failures, restart the Space);
3. your local token passes the server's own rule (at least 32 characters, at
   least 12 distinct);
4. ``/admin/paid-access`` with the token answers 200 and shows the window
   (401 here: the Space holds a different token, or was not restarted).

**Developer note** -- The token rule is the server's: the tool loads
``_space/_utils/_paid_access.py`` by file path at run time (standard library
only) and calls ``PaidAccessSettings.from_environ``, so the two can never
disagree. Every network call goes through one function given to
:func:`check` as ``request``, so the tests need no network.
"""

from __future__ import annotations

import argparse
import importlib.util
import ipaddress
import json
import os
import re
import secrets
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

#: The Space this repository deploys.
DEFAULT_SPACE = "scikit-plots/ai"
#: Where the Space's settings live, for the instructions.
SETTINGS_URL = "https://huggingface.co/spaces/{space}/settings"
TIMEOUT = 20
MAX_BYTES = 1024 * 1024

#: The runtime module that owns the token rule, relative to the runtime root.
PAID_ACCESS = Path("_hf_spaces_proxy", "_space", "_utils", "_paid_access.py")

_SPACE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")

#: ``request(method, url, headers) -> (status, json or None)``.
Request = Callable[[str, str, Dict[str, str]], Tuple[int, Any]]


class OwnerError(RuntimeError):
    """A usage problem the user must fix before checking."""


# ---------------------------------------------------------------------------
# The token rule (the server's)
# ---------------------------------------------------------------------------


def _runtime_root() -> Path:
    """Find the assistant runtime the way ``dev_proxy.py`` does."""
    explicit = os.environ.get("SCIKITPLOT_AI_ASSISTANT_RUNTIME", "").strip()
    if explicit:
        candidate = Path(explicit).expanduser().resolve()
        if (candidate / PAID_ACCESS).is_file():
            return candidate
        raise OwnerError("SCIKITPLOT_AI_ASSISTANT_RUNTIME does not point to the assistant runtime")
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "scikitplot" / "_externals" / "_sphinx_ext" / "_sphinx_ai_assistant"
        if (candidate / PAID_ACCESS).is_file():
            return candidate
    raise OwnerError("cannot find scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant")


def _paid_access_module() -> Any:
    """Load the runtime's ``_paid_access`` module by file path."""
    path = _runtime_root() / PAID_ACCESS
    spec = importlib.util.spec_from_file_location("_space_owner_paid_access", path)
    if spec is None or spec.loader is None:  # pragma: no cover - broken checkout
        raise OwnerError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def token_problems(token: str) -> List[str]:
    """
    Return the server's problems with *token*, as its startup log names them.

    Parameters
    ----------
    token : str
        A candidate ``PROXY_ADMIN_TOKEN``.

    Returns
    -------
    list of str
        Empty when the server accepts the token; otherwise codes such as
        ``PROXY_ADMIN_TOKEN_TOO_SHORT`` or ``PROXY_ADMIN_TOKEN_TOO_SIMPLE``.
    """
    module = _paid_access_module()
    _settings, problems = module.PaidAccessSettings.from_environ(
        {"PROXY_ADMIN_TOKEN": token, "PAID_ACCESS_MODE": "window"}
    )
    return [p for p in problems if p.startswith("PROXY_ADMIN_TOKEN") or p == "PAID_ACCESS_NO_OWNER_TOKEN"]


def new_token() -> str:
    """
    Return a fresh token the server accepts.

    Returns
    -------
    str
        43 URL-safe characters from :func:`secrets.token_urlsafe`.
    """
    while True:
        token = secrets.token_urlsafe(32)
        if not token_problems(token):
            return token


# ---------------------------------------------------------------------------
# Talking to the Space
# ---------------------------------------------------------------------------


def space_url(space: str) -> str:
    """
    Return the public address of a Space.

    Parameters
    ----------
    space : str
        ``owner/name``.

    Returns
    -------
    str
        ``https://<owner>-<name>.hf.space`` in lower case, with ``_`` and
        ``.`` written as ``-`` the way Hugging Face names Space hosts.

    Raises
    ------
    OwnerError
        If *space* is not ``owner/name``.
    """
    if not _SPACE_RE.fullmatch(space):
        raise OwnerError(f"--space must be owner/name, got {space!r}")
    host = re.sub(r"[_./]", "-", space.lower())
    return f"https://{host}.hf.space"


def check_base_url(url: str) -> str:
    """
    Validate a base address the token may be sent to.

    Parameters
    ----------
    url : str
        ``https://host[:port]``, or ``http://`` for a loopback address.

    Returns
    -------
    str
        The address without a trailing slash.

    Raises
    ------
    OwnerError
        For any other scheme, a path, user info, or plain HTTP to a
        non-loopback host.
    """
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    if parts.scheme not in {"https", "http"} or not host:
        raise OwnerError(f"--url must be an http(s) address, got {url!r}")
    if parts.username or parts.password or parts.query or parts.fragment or parts.path not in {"", "/"}:
        raise OwnerError("--url must be the Space's base address, nothing after the host")
    if parts.scheme == "http":
        try:
            loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            raise OwnerError("the token is sent over HTTPS only (plain HTTP only to localhost)")
    return f"{parts.scheme}://{parts.netloc}"


def http_request(method: str, url: str, headers: Dict[str, str]) -> Tuple[int, Any]:
    """
    Send one request and return ``(status, json or None)``.

    Parameters
    ----------
    method, url : str
        The request.
    headers : dict
        Request headers.

    Returns
    -------
    tuple of (int, object)
        The status code (0 when the Space cannot be reached) and the decoded
        JSON body, or None.
    """
    request = urllib.request.Request(url, method=method, headers={"Accept": "application/json", **headers})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as reply:  # noqa: S310
            status, raw = reply.status, reply.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read(MAX_BYTES + 1)
    except (urllib.error.URLError, OSError):
        return 0, None
    try:
        return status, json.loads(raw[:MAX_BYTES].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return status, None


def _step(name: str, ok: bool, said: str, fix: str = "") -> Dict[str, Any]:
    return {"step": name, "ok": ok, "said": said, "fix": fix}


def check(
    base: str,
    token: Optional[str],
    request: Request,
    settings_url: str,
) -> List[Dict[str, Any]]:
    """
    Walk the owner-control checks, stopping at the first one to fix.

    Parameters
    ----------
    base : str
        The Space's base address.
    token : str or None
        The local ``PROXY_ADMIN_TOKEN``, or None when it is not set.
    request : callable
        ``request(method, url, headers) -> (status, json or None)``.
    settings_url : str
        Where the user adds secrets, for the instructions.

    Returns
    -------
    list of dict
        One ``{"step", "ok", "said", "fix"}`` per check run; the last has
        ``ok`` false when something must be fixed.
    """
    steps: List[Dict[str, Any]] = []
    status, _ = request("GET", f"{base}/health", {})
    if status != 200:  # noqa: PLR2004
        said = "no answer" if status == 0 else f"HTTP {status}"
        steps.append(_step("Space answers /health", False, said,
                           "The Space is asleep, building or stopped. Open it in a browser, wait "
                           "until it shows Running, and check again."))
        return steps
    steps.append(_step("Space answers /health", True, "HTTP 200"))

    status, _ = request("GET", f"{base}/admin/paid-access", {})
    if status == 404:  # noqa: PLR2004
        steps.append(_step("Owner control is configured", False, "HTTP 404 (not configured)",
                           f"Add the Space secret PROXY_ADMIN_TOKEN at {settings_url} "
                           "(Variables and secrets > New secret), then restart the Space "
                           "(Settings > Factory rebuild or Restart). Make one with: "
                           "python space_owner.py new"))
        return steps
    if status == 429:  # noqa: PLR2004
        steps.append(_step("Owner control is configured", False, "HTTP 429 (locked or rate-limited)",
                           "Too many owner requests or failed tokens. Restart the Space from its "
                           "settings (only you can), then check once."))
        return steps
    if status != 401:  # noqa: PLR2004
        steps.append(_step("Owner control is configured", False, f"HTTP {status} (unexpected)",
                           "This address may not be an AI proxy, or it is an old version. Check "
                           "--space/--url, and that GET / shows the proxy's status page."))
        return steps
    steps.append(_step("Owner control is configured", True, "HTTP 401 without a token"))

    if not token:
        steps.append(_step("Your token is set locally", False, "PROXY_ADMIN_TOKEN is not set",
                           "Put the same token in your shell, then check again: "
                           "export PROXY_ADMIN_TOKEN='...'   (PowerShell: "
                           "$env:PROXY_ADMIN_TOKEN = '...'). Lost it? Make a new one, replace the "
                           "Space secret and restart."))
        return steps
    problems = token_problems(token)
    if problems:
        steps.append(_step("Your token has the right shape", False, ", ".join(problems),
                           "The server ignores a token shorter than 32 characters or with fewer "
                           "than 12 distinct ones. Make one with: python space_owner.py new"))
        return steps
    steps.append(_step("Your token has the right shape", True, f"{len(token)} characters"))

    status, body = request("GET", f"{base}/admin/paid-access", {"Authorization": f"Bearer {token}"})
    if status == 200 and isinstance(body, dict):  # noqa: PLR2004
        said = f"mode {body.get('mode', '?')}, state {body.get('state', '?')}"
        if body.get("remaining_seconds"):
            said += f", {int(body['remaining_seconds']) // 60} min left"
        steps.append(_step("The Space accepts your token", True, said))
        return steps
    if status == 401:  # noqa: PLR2004
        fix = ("The Space holds a different token. Paste this one again as PROXY_ADMIN_TOKEN "
               "(no quotes, no spaces or newline), restart the Space, and check again.")
    elif status == 429:  # noqa: PLR2004
        fix = "Owner control locked after failed tries. Restart the Space, then check once."
    else:
        fix = "Unexpected answer; open the Space's logs."
    steps.append(_step("The Space accepts your token", False, f"HTTP {status}", fix))
    return steps


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _print_steps(steps: List[Dict[str, Any]]) -> None:
    for item in steps:
        mark = "[ok] " if item["ok"] else "[fix]"
        print(f"{mark} {item['step']}: {item['said']}")
        if item["fix"]:
            print(f"      -> {item['fix']}")
    if steps and steps[-1]["ok"]:
        print("Owner control works. Open or close billed access from the Space's status page "
              "(Owner), or with: curl -X POST <space>/admin/paid-access "
              "-H \"Authorization: Bearer $PROXY_ADMIN_TOKEN\" -H \"Content-Type: application/json\" -d '{\"minutes\": 30}'")


def main(argv: Optional[Sequence[str]] = None, request: Optional[Request] = None,
         environ: Optional[Dict[str, str]] = None) -> int:
    """
    Run ``new`` or ``check``.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; defaults to ``sys.argv[1:]``.
    request : callable, optional
        Network function for ``check``; defaults to :func:`http_request`.
    environ : dict, optional
        Environment; defaults to ``os.environ``.

    Returns
    -------
    int
        0 when everything works (or a token was made), 1 when a step needs
        fixing, 2 on a usage error.
    """
    parser = argparse.ArgumentParser(
        prog="space_owner", description="Set up and check owner control of an AI proxy Space."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    new = sub.add_parser("new", help="make a PROXY_ADMIN_TOKEN (printed once)")
    new.add_argument("--space", default=DEFAULT_SPACE, help="owner/name, for the instructions")
    chk = sub.add_parser("check", help="check owner control on a Space")
    where = chk.add_mutually_exclusive_group()
    where.add_argument("--space", default=DEFAULT_SPACE, help=f"owner/name (default {DEFAULT_SPACE})")
    where.add_argument("--url", help="base address instead of --space (e.g. a local dev_proxy)")
    chk.add_argument("--json", action="store_true", help="print the steps as JSON")
    args = parser.parse_args(argv)
    env = os.environ if environ is None else environ

    try:
        if args.command == "new":
            settings = SETTINGS_URL.format(space=args.space)
            token = new_token()
            sys.stderr.write(
                "Your new owner token is on the next line. It is shown once and saved nowhere.\n"
                f"  1. Open {settings} > Variables and secrets > New secret.\n"
                "  2. Name: PROXY_ADMIN_TOKEN   Value: the token (no quotes, no spaces).\n"
                "     A *secret*, not a variable: variables are public.\n"
                "  3. Restart the Space (Settings > Restart), wait until it is Running.\n"
                "  4. Keep the token in a password manager. Never paste it into a chat,\n"
                "     an issue, a file in a repository, or a command line.\n"
                "  5. Check: export PROXY_ADMIN_TOKEN='...' && python space_owner.py check\n\n"
            )
            sys.stdout.write(token + "\n")
            return 0
        base = check_base_url(args.url) if args.url else space_url(args.space)
        settings = SETTINGS_URL.format(space=args.space if not args.url else "<owner>/<space>")
        token = (env.get("PROXY_ADMIN_TOKEN") or "").strip() or None
        steps = check(base, token, request or http_request, settings)
    except OwnerError as exc:
        sys.stderr.write(f"space_owner: {exc}\n")
        return 2
    if args.json:
        print(json.dumps({"space": base, "steps": steps}, indent=2))
    else:
        print(f"Checking owner control on {base}")
        _print_steps(steps)
    return 0 if steps and steps[-1]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
