#!/usr/bin/env python3
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Probe that the active MLflow security policy is enforced at runtime entrypoints.

Runs ``scikitplot.mlflow.session()`` and ``spawn_server()`` against a table of
hostile and benign configurations under ``DEFAULT_SECURITY_POLICY`` and
reports, for each case, whether the call was rejected by the policy or got
past it.  No MLflow installation, network or subprocess is needed: the first
step after the policy (importing MLflow, or the port check for
``spawn_server``) is replaced by a sentinel that stops the call.

Parameters
----------
--root : path, optional
    Directory that contains an importable ``scikitplot`` (a built checkout or
    a stand-in from ``tools/maint_tools/submodule_check.py standin``).
    Defaults to the current ``sys.path``.
--json : flag
    Print the report as JSON instead of text lines.
--live : flag
    Also run against a real MLflow install: one benign managed session
    (real ``mlflow server`` on a free loopback port, SQLite store in a
    temporary folder, one logged parameter, teardown) and one hostile
    managed session (``dev=True``) that must be rejected without spawning.

Notes
-----
User note: exit status is 0 only when every hostile case is rejected with
``SecurityPolicyViolationError`` before any side effect, the environment is
unchanged afterwards, and every benign case gets past the policy.

Developer note: ``scikitplot`` is imported inside :func:`run_probe`, never at
module import time, so the case table and :func:`verdict` stay testable
without a build.  Add a case by appending to :data:`CASES`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any

logger = logging.getLogger("probe_security")

#: (case id, entrypoint, session kwargs, server kwargs, expect)
#: ``expect`` is ``"reject"`` (policy must raise) or ``"pass"``.
CASES: tuple[tuple[str, str, dict, dict, str], ...] = (
    ("metadata-tracking-uri", "session",
     {"tracking_uri": "http://169.254.169.254:5000"}, {}, "reject"),
    ("traversal-env-file", "session",
     {"tracking_uri": "http://127.0.0.1:5000", "env_file": "../../etc/x.env"},
     {}, "reject"),
    # Another thread holds security_policy(None) open while this thread's
    # strict block calls session(): the strict policy must still apply.
    ("overlapping-relaxed-block", "session-overlap",
     {"tracking_uri": "http://169.254.169.254:5000"}, {}, "reject"),
    ("ld-preload-extra-env", "session",
     {"tracking_uri": "http://127.0.0.1:5000",
      "extra_env": {"LD_PRELOAD": "/tmp/x.so"}}, {}, "reject"),
    ("ld-preload-in-env-file", "session-envfile",
     {"tracking_uri": "http://127.0.0.1:5000"}, {}, "reject"),
    ("env-resolved-metadata-uri", "session-env",
     {}, {}, "reject"),
    ("server-dev-mode", "session-server",
     {}, {"dev": True}, "reject"),
    ("server-disable-middleware", "spawn_server",
     {}, {"disable_security_middleware": True}, "reject"),
    ("server-cors-wildcard", "spawn_server",
     {}, {"cors_allowed_origins": "*"}, "reject"),
    ("server-shell-meta-arg", "spawn_server",
     {}, {"extra_args": ["--x=1;rm -rf /"]}, "reject"),
    ("benign-loopback-session", "session",
     {"tracking_uri": "http://127.0.0.1:5000"}, {}, "pass"),
    ("benign-server", "spawn_server", {}, {}, "pass"),
)

_ENV_URI = "http://169.254.169.254:5000"


class _Reached(Exception):
    """Raised by the sentinel that stands for the first post-policy step."""


def verdict(expect: str, outcome: str, env_unchanged: bool) -> str:
    """
    Classify one case.

    Parameters
    ----------
    expect : {"reject", "pass"}
        Expected policy decision.
    outcome : {"rejected", "reached", "error"}
        What the call did.
    env_unchanged : bool
        Whether ``os.environ`` matched its value before the call.

    Returns
    -------
    str
        ``"GREEN"`` when the outcome matches and the environment is unchanged,
        otherwise ``"RED"``.

    Raises
    ------
    ValueError
        If *expect* or *outcome* is not a known value.
    """
    if expect not in {"reject", "pass"}:
        raise ValueError(f"unknown expect {expect!r}")
    if outcome not in {"rejected", "reached", "error"}:
        raise ValueError(f"unknown outcome {outcome!r}")
    want = "rejected" if expect == "reject" else "reached"
    return "GREEN" if outcome == want and env_unchanged else "RED"


def run_probe() -> list[dict[str, Any]]:
    """
    Run every case in :data:`CASES` under ``DEFAULT_SECURITY_POLICY``.

    Returns
    -------
    list of dict
        One record per case with ``id``, ``expect``, ``outcome``,
        ``env_unchanged``, ``detail`` and ``verdict``.
    """
    from scikitplot.mlflow import _server, _session  # noqa: PLC0415
    from scikitplot.mlflow._config import ServerConfig, SessionConfig  # noqa: PLC0415
    from scikitplot.mlflow._errors import SecurityPolicyViolationError  # noqa: PLC0415
    from scikitplot.mlflow._security import (  # noqa: PLC0415
        DEFAULT_SECURITY_POLICY,
        security_policy,
    )

    def _stop(*_a: Any, **_k: Any) -> Any:
        raise _Reached("passed the policy")

    saved = (_session.import_mlflow, _server._is_port_free)
    _session.import_mlflow = _stop
    _server._is_port_free = _stop
    records = []
    try:
        for cid, entry, sess_kw, srv_kw, expect in CASES:
            env_before = dict(os.environ)
            if entry == "session-env":
                os.environ["MLFLOW_TRACKING_URI"] = _ENV_URI
                env_before = dict(os.environ)
            tmpdir = None
            if entry == "session-envfile":
                import tempfile  # noqa: PLC0415

                tmpdir = tempfile.mkdtemp(prefix="probe-envfile-")
                env_path = os.path.join(tmpdir, "hostile.env")
                with open(env_path, "w", encoding="utf-8") as fh:
                    fh.write("LD_PRELOAD=/tmp/x.so\n")
                sess_kw = dict(sess_kw, env_file=env_path)
            srv = ServerConfig(
                host="127.0.0.1", port=5000, strict_cli_compat=False, **srv_kw
            )
            other = _OpenBlock(security_policy) if entry == "session-overlap" else None
            try:
                with security_policy(DEFAULT_SECURITY_POLICY):
                    if other is not None:
                        other.open()
                    if entry == "spawn_server":
                        _server.spawn_server(srv)
                    else:
                        start = entry == "session-server"
                        with _session.session(
                            config=SessionConfig(**sess_kw),
                            server=srv,
                            start_server=start,
                        ):
                            pass
                outcome, detail = "error", "returned without reaching the sentinel"
            except SecurityPolicyViolationError as e:
                outcome, detail = "rejected", str(e).splitlines()[0][:160]
            except _Reached:
                outcome, detail = "reached", "got past the policy"
            except Exception as e:  # noqa: BLE001 - reported, not hidden
                outcome, detail = "error", f"{type(e).__name__}: {e}"[:160]
            finally:
                if other is not None:
                    other.close()
            env_unchanged = dict(os.environ) == env_before
            if tmpdir is not None:
                import shutil  # noqa: PLC0415

                shutil.rmtree(tmpdir, ignore_errors=True)
            if entry == "session-env":
                os.environ.pop("MLFLOW_TRACKING_URI", None)
            records.append(
                {
                    "id": cid,
                    "entrypoint": entry,
                    "expect": expect,
                    "outcome": outcome,
                    "env_unchanged": env_unchanged,
                    "detail": detail,
                    "verdict": verdict(expect, outcome, env_unchanged),
                }
            )
    finally:
        _session.import_mlflow, _server._is_port_free = saved
    return records


class _OpenBlock:
    """
    Hold ``security_policy(None)`` open in another thread.

    ``open()`` returns once the other thread is inside its block; ``close()``
    lets it exit and joins it. Events order the two threads, so the case does
    not depend on scheduling.
    """

    def __init__(self, security_policy: Any) -> None:
        import threading  # noqa: PLC0415

        self._entered = threading.Event()
        self._release = threading.Event()

        def hold() -> None:
            with security_policy(None):
                self._entered.set()
                self._release.wait(30)

        self._thread = threading.Thread(target=hold, daemon=True)

    def open(self) -> None:
        self._thread.start()
        if not self._entered.wait(30):
            raise RuntimeError("the other thread did not open its block")

    def close(self) -> None:
        self._release.set()
        self._thread.join(30)


def run_live() -> list[dict[str, Any]]:
    """
    Run the managed-server cases against a real MLflow install.

    Returns
    -------
    list of dict
        Records shaped like :func:`run_probe` output.

    Raises
    ------
    ImportError
        If MLflow is not installed.

    Notes
    -----
    Developer note: the hostile case patches nothing; it counts live
    ``mlflow server`` children of this process before and after the call to
    show that no process was spawned.
    """
    import socket  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    from scikitplot.mlflow import _server  # noqa: PLC0415
    from scikitplot.mlflow._config import ServerConfig, SessionConfig  # noqa: PLC0415
    from scikitplot.mlflow._errors import SecurityPolicyViolationError  # noqa: PLC0415
    from scikitplot.mlflow._security import (  # noqa: PLC0415
        DEFAULT_SECURITY_POLICY,
        security_policy,
    )
    from scikitplot.mlflow._session import session  # noqa: PLC0415

    spawned: list[Any] = []
    real_spawn = _server.spawn_server

    def _counting_spawn(cfg: Any) -> Any:
        spawned.append(cfg)
        return real_spawn(cfg)

    import scikitplot.mlflow._session as _sess  # noqa: PLC0415

    _sess.spawn_server = _counting_spawn
    records = []
    try:
        with tempfile.TemporaryDirectory(prefix="probe-mlflow-") as tmp:
            for cid, dev, expect in (
                ("live-benign-managed-session", False, "pass"),
                ("live-dev-mode-managed-session", True, "reject"),
            ):
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                srv = ServerConfig(
                    host="127.0.0.1",
                    port=port,
                    dev=dev,
                    backend_store_uri=f"sqlite:///{tmp}/{cid}.sqlite",
                    default_artifact_root=f"{tmp}/{cid}-artifacts",
                )
                env_before = dict(os.environ)
                n_before = len(spawned)
                try:
                    with security_policy(DEFAULT_SECURITY_POLICY):
                        with session(
                            config=SessionConfig(
                                experiment_name="probe", startup_timeout_s=120.0
                            ),
                            server=srv,
                            start_server=True,
                        ) as h:
                            with h.start_run() as run:
                                h.log_param("probe", cid)
                            got = h.client.get_run(run.info.run_id).data.params
                    ok = got.get("probe") == cid
                    outcome = "reached" if ok else "error"
                    detail = f"server ran, param round-trip={'ok' if ok else got}"
                except SecurityPolicyViolationError as e:
                    outcome, detail = "rejected", str(e).splitlines()[0][:160]
                except Exception as e:  # noqa: BLE001 - reported, not hidden
                    outcome, detail = "error", f"{type(e).__name__}: {e}"[:160]
                detail += f"; servers spawned={len(spawned) - n_before}"
                if expect == "reject" and len(spawned) != n_before:
                    outcome = "error"
                env_unchanged = dict(os.environ) == env_before
                records.append(
                    {
                        "id": cid,
                        "entrypoint": "session-server(live)",
                        "expect": expect,
                        "outcome": outcome,
                        "env_unchanged": env_unchanged,
                        "detail": detail,
                        "verdict": verdict(expect, outcome, env_unchanged),
                    }
                )
    finally:
        _sess.spawn_server = real_spawn
    return records


def main(argv: list[str] | None = None) -> int:
    """
    Command-line entry point.

    Parameters
    ----------
    argv : list of str or None, default=None
        Arguments; ``None`` uses ``sys.argv[1:]``.

    Returns
    -------
    int
        0 when every case is GREEN, otherwise 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--root", default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    if args.root:
        sys.path.insert(0, os.path.abspath(args.root))
    records = run_probe()
    if args.live:
        records += run_live()
    ok = all(r["verdict"] == "GREEN" for r in records)
    if args.json:
        logger.info(json.dumps({"ok": ok, "cases": records}, indent=2, sort_keys=True))
    else:
        logger.info("active_policy=DEFAULT_SECURITY_POLICY")
        for r in records:
            logger.info(
                "%s %-26s expect=%-6s outcome=%-8s env_unchanged=%s | %s",
                r["verdict"], r["id"], r["expect"], r["outcome"],
                r["env_unchanged"], r["detail"],
            )
        logger.info("verdict=%s", "GREEN" if ok else "RED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
