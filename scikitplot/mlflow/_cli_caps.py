# scikitplot/mlflow/_cli_caps.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
_cli_caps.
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

from ._errors import MlflowCliIncompatibleError

DEFAULT_MLFLOW_SERVER_FLAGS: frozenset[str] = frozenset()

#: Seconds ``python -m mlflow server --help`` may take (MLflow's import is
#: the slow part: about 2 s here; slow disks or cold caches take longer).
HELP_TIMEOUT_S: float = 120.0

__all__ = [
    "DEFAULT_MLFLOW_SERVER_FLAGS",
    "MlflowServerCliCaps",
    "ensure_flags_supported",
    "get_mlflow_server_cli_caps",
]


@dataclass(frozen=True)
class MlflowServerCliCaps:
    """
    Parsed capability set for `mlflow server` CLI flags.

    Attributes
    ----------
    flags : frozenset[str]
        Set of supported long flags (e.g., "--host", "--port").
    """

    flags: frozenset[str] = DEFAULT_MLFLOW_SERVER_FLAGS


def _run_mlflow_server_help() -> str:
    """
    Run `python -m mlflow server --help` and return stdout/stderr text.

    Returns
    -------
    str
        Captured help output.

    Raises
    ------
    MlflowCliIncompatibleError
        If the command exits non-zero: its output is an error, not the
        option list, so no option could be checked against it.
    RuntimeError
        If it returns no output, or does not finish within
        :data:`HELP_TIMEOUT_S` seconds.

    Notes
    -----
    The exit status used to be ignored, so an error (MLflow 1.x cannot run as
    ``python -m mlflow``) was parsed as help and reported as "Unsupported
    MLflow CLI option '--host'". There was no timeout either.
    """
    cmd = [sys.executable, "-m", "mlflow", "server", "--help"]
    try:
        p = subprocess.run(  # noqa: S603
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=HELP_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"`python -m mlflow server --help` did not finish within {HELP_TIMEOUT_S:g} s; "
            "MLflow's import may be hanging. Set strict_cli_compat=False in "
            "ServerConfig to skip the option check."
        ) from exc
    out = p.stdout or ""
    if p.returncode:
        last = (out.strip().splitlines() or ["(no output)"])[-1][:300]
        raise MlflowCliIncompatibleError(
            "Could not read the `mlflow server` options: `python -m mlflow server --help` "
            f"exited with status {p.returncode}: {last} "
            "(MLflow 1.x cannot run as `python -m mlflow`). Upgrade MLflow, or "
            "set strict_cli_compat=False in ServerConfig to skip the option check."
        )
    if not out.strip():
        raise RuntimeError("Failed to capture MLflow CLI help output (empty output).")
    return out


# Robust flag token matcher:
# - Finds long flags anywhere in a line, including Click formats like "-h, --host TEXT"
# - Captures "--flag" and "--flag-name" forms
_FLAG_RE = re.compile(r"(?<!\w)(--[A-Za-z0-9][A-Za-z0-9-]*)")


def _extract_long_flags(help_text: str) -> frozenset[str]:
    """
    Extract long flags from MLflow help text deterministically.

    Parameters
    ----------
    help_text : str
        Output of `mlflow server --help`.

    Returns
    -------
    frozenset[str]
        Extracted long flags.
    """
    flags: set[str] = set()
    for line in help_text.splitlines():
        for f in _FLAG_RE.findall(line):
            flags.add(f)
    return frozenset(flags)


@lru_cache(maxsize=1)
def get_mlflow_server_cli_caps() -> MlflowServerCliCaps:
    """
    Get supported `mlflow server` flags for the installed MLflow version.

    Returns
    -------
    MlflowServerCliCaps
        Capability set containing supported long flags.
    """
    text = _run_mlflow_server_help()
    flags = _extract_long_flags(text)
    return MlflowServerCliCaps(flags=flags)


def ensure_flags_supported(
    args: Sequence[str],
    *,
    supported_flags: frozenset[str],
    context: str,
) -> None:
    """
    Validate that all long-form CLI flags in `args` are supported.

    Parameters
    ----------
    args : Sequence[str]
        CLI argument list.
    supported_flags : frozenset[str]
        Set of supported long flags.
    context : str
        Context string used in error messages.

    Raises
    ------
    MlflowCliIncompatibleError
        If an unsupported flag is found.

    Notes
    -----
    Deterministic rules:
    - Any token starting with "--" is treated as a flag token.
    - If the token contains "=", only the part before "=" is the flag name.
    - Unknown flags raise immediately (fail-fast).
    """
    for tok in args:
        if not tok.startswith("--"):
            continue
        flag = tok.split("=", 1)[0]
        if flag not in supported_flags:
            raise MlflowCliIncompatibleError(
                f"Unsupported MLflow CLI option {flag!r} in {context}. "
                "Either upgrade/downgrade MLflow to a compatible version, "
                "or disable strict_cli_compat in ServerConfig."
            )
