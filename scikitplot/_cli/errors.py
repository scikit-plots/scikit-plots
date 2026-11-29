# scikitplot/_cli/errors.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""CLI error taxonomy.

Every recoverable CLI failure is one of these, each carrying a stable exit code
and an actionable message. Raw tracebacks are shown only in debug mode. This
lets command/alias resolution distinguish *not found* from *import failed* from
*capability missing* instead of swallowing everything (see FINDINGS CLI-FE-004).
"""

from __future__ import annotations

import sys
from typing import TextIO

from . import exit_codes


class CliError(Exception):
    """Base class for actionable CLI errors.

    Parameters
    ----------
    message : str
        Human-readable, actionable description.
    exit_code : int, optional
        Process exit code; defaults to :data:`exit_codes.ERROR`.
    hint : str, optional
        Optional next-step suggestion shown on a separate line.
    """

    exit_code: int = exit_codes.ERROR

    def __init__(
        self, message: str, *, exit_code: int | None = None, hint: str | None = None
    ) -> None:
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code
        self.hint = hint


class UsageError(CliError):
    """Invalid arguments or unknown command."""

    exit_code = exit_codes.USAGE


class CommandNotFoundError(UsageError):
    """The requested command (or alias) does not exist."""

    def __init__(self, name: str) -> None:
        super().__init__(
            f"Unknown command {name!r}.",
            hint="Run `scikitplot --help` to list available commands.",
        )


class HandlerLoadError(CliError):
    """A known command failed to import or did not resolve to a callable."""

    exit_code = exit_codes.SOFTWARE


class CapabilityMissingError(CliError):
    """An optional dependency or platform capability is unavailable."""

    exit_code = exit_codes.UNAVAILABLE

    def __init__(self, capability: str, *, install_hint: str | None = None) -> None:
        super().__init__(
            f"Required capability {capability!r} is not available.",
            hint=install_hint or "Run `scikitplot doctor` for details.",
        )


def report(exc: CliError, stream: TextIO | None = None) -> int:
    """Write ``exc`` for a person and return its exit code.

    Parameters
    ----------
    exc : CliError
        The error to report.
    stream : file-like or None, default None
        Where to write; ``None`` is :data:`sys.stderr` at call time, so a
        test that replaces ``sys.stderr`` sees the text.

    Returns
    -------
    int
        ``exc.exit_code``.

    Notes
    -----
    **User notes.** The message is ``Error: ...`` and, when the error has
    one, a ``Hint: ...`` line, both on standard error. Standard output stays
    empty, so a structured format piped to another program never receives
    half a document.

    **Developer notes.** The one place this text is produced. Both
    frontends' ``run`` and :func:`scikitplot._cli.app.main` call it, so the
    two frontends return the same code and print the same text for the same
    failure.
    """
    out = sys.stderr if stream is None else stream
    out.write(f"Error: {exc}\n")
    if exc.hint:
        out.write(f"Hint: {exc.hint}\n")
    return exc.exit_code


__all__ = [
    "CapabilityMissingError",
    "CliError",
    "CommandNotFoundError",
    "HandlerLoadError",
    "UsageError",
    "report",
]
