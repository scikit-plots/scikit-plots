# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
The result a release gate prints: one canonical JSON document on stdout.

A gate verifies a release directory and returns what it verified (digests,
sequence numbers, the chain head it reached). An operator keeps that result,
compares it with the next run, or pipes it to the next gate, so the command
line prints it, and only it, on standard output; progress and errors go to
the log on standard error.
"""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import TextIO

__all__ = ["write_result"]


def write_result(
    result: Any,
    *,
    fail: Callable[[str], None],
    code: str,
    stream: TextIO | None = None,
) -> None:
    r"""
    Write a gate's result as one line of canonical JSON.

    Parameters
    ----------
    result : object
        What the gate verified, usually a ``dict``.
    fail : callable
        The gate's ``_fail``; called with an error code, it must raise.
    code : str
        Error-code prefix of the gate, for example ``"ARCHIVE_ANCHOR"``.
    stream : file-like, default None
        Where to write; ``None`` means :data:`sys.stdout`.

    Raises
    ------
    Exception
        Whatever *fail* raises, with ``code + "_RESULT_NOT_JSON"``, when
        *result* holds a value JSON cannot represent (an object, a set, NaN
        or infinity). Nothing is written then.

    Notes
    -----
    **User notes.** Standard output is a contract: exactly one line, keys
    sorted, no spaces, ASCII only, so two runs that verified the same
    release print the same bytes (``diff`` them, or hash them). Read it
    with ``python -m json.tool`` or ``jq``.

    **Developer notes.** The document is serialised before anything is
    written, so a result that cannot be represented never leaves half a
    line on standard output; the gate fails closed through its own error
    type. The stream is flushed so a pipe sees the result before the
    process exits.

    Examples
    --------
    >>> import io
    >>> out = io.StringIO()
    >>> write_result({"b": 1, "a": [True, None]}, fail=None, code="X", stream=out)
    >>> out.getvalue()
    '{"a":[true,null],"b":1}\n'
    """
    try:
        text = json.dumps(
            result,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        fail(f"{code}_RESULT_NOT_JSON")
        raise  # ``fail`` must raise; never write a partial result
    target = sys.stdout if stream is None else stream
    target.write(text + "\n")
    target.flush()
