# scikitplot/logging/_logging.py
#
# ruff: noqa: PLC0415
# pylint: disable=import-error
# pylint: disable=unused-argument
# pylint: disable=broad-exception-caught
# pylint: disable=logging-fstring-interpolation
# pylint: disable=invalid-name
# pylint: disable=import-outside-toplevel
# pylint: disable=reimported
# pylint: disable=too-many-lines
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
:py:mod:`~.logging` (alias, :py:obj:`~.logger`) module provide unified both Python :py:mod:`logging` and :py:class:`logging.Logger` utilities.

.. dropdown:: View aliases

    **Main aliases**

    `scikitplot.logging`

    **Compat aliases**

    `scikitplot.logger`

Inspired by `"Tensorflow's logging system"
<https://github.com/tensorflow/tensorflow/blob/master/tensorflow/python/platform/tf_logging.py#L94>`_ [1]_.

This module provides advanced logging utilities for Python applications,
including support for singleton-based logging with customizable formatters,
handlers, and thread-safety.

It extends Python's standard logging library to enhance usability
and flexibility for large-scale projects.

Scikit-plots logging helpers, supports vendoring.

Module Dependencies:
- Python standard library: :py:mod:`logging`

.. seealso::
  * https://github.com/python/cpython/blob/main/Lib/logging/__init__.py

References
----------
.. [1] `Tensorflow contributors. (2025).
   "Tensorflow's logging system"
   Tensorflow. https://github.com/tensorflow/tensorflow/blob/master/tensorflow/python/platform/tf_logging.py#L94
   <https://github.com/tensorflow/tensorflow/blob/master/tensorflow/python/platform/tf_logging.py#L94>`_
"""

from __future__ import annotations

# import inspect
import datetime as dt
import json
import logging as _logging
import os
import pprint
import re as _re
import sys
import textwrap  # textwrap.dedent
import threading  # Python 2 to thread.get_ident
import time
import traceback
from collections.abc import Mapping as _Mapping

# ---- explicit re-exports (stable API) ----
from logging import (
    BASIC_FORMAT,
    CRITICAL,
    DEBUG,
    ERROR,
    FATAL,
    INFO,
    NOTSET,
    WARNING,
    Filter,
    Formatter,
    Handler,
    Logger,
    LogRecord,
    NullHandler,
    StreamHandler,
    getLevelName,
    getLogger,
)
from typing import TYPE_CHECKING, Iterable

# Runtime-safe imports for type hints (avoids runtime overhead)
if TYPE_CHECKING:
    from typing import (  # noqa: F401
        IO,
        Callable,
        Final,
        Optional,
        TypeVar,
    )

    # Define a generic callable type for decorator functions
    F = TypeVar("F", bound=Callable[..., any])

WARN = WARNING  # logging WARN deprecated

# Use datetime.UTC if available (Python 3.11+),
# else fallback to datetime.timezone.utc, time.timezone.utc
# for datetime.datetime.now(tz=UTC)
UTC = getattr(dt, "UTC", dt.timezone.utc)

# scikitplot/logging/_logging.py
# logger = __import__("logging").getLogger(__name__)
# LOGGER_NAME = __name__.rsplit(r".", 2)[0]  # for inside tests
# logger = logging.getLogger(LOGGER_NAME)

__all__ = [  # noqa: RUF022
    "BASIC_FORMAT",
    # Levels / constants
    "CRITICAL",
    "DEBUG",
    "ERROR",
    "FATAL",
    "INFO",
    "NOTSET",
    "WARN",
    "WARNING",
    # Primary objects / entry points
    "Filter",
    "Formatter",
    "Handler",
    "Logger",
    "LogRecord",
    "NullHandler",
    "StreamHandler",
    "getLevelName",
    "getLogger",
    "get_logger",  # func based
    # Compatibility + helpers
    "AlwaysStdErrHandler",
    "GoogleLogFormatter",
    "getEffectiveLevel",
    "get_verbosity",
    "setLevel",
    "set_verbosity",
    # stdlib-style wrapper functions
    "critical",
    "debug",
    "error",
    "error_log",
    "exception",
    "TaskLevelStatusMessage",
    "fatal",
    "info",
    "log",
    "log_every_n",
    "log_first_n",
    "log_if",
    "vlog",
    "warn",
    "warning",
]

######################################################################
## module level variables
######################################################################

# Don't use this directly. Use get_logger() instead.
_logger = None
# Reentrant: The same thread can acquire the lock multiple times without blocking.
# _logger_lock = threading.Lock()
_logger_lock = threading.RLock()

_level_names = {
    CRITICAL: "CRITICAL",
    FATAL: "CRITICAL",
    ERROR: "ERROR",
    WARNING: "WARNING",
    WARN: "WARNING",
    INFO: "INFO",
    DEBUG: "DEBUG",
    NOTSET: "NOTSET",
}

# Net verbosity -> level. 0 is the WARNING baseline; +v lowers, -q raises.
_LEVELS: Final = {
    -2: CRITICAL,
    -1: ERROR,
    0: WARNING,
    1: INFO,
    2: DEBUG,
}

# Environment variables (kept intentionally small and explicit).
_ENV_VERBOSE = "SKPLT_VERBOSE"
_ENV_LOGGING_LEVEL = "SKPLT_LOGGING_LEVEL"
# SKPLT_VERBOSE values that mean "off" (compared case-insensitively).
_FALSE_FLAGS = frozenset({"", "0", "false", "no", "off"})

_HANDLER_MARKER = "_skplt_internal_handler"

# Mask to convert integer thread ids to unsigned quantities for logging
# purposes
_THREAD_ID_MASK = 2 * sys.maxsize + 1

_log_prefix = None  # later set to google2_log_prefix

# Counter to keep track of number of log entries per token.
_log_counter_per_token: dict[tuple[str, int], int] = {}

# ==============================
# Colors for Pretty Logs (ANSI Escape Codes)
# ==============================
RESET = "\033[0m"  # End of Color / Reset
BOLD = "\033[1m"  # Bold Text

# Severity / Status Colors
RED = "\033[1;31m"  # ERROR / FAILURE / DANGER
GREEN = "\033[1;32m"  # SUCCESS / PASS
YELLOW = "\033[1;33m"  # WARNING / CAUTION
BLUE = "\033[1;34m"  # INFO / PROCESSING
MAGENTA = "\033[1;35m"  # HIGHLIGHT / SPECIAL
CYAN = "\033[1;36m"  # ACTION / STATUS / QUERY

# ==============================
# Add Custom Log Levels
# ==============================
# SUCCESS = 25
# HIGHLIGHT = 26
# STATUS = 27
# logging.addLevelName(SUCCESS, "SUCCESS")
# logging.addLevelName(HIGHLIGHT, "HIGHLIGHT")
# logging.addLevelName(STATUS, "STATUS")

# # ==============================
# # Logger Class with Colors
# # ==============================
# class ColorFormatter(logging.Formatter):
#     COLOR_MAP = {
#         "ERROR": RED,
#         "WARNING": YELLOW,
#         "INFO": BLUE,
#         "SUCCESS": GREEN,
#         "HIGHLIGHT": MAGENTA,
#         "STATUS": CYAN,
#         "DEBUG": CYAN
#     }

#     def format(self, record):
#         color = self.COLOR_MAP.get(record.levelname, RESET)
#         timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#         logging_level = f"{color}[{record.levelname}]{RESET}"
#         message = super().format(record)
#         return f"{timestamp} {logging_level} {message}"

# # ==============================
# # Custom Logger Wrapper
# # ==============================
# class PrettyLogger(logging.Logger):
#     def success(self, msg, *args, **kwargs):
#         if self.isEnabledFor(SUCCESS):
#             self._log(SUCCESS, msg, args, **kwargs)

#     def highlight(self, msg, *args, **kwargs):
#         if self.isEnabledFor(HIGHLIGHT):
#             self._log(HIGHLIGHT, msg, args, **kwargs)

#     def status(self, msg, *args, **kwargs):
#         if self.isEnabledFor(STATUS):
#             self._log(STATUS, msg, args, **kwargs)

# def setup_logger(name=PrettyLogger, level=logging.DEBUG):
#     logging.setLoggerClass(PrettyLogger)
#     logger = logging.getLogger(name)
#     logger.setLevel(level)

#     handler = logging.StreamHandler(sys.stdout)
#     formatter = ColorFormatter("%(message)s")
#     handler.setFormatter(formatter)

#     if not logger.handlers:
#         logger.addHandler(handler)

#     return logger

######################################################################
## logging falling back to python logging
######################################################################


def __getattr__(name: str) -> any:
    """
    Dynamic attribute resolver for this module.

    If an attribute is not found in this module, resolve it strictly from
    the standard library `logging` module.

    Parameters
    ----------
    name : str
        The attribute name being accessed.

    Returns
    -------
    Any
        The corresponding attribute from the stdlib `logging` module.

    Raises
    ------
    AttributeError
        If the attribute does not exist in stdlib `logging`.

    Notes
    -----
    - Never proxies dunder names to avoid breaking introspection tools.
    - Never returns None for missing attributes.
    - No side effects (no logging/configuration) during attribute resolution.

    Examples
    --------
    This function makes it possible to do things like:

    >>> from scikitplot.logging import DEBUG, warning
    >>> warning("This will behave like logging.warning")

    >>> hasattr(logging, "INFO")
    True  # Delegated to logging.INFO

    >>> logging.NonexistentAttribute
    AttributeError: Module 'logging' has no attribute 'NonexistentAttribute'...
    """
    # Never proxy dunder names; tooling probes these (e.g., __mro__).
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(name)

    # Strict lookup in stdlib logging only: a missing name raises
    # AttributeError and never creates or configures the shared logger.
    attr = getattr(_logging, name)

    # Cache on this module for speed + stable introspection.
    globals()[name] = attr
    return attr


def __dir__() -> Iterable[str]:
    """
    Improve `dir(scikitplot.logging)` results.

    Returns
    -------
    Iterable[str]
        Combined names from this module and stdlib logging.
    """
    return sorted(set(globals().keys()) | set(dir(_logging)))


######################################################################
## Determine default log level
######################################################################


def _is_jupyter_notebook() -> bool:  # ruff: ignore[too-many-return-statements]
    """
    Detect whether the current Python environment is a Jupyter notebook.

    This function attempts to determine whether the code is executing inside
    a Jupyter notebook. It uses a combination of lightweight heuristics
    (environment variables and loaded modules) and, as a fallback, attempts to
    inspect the IPython shell configuration.

    Returns
    -------
    bool
        True if the code is running in a Jupyter notebook environment,
        False otherwise.

    Notes
    -----
    - This detection is based on common patterns in Jupyter environments.
    - It checks for known environment variables (like 'JPY_PARENT_PID') and
      loaded modules (e.g., 'ipykernel'), which are typically present in Jupyter sessions.
    - If those checks fail and IPython is already imported, it calls
      ``IPython.get_ipython()`` and inspects the shell it returns: its class
      (``ZMQInteractiveShell``) or an ``IPKernelApp`` section in its
      configuration. IPython is never imported here, and a shell that raises
      while answering counts as no notebook.
    - This method may not distinguish between classic Jupyter, JupyterLab,
      or VSCode notebooks, but it covers most interactive notebook cases.

    Examples
    --------
    >>> isinstance(_is_jupyter_notebook(), bool)
    True
    """
    ## First, check environment clues — these are fast and commonly reliable
    if "JPY_PARENT_PID" in os.environ:
        return True  # Jupyter sets this to identify the parent notebook process
    if "ipykernel" in sys.modules:
        return True  # Jupyter notebooks always use ipykernel
    ## Fallback: try importing and inspecting the IPython shell
    # from IPython import get_ipython
    ipython = sys.modules.get("IPython")
    get_ipython = getattr(ipython, "get_ipython", None)
    if get_ipython is None:
        return False
    ## Check if the IPython shell is configured as a kernel app (notebook backend)
    try:
        shell = get_ipython()
    except Exception:  # noqa: BLE001 - a shell that cannot answer is no notebook
        return False
    if shell is None:
        return False
    if type(shell).__name__ == "ZMQInteractiveShell":
        return True
    cfg = getattr(shell, "config", None)
    return isinstance(cfg, _Mapping) and "IPKernelApp" in cfg


def _coerce_level(level: int | str) -> int:
    """
    Convert a log level from int or string to an int.

    Parameters
    ----------
    level : int or str
        Log level such as ``10`` / ``logging.DEBUG`` or ``"DEBUG"``.

    Returns
    -------
    int
        The resolved integer logging level.

    Raises
    ------
    ValueError
        If the level cannot be resolved.
    """
    if isinstance(level, int):
        return level
    if not isinstance(level, str) or not level.strip():
        raise ValueError("level must be an int or a non-empty string")

    name = level.strip().upper()
    if name.isdigit():
        return int(name)

    resolved = _logging.getLevelName(name)
    if isinstance(resolved, int):
        return resolved

    raise ValueError(f"Unknown log level: {level!r}")


def _env_verbose() -> bool:
    """Return True when ``SKPLT_VERBOSE`` is set to a value other than off."""
    raw = os.getenv(_ENV_VERBOSE)
    return raw is not None and raw.strip().lower() not in _FALSE_FLAGS


def _env_sets_level() -> bool:
    """Return True when the environment asks for a level (level or verbose)."""
    return bool(os.getenv(_ENV_LOGGING_LEVEL)) or _env_verbose()


def _is_interactive_shell() -> bool:
    """Return True in an interactive interpreter (``sys.ps1`` or ``python -i``)."""
    return bool(getattr(sys, "ps1", None)) or bool(sys.flags.interactive)


def _default_logging_level(verbose: bool = False) -> int:
    """
    Determine the default log level based on environment and verbosity.

    This function checks the SKPLT_VERBOSE environment variable to decide
    whether to enable verbose (DEBUG-level) logging. If the environment
    variable is not set, it uses the value of the verbose argument.

    Parameters
    ----------
    verbose : bool, optional
        Whether to enable verbose logging. Defaults to False. Ignored if
        SKPLT_VERBOSE is set.

    Returns
    -------
    int
        The logging level (e.g., logging.DEBUG or logging.WARNING).

    Notes
    -----
    * If ``SKPLT_LOGGING_LEVEL`` is set, it wins (e.g. ``INFO``, ``DEBUG``, ``20``).
      A value that is not a level raises ``ValueError`` naming the variable.
    * Else if ``SKPLT_VERBOSE`` is set to a true value, DEBUG is used. The
      values ``""``, ``0``, ``false``, ``no`` and ``off`` (any case) mean off.
    * Else the ``verbose`` argument controls DEBUG vs WARNING.

    :func:`get_logger` applies this policy when the environment sets either
    variable and nothing has set the logger's level yet.

    Examples
    --------
    >>> _default_logging_level()
    30  # logging.WARNING

    >>> _default_logging_level(verbose=True)
    10  # logging.DEBUG

    >>> os.environ["SKPLT_VERBOSE"] = "1"
    >>> _default_logging_level()
    10  # logging.DEBUG
    """
    raw = os.getenv(_ENV_LOGGING_LEVEL)
    if raw:
        try:
            return _coerce_level(raw)
        except ValueError:
            raise ValueError(
                f"{_ENV_LOGGING_LEVEL}={raw!r} is not a logging level; "
                "use a name such as INFO or DEBUG, or a number such as 20."
            ) from None

    if _env_verbose():
        return _logging.DEBUG

    return _logging.DEBUG if verbose else _logging.WARNING


######################################################################
## THREAD ID helper
######################################################################


def _get_thread_id(thread_id_mask: int = _THREAD_ID_MASK) -> int:
    """
    Get the ID of the current thread, masked as an unsigned integer.

    This is useful for logging and debugging where thread identifiers
    must be displayed or compared as positive integers, even if the system
    may return signed values.

    Parameters
    ----------
    thread_id_mask : int, optional
        A bitmask to apply to the thread ID to convert it to an unsigned quantity.
        Defaults to a value that ensures correct masking across platforms.

    Returns
    -------
    int
        The current thread's ID, bitmasked as an unsigned integer.

    Notes
    -----
    - This function uses threading.get_ident() to retrieve the native thread ID.
    - The default bitmask (_THREAD_ID_MASK) converts signed thread IDs to unsigned
      representations for consistent logging and storage.
    - Useful in systems where thread IDs might appear negative on certain architectures.

    Examples
    --------
    >>> _get_thread_id()
    140712536721152

    >>> _get_thread_id(0xFFFFFFFF)
    32518  # Lower 32 bits of the thread ID
    """
    # Fall back to default mask if a falsy value is passed
    mask = thread_id_mask or _THREAD_ID_MASK

    # Get the native thread ID
    thread_id = threading.get_ident()

    # Mask the ID to ensure it's treated as an unsigned integer
    return thread_id & mask


######################################################################
## _logger_find_caller, _GetFileAndLine
######################################################################


# Frames in these files are logging machinery, never a call site: the
# standard library's logging module and this module (its wrappers).
_STDLIB_LOGGING_FILE = os.path.normcase(_logging.addLevelName.__code__.co_filename)


def _is_internal_frame(frame) -> bool:
    """Return True for a frame inside logging machinery (see ``_get_caller``)."""
    filename = os.path.normcase(frame.f_code.co_filename)
    if filename in (_STDLIB_LOGGING_FILE, _THIS_FILE):
        return True
    # Frames of the import system, as the standard library also skips them.
    return "importlib" in filename and "_bootstrap" in filename


# The file the frames of this module report (the same path ``co_filename`` holds).
_THIS_FILE = os.path.normcase(_is_internal_frame.__code__.co_filename)


def _get_caller(stacklevel: int = 1):
    """
    Return ``(code, frame)`` of a call site outside the logging machinery.

    Parameters
    ----------
    stacklevel : int, default 1
        Which call site, counting only frames outside the logging machinery:
        1 is the code that called the logging function, 2 its caller, and so
        on. This is the meaning of ``stacklevel`` in :meth:`logging.Logger.log`.

    Returns
    -------
    tuple
        ``(code, frame)``, or ``(None, None)`` when the stack has no frame
        outside the logging machinery.

    Notes
    -----
    **Developer notes.** The walk mirrors the standard library's
    ``Logger.findCaller`` (Python 3.11 and later), so a direct
    ``get_logger().info(...)`` call and a call through this module's
    wrappers (:func:`info`, :func:`error_log`, ...) both resolve to the
    user's line, on every supported Python. A stack shorter than
    ``stacklevel`` resolves to its outermost frame, as in the standard
    library.
    """
    frame = sys._getframe(1)  # pylint: disable=protected-access
    remaining = max(int(stacklevel), 1)
    while remaining > 0:
        nxt = frame.f_back
        if nxt is None:
            break
        frame = nxt
        if not _is_internal_frame(frame):
            remaining -= 1
    if _is_internal_frame(frame):
        return None, None
    return frame.f_code, frame


def _logger_find_caller(stack_info: bool = False, stacklevel: int = 1):
    """
    ``findCaller`` for the shared logger: skip internal frames, honour ``stacklevel``.

    Parameters
    ----------
    stack_info : bool, default False
        If True, also return the formatted stack of the call site.
    stacklevel : int, default 1
        See :func:`_get_caller`.

    Returns
    -------
    tuple
        ``(filename, lineno, funcname, stack_info)``, as
        :meth:`logging.Logger.findCaller` returns.
    """
    code, frame = _get_caller(stacklevel)
    if code is None:
        return "(unknown file)", 0, "(unknown function)", None
    sinfo = None
    if stack_info:
        sinfo = "Stack (most recent call last):\n" + "".join(
            traceback.format_stack(frame)
        ).rstrip("\n")
    return code.co_filename, frame.f_lineno, code.co_name, sinfo


def _GetFileAndLine():  # noqa: N802
    """Return (filename, linenumber) for the stack frame."""
    code, f = _get_caller()
    if not code:
        return ("<unknown>", 0)
    return (code.co_filename, f.f_lineno)


######################################################################
## google2 log_prefix
######################################################################


def _get_default_logging_level_name() -> str:
    _level = _logging.getLogger().getEffectiveLevel()
    return _logging.getLevelName(_level)


def google2_log_prefix(level=None, timestamp=None, file_and_line=None):
    """Assemble a logline prefix using the google2 format."""
    # pylint: disable=global-variable-not-assigned
    # Remove the global statement if you're only reading
    # global _level_names  # noqa: PLW0602
    # pylint: enable=global-variable-not-assigned

    # Record current time
    now = timestamp or time.time()
    now_tuple = time.localtime(now)
    now_microsecond = int(1e6 * (now % 1.0))

    filename, line = file_and_line or _GetFileAndLine()
    basename = os.path.basename(filename)  # noqa: PTH119

    # Severity string
    severity = "I"
    level = level or _get_default_logging_level_name()
    if level in _level_names:
        severity = _level_names[level][0]

    s = "%c %04d%02d%02d %02d:%02d:%02d.%06d %5d %s:%d] " % (  # noqa: UP031
        severity,  # level letter
        now_tuple[0],  # year
        now_tuple[1],  # month
        now_tuple[2],  # day
        now_tuple[3],  # hour
        now_tuple[4],  # min
        now_tuple[5],  # sec
        now_microsecond,  # microsec
        _get_thread_id(),
        basename,
        line,
    )

    return s  # noqa: RET504


_log_prefix = google2_log_prefix

######################################################################
## LogRecordFactory alternate or combined _logger_find_caller
## https://docs.python.org/3/library/logging.html#logrecord-objects
######################################################################

# _old_factory = _logging.getLogRecordFactory()

# def record_factory(*args, **kwargs):
#     """record_factory"""
#     record = _old_factory(*args, **kwargs)
#     try:
#         # Start from frame 0 and walk up
#         co_filename, f_lineno = _GetFileAndLine()
#         if co_filename and f_lineno:
#             record.caller_filename = os.path.basename(co_filename)  # noqa: PTH119
#             record.caller_lineno = f_lineno
#         else:
#             # Fallback: use standard info if walk failed
#             record.caller_filename = os.path.basename(record.pathname)  # noqa: PTH119
#             record.caller_lineno = record.lineno
#     except Exception:
#         record.caller_filename = record.filename
#         record.caller_lineno = record.lineno
#     return record

# # Register it globally
# _logging.setLogRecordFactory(record_factory)

######################################################################
## logging Formatter
######################################################################


class GoogleLogFormatter(Formatter):
    """
    A custom logging formatter inherited from :py:class:`~logging.Formatter`.

    That formats log messages in a Google-style format::

      >>> # Google-style format
      >>> `YYYY-MM-DD HH:MM:SS.mmmmmm logger_name logging_level message`

    Parameters
    ----------
    datefmt : str, optional
        Date format for `asctime`. Default is '%Y-%m-%d %H:%M:%S'.
    default_time_format : str, optional
        Default time format. Default is '%Y-%m-%d %H:%M:%S'.
    default_msec_format : str, optional
        Default millisecond format. Default is '%s,%03d'.
    backend : {'json', 'pprint', 'text'}, optional
        Backend to use for formatting the log output. Default is None.
    use_datetime : bool, optional
        Whether to include microseconds in the timestamp using datetime. Default is True.

    Notes
    -----
    This formatter outputs logs in a structured format with the following fields if any:

    * `asctime`: The timestamp of the log entry.
    * `levelname`: The log level (e.g., DEBUG, INFO, WARNING).
    * `name`: The name of the logger.
    * `thread`: The thread ID.
    * `filename`: The name of the file generating the log entry.
    * `lineno`: The line number where the log entry was generated.
    * `message`: The log message.
    * `exc_text`: The error and the place where it happened, only for a record
      with an error, as ``logger.exception(...)`` or ``exc_info=True`` makes it.
    * `stack_info`: The call stack, only with ``stack_info=True``.

    The text form writes the last two below the message, as
    :py:class:`~logging.Formatter` does.

    See Also
    --------
    logging.Formatter :
        logging Formatter.
    """

    #: time.localtime
    converter = time.localtime

    def __init__(  # ruff: ignore[too-many-positional-arguments]
        self,
        datefmt: str = "%Y-%m-%d %H:%M:%S",
        default_time_format: str = "%Y-%m-%d %H:%M:%S",
        default_msec_format: str = "%s,%03d",
        backend: str | None = None,
        use_datetime: bool | None = True,
        use_utc: bool = True,
    ) -> None:
        """Initialize the GoogleLogFormatter with the desired Formatter."""
        # formatTime time module's strftime() function does not support microseconds
        # Need to manual extract seconds and microseconds,time.time() with microseconds
        # sec, mics  = int(now), int(1e6 * (now % 1.0)) or int(1e6 * (now - sec))
        # datetime module's strftime() function support microseconds
        # %m: Two-digit month (01-12)
        # %d: Two-digit day of the month (01-31)
        # %H: Two-digit hour in 24-hour format (00-23)
        # %M: Two-digit minutes (00-59)
        # %S: Two-digit seconds (00-59)
        # %f: Microseconds (000000-999999)
        # Format as 'MM-DD HH:MM:SS.microsecond'
        # formatted_time = datetime.datetime.now().strftime('%m-%d %H:%M:%S.%f')
        # print(formatted_time)  # e.g., "12-25 14:30:45.123456"
        # parsed_date = datetime.strptime(formatted_time, '%m-%d %H:%M:%S.%f')
        # print(parsed_date)  # e.g., "12-25 14:30:45.123456"
        # Include microseconds in the timestamp
        super().__init__()
        self.backend = (backend or "text").lower()
        self._use_utc = use_utc
        self.default_time_format = default_time_format
        # for time does not support microseconds
        self.default_msec_format = default_msec_format
        # for datetime Get the timestamp with microseconds
        self.datefmt = datefmt + (".%f" if use_datetime else "")

    def formatTime(  # noqa: N802
        self,
        record: LogRecord,
        datefmt: str | None = None,
    ) -> str:
        """
        Format time.

        https://docs.python.org/3/library/logging.html#logging.Formatter.formatTime
        """
        # ct = self.converter(record.created)
        # if datefmt:
        #     s = time.strftime(datefmt, ct)
        # else:
        #     s = time.strftime(self.default_time_format, ct)
        #     if self.default_msec_format:
        #         s = self.default_msec_format % (s, record.msecs)
        tz = UTC if self._use_utc else None
        dt_ = dt.datetime.fromtimestamp(record.created, tz=tz)
        return dt_.strftime(datefmt or self.datefmt)

    def format(self, record: LogRecord) -> str:
        """
        Format the log record into a JSON string or a pretty-printed dictionary.

        Parameters
        ----------
        record : logging.LogRecord
            The log record containing log information (message, level, etc.).

        Returns
        -------
        str
            The formatted log message (either in literal str, JSON or pretty-print format).
        """
        message = record.getMessage()
        # f"{datetime.datetime.now().strftime(self.datefmt)}: "
        asctime = self.formatTime(record)
        payload = {
            "asctime": f"{asctime}: ",
            "levelname": f"{record.levelname[:1]} ",
            "name": f"{record.name} ",
            "thread": f"{record.thread} ",
            # "pathname" : f"pathname {record.pathname}",
            "filename": f"{getattr(record, 'caller_filename', record.filename)}",
            "lineno": f":{getattr(record, 'caller_lineno', record.lineno)}",
            "funcName": f":{record.funcName}] ",
            "message": f"{message}",
        }
        details = {}
        if record.exc_info and not record.exc_text:
            # Kept on the record: a second handler does not make it again.
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            details["exc_text"] = record.exc_text
        if record.stack_info:
            details["stack_info"] = self.formatStack(record.stack_info)
        try:
            if self.backend == "pprint":
                # Pretty printing format
                return pprint.pformat({**payload, **details})
            if self.backend == "json":
                # Format JSON with custom options
                return json.dumps(
                    {**payload, **details},
                    indent=1,  # Pretty-print with 1 space
                    sort_keys=False,  # Do not sort keys
                    separators=(",", ": "),  # Maintain default spacing
                    ensure_ascii=False,
                )
        except Exception:  # noqa: BLE001
            pass
        # Fallback to a literal string format
        text = "".join(payload.values())
        for detail in details.values():
            text += detail if text.endswith("\n") else f"\n{detail}"
        return text


_FORMATTER_NAMES = frozenset({"BASIC_FORMAT", "CUSTOM_FORMAT", "GOOGLE_FORMAT"})


def _make_default_formatter(
    formatter: Formatter | str | None = "GOOGLE_FORMAT",
    time_format: str | None = None,
    use_datetime: bool | None = True,
) -> Formatter:
    """
    Create and return a default logging Formatter instance based on the provided formatter type.

    Parameters
    ----------
    formatter : str, logging.Formatter or None, default 'GOOGLE_FORMAT'
        The formatter type or instance to create. Options are:

        * 'BASIC_FORMAT': A basic formatter (default format).
        * 'CUSTOM_FORMAT': A custom formatter with detailed log fields.
        * 'GOOGLE_FORMAT': Google-style formatter.
        * An instance of `logging.Formatter`, returned as is.
        * None: same as 'GOOGLE_FORMAT'.

    time_format : str, optional
        Time format for the log's timestamp (`asctime`). Default is '%Y-%m-%d %H:%M:%S'.

    use_datetime : bool, optional
        Whether to include microseconds in the timestamp using datetime. Default is True.

    Returns
    -------
    logging.Formatter
        The Formatter instance based on the specified `formatter` type.

    Raises
    ------
    ValueError
        If ``formatter`` is neither a known name nor a ``logging.Formatter``.

    Notes
    -----
    A failure while constructing a known formatter still falls back to a
    basic formatter; an unknown name is a caller error and is refused.
    """
    if formatter is None:
        formatter = "GOOGLE_FORMAT"
    if not isinstance(formatter, Formatter) and formatter not in _FORMATTER_NAMES:
        raise ValueError(
            f"Unknown formatter {formatter!r}; use a logging.Formatter or one "
            f"of {', '.join(sorted(_FORMATTER_NAMES))}."
        )
    # Configure time format (default if none is provided)
    time_format = time_format or "%Y-%m-%d %H:%M:%S"
    try:
        if isinstance(formatter, Formatter):
            return formatter
        if formatter == "BASIC_FORMAT":
            return Formatter(
                fmt=BASIC_FORMAT,
                datefmt=None,
            )
        if formatter == "GOOGLE_FORMAT":
            return GoogleLogFormatter(datefmt=time_format, use_datetime=use_datetime)
        if formatter == "CUSTOM_FORMAT":
            # d=(
            #   '{'
            #   '"asctime": "%(asctime)s", '
            #   '"levelname": "%(levelname)s", '
            #   '"name": "%(name)s", '
            #   '"thread": "%(thread)s", '
            #   '"filename": "%(filename)s", '
            #   '"lineno": "%(lineno)d", '
            #   # '"pathname": "%(pathname)s", '
            #   '"message": "%(message)s", '
            #   '}'
            # )
            custom = (
                "%(asctime)s "
                "%(levelname)s "
                "%(name)s "
                "%(thread)s "
                "%(filename)s "
                "%(lineno)d "
                # '%(pathname)s '
                "%(message)s "
            )
            return Formatter(
                fmt=custom,
                datefmt=time_format,
            )
    except Exception:  # noqa: BLE001
        # sys.stderr.write(e)
        # Fallback to basic formatter if other formatters are not available
        return Formatter(
            fmt=BASIC_FORMAT,
            datefmt=None,
        )


######################################################################
## logging Handler
######################################################################


def _ensure_null_handler(logger_obj: Logger) -> None:
    """
    Ensure a NullHandler is present to keep library usage quiet-by-default.

    Parameters
    ----------
    logger_obj : logging.Logger
        The logger to protect.
    """
    for h in logger_obj.handlers:
        if isinstance(h, NullHandler) and getattr(h, _HANDLER_MARKER, False):
            return
    h = NullHandler()
    setattr(h, _HANDLER_MARKER, True)
    logger_obj.addHandler(h)


class AlwaysStdErrHandler(StreamHandler):  # type: ignore[type-arg]
    """
    A custom logging handler inherited from :py:class:`~logging.StreamHandler`.

    That enforces the use of a specific output stream: either standard error
    (`sys.stderr`) or standard output (`sys.stdout`).

    This handler is particularly useful for environments where log streams must
    be explicitly directed, such as Jupyter notebooks or specialized logging setups.

    Parameters
    ----------
    stream : {'stdout', 'stderr'} or IO[str], optional
        If a string is provided, selects :data:`sys.stdout` or :data:`sys.stderr`.
        If a file-like object is provided, it will be used directly.
        Default is ``'stderr'`` (or ``'stdout'`` when detected in Jupyter).

    Raises
    ------
    ValueError
        If ``stream`` is a string not in ``{'stdout', 'stderr'}``.

    See Also
    --------
    logging.StreamHandler :
        Writes logging records, appropriately formatted, to a stream.
        This class does not close the stream, as `sys.stdout` or `sys.stderr`
        may be used.
    _is_jupyter_notebook :
        Determines if the environment is a Jupyter notebook. For define `use_stderr`.

    TypeError
        If ``stream`` is not a string and has no ``write()`` method.

    Notes
    -----
    The default is stderr, or stdout in a notebook. The same rules apply when
    the stream is changed later, through ``handler.stream = ...`` or
    :meth:`~logging.StreamHandler.setStream`.
    """

    # Add a docstring to the inherited 'name' property if it doesn't already have one
    if not StreamHandler.name.__doc__:
        StreamHandler.name.__doc__ = textwrap.dedent("""
            This is the name property for StreamHandler.

            Returns
            -------
            str | None
                The current handler object name if provided, otherwise None.
        """)

    def __init__(self, stream: str | any | None = None) -> None:
        # StreamHandler.__init__ assigns ``self.stream``, which runs the
        # setter below; the setter resolves and validates the value.
        super().__init__(self._resolve(stream))

    @staticmethod
    def _resolve(stream: str | any | None) -> IO[str]:
        """Resolve ``None``, ``'stdout'``/``'stderr'`` or a writable object to a stream."""
        if stream is None:
            stream = "stdout" if _is_jupyter_notebook() else "stderr"
        if isinstance(stream, str):
            key = stream.lower().strip()
            if key == "stderr":
                return sys.stderr
            if key == "stdout":
                return sys.stdout
            raise ValueError("stream must be 'stdout', 'stderr', or a file-like object")
        if not callable(getattr(stream, "write", None)):
            raise TypeError(
                f"stream must be 'stdout', 'stderr', or a file-like object with "
                f"write(); got {type(stream).__name__}"
            )
        return stream

    @property  # type: ignore [override]
    def stream(self) -> IO[str]:
        """
        Get the current logging stream.

        Returns
        -------
        IO[str]
            The stream records are written to.
        """
        return self._stream

    @stream.setter
    def stream(self, value: str | IO[str]) -> None:
        """
        Set the stream for logging.

        Parameters
        ----------
        value : {'stdout', 'stderr'} or IO[str]
            The new stream: a name, or a file-like object with ``write()``.
            :meth:`logging.StreamHandler.setStream` assigns through here, so
            ``setStream(sys.stdout)`` switches the handler and returns the
            previous stream.

        Raises
        ------
        ValueError
            If ``value`` is a string other than ``'stdout'`` or ``'stderr'``.
        TypeError
            If ``value`` is not a string and has no ``write()`` method.
        """
        self._stream = self._resolve(value)

    # def get_name(self):
    #     """Getter for the name property."""
    #     return super().name  # Use the parent class's name property behavior.
    # def set_name(self, value):
    #     """Setter for the name property."""
    #     super(
    #         _logging.StreamHandler,
    #         self.__class__,
    #     ).name.fset(self, value)  # Set the name in the parent class.
    # ## Define the property
    # name = property(
    #     get_name,
    #     set_name,
    #     doc="This is the name property for AlwaysStdErrHandler.",
    # )


def _make_default_handler(
    handler: Handler | None = None,
    formatter: Formatter | None = None,
    _fallback_cls: type = AlwaysStdErrHandler,
) -> Handler:
    """
    Create and return a default logging Handler.

    Instance based on the provided `handler` type.

    Parameters
    ----------
    handler : Optional[logging.Handler], default=None
        The handler type or instance to create. Can be one of:

        * A custom logging handler (e.g., StreamHandler, RotatingFileHandler).
        * 'RotatingFileHandler': A rotating file handler.
        * 'RichHandler': A rich handler for formatted output.
        * None: Falls back to AlwaysStdErrHandler.

    formatter : Optional[logging.Formatter], default=None
        The formatter to use for the handler. If not provided, the default formatter is used.

    Returns
    -------
    logging.Handler
        The Handler instance that matches the specified `handler` type.

    Notes
    -----
    ``_fallback_cls`` is a private parameter used to capture a reference to
    :class:`AlwaysStdErrHandler` at function-definition time.  This ensures
    that even when the module-level name ``AlwaysStdErrHandler`` is replaced
    (e.g. by a test mock), the fallback path always uses the real class.
    Callers must never pass this argument explicitly.
    """
    # Configure formatter (default if none is provided)
    formatter = formatter or _make_default_formatter()
    try:
        if isinstance(handler, Handler):
            pass
        elif handler is None:
            handler = _fallback_cls()
        elif handler == "RotatingFileHandler":
            handler = _logging.handlers.RotatingFileHandler(
                "skplt.log",
                maxBytes=5000,
                backupCount=2,  # 5KB per file, 2 backups
            )
        elif handler == "RichHandler":
            # Use RichHandler for better console output
            from rich.console import Console  # type: ignore[reportMissingImports]
            from rich.logging import RichHandler  # type: ignore[reportMissingImports]

            handler = RichHandler(console=Console(stderr=True))
        # setFormatter is inside the try so that any failure during handler
        # construction *or* formatter attachment triggers the fallback below.
        handler.setFormatter(formatter)
    except Exception:  # noqa: BLE001
        # First fallback: construct a clean handler and attach the formatter.
        # NOTE: _fallback_cls is the real AlwaysStdErrHandler captured at
        # definition time, so this path is immune to module-level patching.
        # A nested try-except guards against the rare case where construction
        # itself raises (e.g. stream unavailable at interpreter shutdown),
        # retrying once without setFormatter as the last-resort safeguard.
        try:
            handler = _fallback_cls()
            handler.setFormatter(formatter)
        except Exception:  # noqa: BLE001
            handler = _fallback_cls()
    return handler


######################################################################
## Function to expose the initialized logging logger based on singleton logic
######################################################################


# Expose the logger to other modules.
def get_logger() -> Logger:
    """
    Return SP (scikitplot) logger instance.

    Returns
    -------
    logging.Logger
        An instance of the Python logging library Logger.

    See Also
    --------
    scikitplot.logger :
        An alias of :py:mod:`~.logging` module, providing logging functionality.
    logging.getLogger :
        Standard library function to retrieve :py:class:`logging.Logger` instance.
        For more: https://docs.python.org/3/library/logging.html

    Notes
    -----
    See Python documentation (https://docs.python.org/3/library/logging.html)
    for detailed API. Below is only a summary.

    The logger has 5 levels of logging from the most serious to the least:

    1. `CRITICAL` or `FATAL`
    2. `ERROR`
    3. `WARNING`
    4. `INFO`
    5. `DEBUG`
    6. `NOTSET`

    The logger has the following methods, based on these logging levels:

    1. `critical(msg, *args, **kwargs)` or `fatal(msg, *args, **kwargs)`
    2. `error(msg, *args, **kwargs)`
    3. `warning(msg, *args, **kwargs)` or `warn(msg, *args, **kwargs)`
    4. `info(msg, *args, **kwargs)`
    5. `debug(msg, *args, **kwargs)`

    The `msg` can contain string formatting.  An example of logging at the `ERROR`
    level
    using string formatting is:

    >>> sp.get_logger().error("The value %d is invalid.", 3)

    You can also specify the logging verbosity.  In this case, the
    WARN level log will not be emitted:

    >>> sp.get_logger().setLevel(sp.logging.WARNING)
    >>> sp.get_logger().debug(
    ...     "This is a debug."
    ... )  # This will not be shown, as level is WARNING.
    >>> sp.get_logger().info(
    ...     "This is a info."
    ... )  # This will not be shown, as level is WARNING.
    >>> sp.get_logger().warning("This is a warning.")

    The first call configures the ``"scikitplot"`` logger once:

    * Its level comes from ``SKPLT_LOGGING_LEVEL`` or ``SKPLT_VERBOSE`` (see
      ``_default_logging_level``), else INFO in an interactive shell, else it
      is left unset (WARNING through the root logger). A level already set,
      for example by the command line interface, is kept.
    * A stderr handler is added only when the logger has none, so a handler
      the command line interface installed is not doubled.
    * ``propagate`` is set to False.

    Examples
    --------
    Get the root ``logger`` from ``module attr``:

    >>> from scikitplot import logger
    >>> logger.setLevel(logger.INFO)  # default WARNING
    >>> logger.info("This is a info message from the sp logger.")

    >>> import scikitplot as sp
    >>> sp.logger.setLevel(sp.logger.INFO)  # default WARNING
    >>> sp.logger.info("This is a info message from the sp logger.")

    Get the root ``logger`` from ``func``:

    >>> import scikitplot as sp
    >>> sp.get_logger().setLevel(sp.logging.INFO)  # default WARNING
    >>> sp.get_logger().info("This is a info message from the sp logger.")
    """
    # Double-checked locking: the lock is taken only until the logger exists.
    global _logger  # noqa: PLW0603
    if _logger is not None:
        return _logger

    with _logger_lock:
        if _logger is not None:
            return _logger
        # Scoped to "scikitplot" so it does not conflict with users' loggers.
        logger = _logging.getLogger("scikitplot")
        # Report the user's call site, not this module's wrappers.
        logger.findCaller = _logger_find_caller
        # The application decides what reaches the root logger.
        logger.propagate = False
        # A level someone already set (an application, the CLI) is kept.
        if logger.level == NOTSET:
            if _env_sets_level():
                logger.setLevel(_default_logging_level())
            elif _is_interactive_shell():
                logger.setLevel(INFO)
        # Handlers someone already installed (the CLI) are kept, so records
        # are not written twice.
        if not logger.handlers:
            handler = _make_default_handler()
            setattr(handler, _HANDLER_MARKER, True)
            logger.addHandler(handler)
        _logger = logger

    _logger.debug(
        "logger initialized as %s", _logging.getLevelName(_logger.getEffectiveLevel())
    )
    return _logger


######################################################################
## Exposed logging helpers
######################################################################


def getEffectiveLevel():  # noqa: N802
    """
    Return the effective level for the scikit-plots logger.

    Returns
    -------
    int
        The effective log level.
    """
    return get_logger().getEffectiveLevel()


def get_verbosity():
    """
    Return the current verbosity level.

    Returns
    -------
    int
        The effective log level.
    """
    return get_logger().getEffectiveLevel()


def setLevel(level: int | str):  # noqa: N802
    """
    Set the logger's level.

    Parameters
    ----------
    level : int or str
        New log level.
    """
    # get_logger().setLevel(level)
    get_logger().setLevel(_coerce_level(level))


def set_verbosity(level: int | str) -> None:
    """
    Set the verbosity level.

    Parameters
    ----------
    level : int or str
        New log level.
    """
    setLevel(level)


# Compiled once at module level for efficiency.
# Word boundaries (\b) prevent partial-word matches, e.g. "secrets" does NOT
# match the keyword "secret".  re.IGNORECASE covers all case variants.
_SENSITIVE_PATTERN: _re.Pattern[str] = _re.compile(
    r"\b(?:password|secret|token|api_key|access_key|private_key)\b",
    _re.IGNORECASE,
)


def sanitize_log_message(msg: str) -> str:
    r"""
    Sanitize a log message by redacting obviously sensitive keywords.

    Parameters
    ----------
    msg : str
        The original message.

    Returns
    -------
    str
        The original message unchanged, or a fixed redaction string when a
        sensitive keyword is detected as a whole word.

    Notes
    -----
    - Keyword matching uses whole-word boundaries (``\\b``) so that words
      which merely *contain* a sensitive keyword (e.g. ``"secrets"``) are
      **not** incorrectly redacted.
    - Matching is case-insensitive (``re.IGNORECASE``), so ``PASSWORD``,
      ``Password``, and ``password`` are all detected.
    - The compiled pattern ``_SENSITIVE_PATTERN`` is built once at module
      load time to avoid per-call overhead.
    - This helper is intentionally conservative and is **not applied
      automatically**.  Install a ``logging.Filter`` for automatic use.

    Examples
    --------
    >>> sanitize_log_message("The password is abc123")
    '[REDACTED] Potentially sensitive information detected.'

    >>> sanitize_log_message("Normal log message without secrets")
    'Normal log message without secrets'

    >>> sanitize_log_message("")
    ''
    """
    if _SENSITIVE_PATTERN.search(msg):
        return "[REDACTED] Potentially sensitive information detected."
    return msg


######################################################################
## Exposed logging helper funcs
######################################################################

# --- Convenience wrappers: ensure correct call site with stacklevel=2 (Py>=3.8) ---


def critical(msg, *args, **kwargs):
    """
    Log a message at the CRITICAL log level.

    Parameters
    ----------
    msg : str
        The log message to be logged.
    args : any
        Arguments for string formatting in the message.
    kwargs : any
        Additional keyword arguments for logging.
    """
    get_logger().critical(msg, *args, **kwargs)


def fatal(msg, *args, **kwargs):
    """
    Log a message at the FATAL -> CRITICAL log level.

    Parameters
    ----------
    msg : str
        The log message to be logged.
    args : any
        Arguments for string formatting in the message.
    kwargs : any
        Additional keyword arguments for logging.
    """
    # get_logger().fatal(msg, *args, **kwargs)
    get_logger().critical(msg, *args, **kwargs)


def error(msg, *args, **kwargs):
    """
    Log a message at the ERROR log level.

    Parameters
    ----------
    msg : str
        The log message to be logged.
    args : any
        Arguments for string formatting in the message.
    kwargs : any
        Additional keyword arguments for logging.
    """
    get_logger().error(msg, *args, **kwargs)


def error_log(error_msg, *args: any, level: int | str = ERROR, **kwargs: any) -> None:
    """
    Log an error-like message at a specified level.

    Parameters
    ----------
    error_msg : str
        Message template.
    *args : Any
        Message formatting args.
    level : int or str, optional
        Log level used for the message. Default is ERROR.
    **kwargs : Any
        Passed to the underlying logger.

    Raises
    ------
    ValueError
        If ``level`` is not a logging level.

    Examples
    --------
    >>> from scikitplot.logging import error_log, WARNING
    >>> error_log("could not read %s", "data.csv", level=WARNING)  # doctest: +SKIP
    """
    get_logger().log(_coerce_level(level), error_msg, *args, **kwargs)


def exception(msg, *args, exc_info=True, **kwargs):
    """
    Log a message with severity 'ERROR' on the root logger.

    With exception information. If the logger has no handlers,
    basicConfig() is called to add a console handler
    with a pre-defined format.
    """
    error(msg, *args, exc_info=exc_info, **kwargs)


# logging.TaskLevelStatusMessage
def TaskLevelStatusMessage(msg):  # noqa: N802
    """
    Compatibility wrapper for legacy call sites.

    Parameters
    ----------
    msg : str
        Message to log.
    """
    error(msg)


def warning(msg, *args, **kwargs):
    """
    Log a message at the WARNING log level.

    Parameters
    ----------
    msg : str
        The log message to be logged.
    args : any
        Arguments for string formatting in the message.
    kwargs : any
        Additional keyword arguments for logging.
    """
    get_logger().warning(msg, *args, **kwargs)


def warn(msg, *args, **kwargs):
    """
    Log a message at the WARN -> WARNING log level.

    Parameters
    ----------
    msg : str
        The log message to be logged.
    args : any
        Arguments for string formatting in the message.
    kwargs : any
        Additional keyword arguments for logging.
    """
    get_logger().warning(msg, *args, **kwargs)


def info(msg, *args, **kwargs):
    """
    Log a message at the INFO log level.

    Parameters
    ----------
    msg : str
        The log message to be logged.
    args : any
        Arguments for string formatting in the message.
    kwargs : any
        Additional keyword arguments for logging.
    """
    get_logger().info(msg, *args, **kwargs)


def debug(msg, *args, **kwargs):
    """
    Log a message at the DEBUG log level.

    Parameters
    ----------
    msg : str
        The log message to be logged.
    args : any
        Arguments for string formatting in the message.
    kwargs : any
        Additional keyword arguments for logging.
    """
    get_logger().debug(msg, *args, **kwargs)


def log(level, msg, *args, **kwargs):
    """
    Log a message at the specified log level.

    Parameters
    ----------
    level : int
        The logging level (e.g., DEBUG, INFO, WARNING, etc.).
    msg : str
        The log message to be logged.
    args : any
        Arguments for string formatting in the message.
    kwargs : any
        Additional keyword arguments for logging.
    """
    get_logger().log(level, msg, *args, **kwargs)


# Code below is taken from pyglib/logging
def vlog(level, msg, *args, **kwargs):
    """Log a message at the specified log level."""
    get_logger().log(level, msg, *args, **kwargs)


def log_if(
    level: int | str, msg: str, condition: bool, *args: any, **kwargs: any
) -> None:
    """
    Log only if a condition is True.

    Parameters
    ----------
    level : int or str
        Logging level.
    msg : str
        Log message.
    condition : bool
        Condition that must be True to log.
    *args : Any
        Message formatting args.
    **kwargs : Any
        Passed to the underlying logger.
    """
    if condition:
        log(level, msg, *args, **kwargs)


def _GetNextLogCountPerToken(token):  # noqa: N802
    """
    Wrap for _log_counter_per_token.

    Parameters
    ----------
    token :
        The token for which to look up the count.

    Returns
    -------
    int : The number of times this function has been called with
          *token* as an argument (starting at 0)
    """
    # pylint: disable=global-variable-not-assigned
    # Remove the global statement if you're only reading
    # global _log_counter_per_token  # noqa: PLW0602
    # pylint: enable=global-variable-not-assigned
    _log_counter_per_token[token] = 1 + _log_counter_per_token.get(token, -1)
    return _log_counter_per_token[token]


def log_every_n(level: int | str, msg: str, n: int, *args: any, **kwargs: any) -> None:
    """
    Log once per *n* calls from the same call site.

    Log 'msg % args' at level 'level' once per 'n' times.

    Logs the 1st call, (N+1)st call, (2N+1)st call,  etc.
    Not threadsafe.

    Parameters
    ----------
    level : int or str
        Logging level.
    msg : str
        Message template.
    n : int
        Log period. Must be >= 1.
    *args : Any
        Message formatting args.
    **kwargs : Any
        Passed to the underlying logger.

    Raises
    ------
    ValueError
        If ``n < 1``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    count = _GetNextLogCountPerToken(_GetFileAndLine())
    # Emit on the 1st call and then every n calls thereafter.
    log_if(level, msg, not (count % n), *args, **kwargs)


def log_first_n(  # pylint: disable=invalid-name
    level: int | str,
    msg: str,
    n: int,
    *args: any,
    **kwargs: any,
) -> None:
    """
    Log only for the first *n* calls from the same call site.

    Log 'msg % args' at level 'level' only first 'n' times.

    Not threadsafe.

    Parameters
    ----------
    level : int or str
        Logging level.
    msg : str
        Message template.
    n : int
        Number of initial calls to emit. Must be >= 1.
    *args : Any
        Message formatting args.
    **kwargs : Any
        Passed to the underlying logger.

    Raises
    ------
    ValueError
        If ``n < 1``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    count = _GetNextLogCountPerToken(_GetFileAndLine())
    log_if(level, msg, (count < n), *args, **kwargs)


# logging.flush
def flush():
    """Log logging.flush."""
    raise NotImplementedError()


######################################################################
## Class (SingletonBase) like SpLogger to expose the initialized logger
######################################################################


class SpLogger:
    """
    A singleton logger class.

    That provides a shared logger instance with customizable
    name, formatter, handler, logging level, and thread-safety.

    This class implements the Singleton pattern, ensuring only a single instance of
    the logger exists throughout the application. It supports different log levels
    (e.g., DEBUG, INFO, WARNING) and thread-safe logging.

    .. important::

        If the attribute is not defined within the :py:class:`~.SpLogger` class, it will be
        dynamically fetched from the `logging` module. This is particularly useful
        for logging constants like `DEBUG`, `INFO`, `ERROR`, etc., which are often
        used in logging configurations but are not necessarily attributes of the
        logger class itself.

    .. attention::

        Be cautious when using dynamically retrieved attributes, as it may
        lead to unexpected behavior if the module's constants change.

    Parameters
    ----------
    formatter : Optional[logging.Formatter], default=None
        The formatter to use for logging.
        If None, a default customized formatter is applied.
    handler : Optional[logging.Handler], default=None
        The handler to use for logging.
        If None, a default customized handler is applied.
    *args : any, optional
        Additional positional arguments for customization.
    **kwargs : any, optional
        Additional keyword arguments for further customization.

    See Also
    --------
    get_logger :
        Function that provides a shared :py:class:`logging.Logger` instance.
    logger :
        An alias of :py:mod:`~.logging` module, providing logging functionality.
    logging.getLogger :
        Standard library function to retrieve :py:class:`logging.Logger` instance,
        for more https://docs.python.org/3/library/logging.html.
    """

    # cls attr
    ## Store singleton instances in a class-level
    _instance: _logging.logger = None  # noqa: UP037

    # Thread-safe logging lock
    _lock = _logger_lock or threading.Lock()

    # Directly or Dynamically reference the module-level variable
    # CRITICAL  = FATAL = getattr(__import__(__name__), 'CRITICAL', 50)
    # ERROR     = getattr(__import__(__name__), 'ERROR', 40)
    # WARNING   = WARN = getattr(__import__(__name__), 'WARNING', 30)
    # INFO      = getattr(__import__(__name__), 'INFO', 20)
    # DEBUG     = getattr(__import__(__name__), 'DEBUG', 10)
    # NOTSET    = NOTSET  # direct use
    def __getattr__(self, name):
        """
        Resolve the attribute name from the instance or fall back to the logging module.

        If the attribute is not found within the class, this method checks for it
        in the `logging` module (e.g., `DEBUG`, `INFO`, etc.).

        Parameters
        ----------
        name : str
            The name of the attribute to retrieve.

        Returns
        -------
        any :
            The value of the attribute `name`, either from the class or the `logging` module.

        Raises
        ------
        AttributeError :
            If the attribute is not found in the class or the `logging` module.
        """
        # First, check if the attribute is in the instance's dictionary
        if name in self.__dict__:
            return self.__dict__[name]

        # Now, dynamically import the logging module and check for the attribute
        if hasattr(__import__(__name__), name):
            return getattr(__import__(__name__), name)

        # Now, dynamically import the logging module and check for the attribute
        if hasattr(_logging, name):  # logging module explicitly
            return getattr(_logging, name)

        # If not found, raise an AttributeError
        raise AttributeError(
            f"'{self.__class__.__name__}' object has no attribute '{name}'"
        )

    # def __new__(
    #     # cls refers to the class itself, and is used in class methods (@classmethod).
    #     cls,
    #     *args: tuple[any, ...], **kwargs: dict[str, any],  # noqa: ARG004
    # ) -> _logging.logger:
    #     """
    #     Create a single instance of logging.Logger.

    #     Parameters
    #     ----------
    #     *args : tuple
    #         Optional positional arguments.

    #     **kwargs : dict
    #         Optional keyword arguments.

    #     Returns
    #     -------
    #     logging.logger
    #         Either the decorated function or the singleton instance.
    #     """
    #     # Class.method() or obj.method()
    #     # Ensure only one instance exists (singleton pattern)
    #     with cls._lock:
    #         # Create a new instance if none exists:
    #         if cls._instance is None:
    #             cls._instance = get_logger()
    #     return cls._instance


# Instantiate the class so its methods can be accessed directly via the module
# sp_logger = SpLogger()

######################################################################
##
######################################################################

# ==============================
# Usage Example
# ==============================
# if __name__ == "__main__":
#     log = setup_logger()
#     log.info("Processing started")
#     log.success("Compilation succeeded")
#     log.warning("Using deprecated API")
#     log.error("Build failed due to exception")
#     log.highlight("Entering critical deployment stage...")
#     log.status("Waiting for user input or external action")
