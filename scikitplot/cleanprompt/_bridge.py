"""
Put a guard in front of any model you run as a command.

Local models (``ollama run llama3``), vendor command-line clients, and
agent CLIs all read a prompt on standard input and write an answer on
standard output. :func:`run_command` guards that pipe: the command receives the
encoded prompt, and its answer is decoded as it streams back.

Notes
-----
**User notes.** From the shell::

    python -m scikitplot.cleanprompt ask --via "ollama run llama3" --in notes.txt
    python -m scikitplot.cleanprompt ask --via "llm -m gpt-4o" "Draft a reply to ann@example.com"

The command sees placeholders; you see the real values. The values are held
in memory for the length of the call and are never written to disk.

**Developer notes — what this does not do, deliberately.**

*No shell.* The command is split with :func:`shlex.split` and run with
``shell=False``, so nothing in a prompt or a flag is interpreted by a shell,
and a model's output is never executed.

*No network.* The command is the user's; whatever it connects to is its own
business. This module only moves bytes through pipes.

*No deadlock.* The prompt is written and the command's standard error is
drained on their own threads while standard output is read, so a command that
writes before it has read everything, or writes a lot of diagnostics, cannot
stall the pipe.

See Also
--------
scikitplot.cleanprompt._guard.Guard : The gate this runs through.
"""

from __future__ import annotations

import codecs
import contextlib
import os
import shlex
import subprocess
import threading
from typing import IO, TYPE_CHECKING

from ._exceptions import CleanPromptError
from ._logging import audit

if TYPE_CHECKING:
    from ._guard import Guard

__all__ = [
    "run_command",
    "split_command",
]

_CHUNK = 4096


#: Whether commands are split by the Windows rules. A module constant so that
#: a test takes either branch of :func:`split_command` on any platform.
_ON_WINDOWS: bool = os.name == "nt"


def _split(command: str, *, windows: bool) -> list[str]:
    r"""
    Split a command line into arguments by one platform's rules.

    Parameters
    ----------
    command : str
        The command line.
    windows : bool
        ``True`` for the Windows rules, ``False`` for the POSIX ones.

    Returns
    -------
    list of str
        The argument vector; empty for a blank command.

    Raises
    ------
    ValueError
        If a quote is not closed.

    Notes
    -----
    **User.** Quoting is the same on both platforms: either kind of quote
    groups words, anywhere in an argument, and the quotes are removed. The
    one difference is the backslash. On POSIX it escapes the next character;
    on Windows it is a path separator and is kept as written, so a double
    quote cannot be escaped inside double quotes there (put the argument in
    single quotes instead).

    **Developer.** POSIX rules are :func:`shlex.split` as it is. On Windows
    this used to be ``shlex.split(command, posix=False)``, chosen to keep
    backslashes. That mode also keeps the quotes around a quoted argument
    (``-m 'gpt 4o'`` reached the program as ``'gpt 4o'`` *with* the quotes)
    and ends a word at a quote inside it (``--opt="a b"`` became two
    arguments), so every model command with a quoted argument was passed
    wrongly on Windows. The Windows rules are now the POSIX lexer with no
    escape character: one quoting grammar, one difference.

    Examples
    --------
    >>> _split("llm -m 'gpt 4o'", windows=False)
    ['llm', '-m', 'gpt 4o']
    >>> _split("llm -m 'gpt 4o'", windows=True)
    ['llm', '-m', 'gpt 4o']
    >>> _split(r'C:\tools\llm.exe --opt="a b"', windows=True)
    ['C:\\tools\\llm.exe', '--opt=a b']
    """
    if not windows:
        return shlex.split(command)
    lexer = shlex.shlex(command, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    lexer.escape = ""
    return list(lexer)


def split_command(command: str) -> list[str]:
    """
    Split a command line into arguments, without a shell.

    Parameters
    ----------
    command : str
        For example ``'ollama run llama3'``.

    Returns
    -------
    list of str
        The argument vector.

    Raises
    ------
    CleanPromptError
        If the command is empty or cannot be split (an unclosed quote).

    Notes
    -----
    **User.** Quote an argument that contains spaces, with either kind of
    quote, on every platform: ``llm -m "gpt 4o"``. On Windows a backslash is
    a path separator and is kept as written.

    Examples
    --------
    >>> split_command('llm -m "gpt 4o"')
    ['llm', '-m', 'gpt 4o']
    """
    try:
        argv = _split(command, windows=_ON_WINDOWS)
    except ValueError as exc:
        msg = f"could not read the command {command!r}: {exc}"
        raise CleanPromptError(msg) from exc
    if not argv:
        msg = "the model command is empty"
        raise CleanPromptError(msg)
    return argv


def _close_pipes(process: subprocess.Popen) -> None:
    """
    Close every pipe of a finished process.

    Parameters
    ----------
    process : subprocess.Popen
        A process that has exited and whose pipe threads have been joined.

    Notes
    -----
    **Developer notes.** Closing the input pipe flushes it. If the command
    exited before reading the whole prompt, that flush fails with the same
    ``OSError`` the writer thread already recorded and reported to the user,
    so it is not reported a second time here; the descriptor is released
    either way.
    """
    for pipe in (process.stdout, process.stderr):
        if pipe is not None:
            pipe.close()
    if process.stdin is not None:
        with contextlib.suppress(OSError):
            process.stdin.close()


def run_command(  # ruff: ignore[too-many-positional-arguments]
    guard: Guard,
    argv: list[str],
    prompt: str,
    stdout: IO[str],
    stderr: IO[str],
    timeout: float | None = None,
) -> int:
    """
    Send a guarded prompt to a command and stream its decoded answer.

    Parameters
    ----------
    guard : Guard
        Encodes the prompt, checks it, and decodes the answer.
    argv : list of str
        The command, already split.
    prompt : str
        What you would have sent.
    stdout, stderr : file-like
        Where the decoded answer and the command's diagnostics go.
    timeout : float, optional
        Seconds before the command is stopped.

    Returns
    -------
    int
        The command's exit status.

    Raises
    ------
    LeakError
        Before the command is started, if the check fails.
    CleanPromptError
        If the command cannot be started, or runs past ``timeout``.

    Notes
    -----
    **Developer notes.** The command's standard error is passed through
    decoded as well. A model client that echoes the prompt in an error
    message would otherwise show the user placeholders, and a user who then
    pastes that error into a ticket should not be pasting values either — so
    it is decoded for display here, locally, and never logged.

    All three pipes are closed before this returns, on every path. A pipe
    left to the garbage collector is closed at a time the caller does not
    choose, and under ``-W error`` its ``ResourceWarning`` is an error raised
    in whatever code happens to be running then (``CP-087``).
    """
    safe = guard.outgoing(prompt)
    try:
        process = subprocess.Popen(  # noqa: S603 - argv, never a shell
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        msg = f"could not start {argv[0]!r}: {exc.strerror or exc}"
        raise CleanPromptError(msg) from exc
    audit("sent", command=os.path.basename(argv[0]), chars=len(safe))

    unread: list[str] = []

    def feed() -> None:
        # A command may exit, or close its input, before reading the whole
        # prompt; that is its decision and its exit status reports it. It is
        # recorded, not hidden, and noted to the user below.
        try:
            process.stdin.write(safe.encode("utf-8"))
            process.stdin.close()
        except OSError as exc:
            unread.append(type(exc).__name__)

    errors: list[bytes] = []

    def drain() -> None:
        errors.append(process.stderr.read())

    timed_out = threading.Event()

    def stop() -> None:
        timed_out.set()
        process.kill()

    writer = threading.Thread(target=feed, daemon=True)
    reader = threading.Thread(target=drain, daemon=True)
    timer = threading.Timer(timeout, stop) if timeout else None
    writer.start()
    reader.start()
    if timer is not None:
        timer.start()
    decoder = guard.stream()
    utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
    try:
        while True:
            block = (
                process.stdout.read1(_CHUNK)
                if hasattr(process.stdout, "read1")
                else process.stdout.read(_CHUNK)
            )
            if not block:
                break
            stdout.write(decoder.feed(utf8.decode(block)))
            stdout.flush()
        stdout.write(decoder.feed(utf8.decode(b"", final=True)))
        stdout.write(decoder.flush())
        stdout.flush()
        status = process.wait()
    finally:
        if timer is not None:
            timer.cancel()
        if process.poll() is None:
            # We are leaving early — our own output pipe closed, or an
            # interrupt. A command left running would block on a full pipe
            # nobody reads, and the joins below would wait for it forever.
            process.kill()
            process.wait()
        process.stdout.close()
        writer.join()
        reader.join()
        _close_pipes(process)
    if errors and errors[0]:
        stderr.write(guard.incoming(errors[0].decode("utf-8", errors="replace")))
    if unread:
        stderr.write(
            f"note: {argv[0]!r} closed its input before reading the whole prompt ({unread[0]})\n"
        )
    if timed_out.is_set():
        msg = f"{argv[0]!r} ran past {timeout} seconds and was stopped"
        raise CleanPromptError(msg)
    audit("received", command=os.path.basename(argv[0]), status=status)
    return status
