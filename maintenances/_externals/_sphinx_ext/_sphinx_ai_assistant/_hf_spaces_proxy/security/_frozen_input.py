# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Private, read-only copies of a gate's input directories.

A gate that verifies a directory and then reads documents from it again acts
on whatever the directory holds at the second read. Another process that can
write there may swap a file in between, so the gate verifies one set of bytes
and acts on another. :func:`frozen_copy` closes that window: the gate copies
the directory once into a private temporary folder, then verifies *and* reads
the copy, which no other user can change.
"""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

#: A release directory holds a few JSON documents; these bound a hostile one.
MAX_FILES = 4096
MAX_BYTES = 256 * 1024 * 1024

__all__ = ["MAX_BYTES", "MAX_FILES", "frozen_copy"]


@contextmanager
def frozen_copy(
    src: Path,
    *,
    fail: Callable[[str], None],
    code: str,
    max_files: int = MAX_FILES,
    max_bytes: int = MAX_BYTES,
) -> Iterator[Path]:
    """
    Yield a private copy of the directory ``src``; remove it afterwards.

    Parameters
    ----------
    src : pathlib.Path
        The input directory. It must be a real directory, not a link.
    fail : callable
        The gate's ``_fail``; called with an error code, it must raise.
    code : str
        Error-code prefix, for example ``"CONTINUITY_ADVANCE_PREVIOUS"``.
    max_files, max_bytes : int, default=MAX_FILES, MAX_BYTES
        Refuse a directory with more entries or more bytes than this.

    Yields
    ------
    pathlib.Path
        The copy, with the same name and layout as ``src``, inside a fresh
        temporary folder readable only by this user.

    Raises
    ------
    Exception
        Whatever ``fail`` raises, with ``<code>_INVALID`` (``src`` is not a
        real directory, or holds anything but directories and regular
        files) or ``<code>_TOO_LARGE``.

    Notes
    -----
    **User notes.** Paths a gate binds to its output (``_outside`` checks,
    the list of inputs it re-hashes before committing) keep naming the
    original directory; only verification and document reads use the copy.

    **Developer notes.** Each entry is ``lstat``-ed, then opened with
    ``O_NOFOLLOW | O_NONBLOCK`` and checked again with ``fstat`` on the open
    descriptor, so a file swapped for a link or a FIFO while the copy runs is
    refused instead of followed or waited on. ``max_files`` and
    ``max_bytes`` must be positive.
    """
    if max_files < 1 or max_bytes < 1:
        raise ValueError("max_files and max_bytes must be positive")

    def stop(suffix: str) -> NoReturn:
        fail(code + suffix)
        raise RuntimeError(f"fail() returned for {code}{suffix}")  # a broken caller

    if src.is_symlink() or not src.is_dir():
        stop("_INVALID")
    root = src.resolve()
    temp = Path(tempfile.mkdtemp(prefix="gate-input-"))
    try:
        dest = temp / root.name
        dest.mkdir(mode=0o700)
        files = 0
        total = 0
        for current, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames.sort()
            filenames.sort()
            here = Path(current)
            out = dest / here.relative_to(root)
            for name in dirnames:
                if (here / name).is_symlink():
                    stop("_INVALID")
                (out / name).mkdir(mode=0o700)
            for name in sorted(filenames):
                files += 1
                if files > max_files:
                    stop("_TOO_LARGE")
                total += _copy_regular(here / name, out / name, stop, max_bytes - total)
        yield dest
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def _copy_regular(
    path: Path, target: Path, stop: Callable[[str], NoReturn], budget: int
) -> int:
    """Copy one regular file without following links; return its size."""
    # lstat first: opening a FIFO for reading would wait for a writer forever.
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            stop("_INVALID")
    except OSError:
        stop("_INVALID")
    # O_NONBLOCK keeps a file swapped for a FIFO after the lstat from blocking;
    # fstat below then refuses it.
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError:
        stop("_INVALID")
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            stop("_INVALID")
        if info.st_size > budget:
            stop("_TOO_LARGE")
        chunks = []
        size = 0
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            size += len(chunk)
            if size > budget:
                stop("_TOO_LARGE")
            chunks.append(chunk)
    finally:
        os.close(fd)
    with open(target, "xb") as handle:
        handle.write(b"".join(chunks))
    return size
