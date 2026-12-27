# scikitplot/lean/_archive.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
Read the ``.lean`` members of a zip or tar archive into memory.

:func:`read_archive` lists a project's files as
:func:`._index._lean_files` lists a folder's: each with its label, sorted,
beside the ones it leaves out and why. A file is a :class:`Held`, its bytes
compressed in memory, where a folder's is a path; :func:`read_source`,
:func:`open_source` and :func:`source_size` read either, so the index has
one way to read a file. Nothing is written to disk.

What is refused
---------------
The whole archive (:class:`ArchiveError`): it is no zip or tar, is
damaged or locked with a password, holds more files than allowed, or gives
more data than :func:`size_limit` allows for its size. An index of part of
an archive would say "no ``sorry``" about files it never saw.

One member (listed with its reason): a path that leaves the archive, a
link or a device, an archive inside the archive, and a member that a later
one with the same path replaces.

Notes
-----
**Developer.** Standard library only, and nothing from
:mod:`scikitplot.corpus` (it imports this package). The size limits are
those of its archive readers; a test keeps the two equal.
:mod:`tarfile` and :mod:`zipfile` are imported when an archive is read, so
importing the package costs what it did.
"""

from __future__ import annotations

import io
import re
import stat
import zlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from pathlib import Path
    from typing import Callable, TextIO

__all__: list[str] = []

#: Most ``.lean`` files an archive may hold unless the caller says otherwise.
#: Mathlib has about 9,500.
MAX_FILES = 100_000

#: Most bytes an archive may give, as the corpus archive readers allow:
#: ``min(MAX_TOTAL_BYTES, BYTES_PER_CHAR * max(CHARS_PER_BYTE * size, RATIO_FLOOR))``.
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
CHARS_PER_BYTE = 50
BYTES_PER_CHAR = 4
RATIO_FLOOR = 1024 * 1024

#: Bytes read from a member at once.
_BLOCK = 1024 * 1024
#: The same for a zip member that is not deflated: :mod:`zipfile` then
#: expands all it is given, so it is given little.
_SMALL_BLOCK = 4096
#: Most bytes :mod:`tarfile` may ask for at once.
_MAX_READ = 8 * 1024 * 1024
#: Most header bytes of one member. :mod:`tarfile` keeps them all in memory.
_MAX_HEADER = 1024 * 1024

#: First bytes of a zip archive (with members, and without any).
_ZIP = (b"PK\x03\x04", b"PK\x05\x06")
#: Bytes of the record that ends a zip, the longest comment after it, and
#: where its two-byte count of members starts at zero again.
_ZIP_END, _ZIP_COMMENT, _ZIP_COUNT = 22, 0xFFFF, 0x10000
#: First bytes of a compressed file, and the module that reads it.
_COMPRESSED = ((b"\x1f\x8b", "gzip"), (b"BZh", "bz2"), (b"\xfd7zXZ\x00", "lzma"))

#: Names of archives inside an archive: listed, never opened.
_NESTED = (
    ".zip",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".tar.bz2",
    ".tbz",
    ".tbz2",
    ".tar.xz",
    ".txz",
)

#: The folder macOS adds to a zip for its own data; its ``.lean`` files are not Lean.
_MACOS = "__MACOSX"

_DRIVE = re.compile(r"[A-Za-z]:")

_WHY_NESTED = "an archive inside the archive is not opened"
_WHY_REPLACED = "a later member of the archive has the same path"
_WHY_LINK = "a link; links in an archive are not followed"
_WHY_SPECIAL = "not a regular file"
_WHY_OUTSIDE = "not a path inside the archive"


class ArchiveError(ValueError):
    """The archive as a whole is not read; the message names it and says why."""


class Held:
    """
    One file's bytes, kept compressed in memory: the source of an archive member.

    Parameters
    ----------
    data : bytes
        The file's bytes.
    size : int or None, optional
        The file's size when *data* was not read, because it is larger
        than an index reads. ``None`` (default): the size of *data*.

    Attributes
    ----------
    size : int
        The file's size in bytes.

    Notes
    -----
    **Developer.** Plain slots, so a worker process gets it by pickling.
    Compressed at the fastest level: mathlib's 105 MB of sources take 32 MB
    and one second.
    """

    __slots__ = ("_packed", "size")

    def __init__(self, data: bytes, size: int | None = None) -> None:
        self._packed = zlib.compress(data, 1)
        self.size = len(data) if size is None else size

    def data(self) -> bytes:
        """Return the file's bytes."""
        return zlib.decompress(self._packed)


# ---------------------------------------------------------------------------
# a source: a path, or a member held in memory
# ---------------------------------------------------------------------------


def source_size(source: Path | Held) -> int:
    """Return the size in bytes of *source*; :exc:`OSError` when a path is gone."""
    return source.size if isinstance(source, Held) else source.stat().st_size


def read_source(source: Path | Held) -> bytes:
    """Return the bytes of *source*; :exc:`OSError` when a path cannot be read."""
    if isinstance(source, Held):
        return source.data()
    with open(source, "rb") as stream:
        return stream.read()


def open_source(source: Path | Held) -> TextIO:
    r"""
    Open *source* for reading its text, as every step of the index reads it.

    UTF-8 with invalid bytes replaced by U+FFFD, and ``\r\n``, ``\r`` and
    ``\n`` all read as ``\n``.
    """
    if isinstance(source, Held):
        text = source.data().decode("utf-8", errors="replace")
        return io.StringIO(text, newline=None)
    return open(source, encoding="utf-8", errors="replace", newline=None)


# ---------------------------------------------------------------------------
# an archive
# ---------------------------------------------------------------------------


def size_limit(size: int) -> int:
    """
    Return the most bytes an archive of *size* bytes may give.

    Examples
    --------
    >>> size_limit(1000)  # a small archive: 4 MiB
    4194304
    >>> size_limit(1_000_000)
    200000000
    >>> size_limit(10**9)  # never more than 2 GiB
    2147483648
    """
    chars = max(CHARS_PER_BYTE * size, RATIO_FLOOR)
    return min(MAX_TOTAL_BYTES, BYTES_PER_CHAR * chars)


def _label(name: str) -> str | None:
    """
    Return the label of the member *name*, or ``None`` when its path leaves the archive.

    Examples
    --------
    >>> _label("./P/A.lean"), _label("P/x/../A.lean")
    ('P/A.lean', 'P/A.lean')
    >>> _label("../A.lean"), _label("/A.lean"), _label("C:/A.lean")
    (None, None, None)
    """
    if name.startswith("/") or _DRIVE.match(name) or "\x00" in name:
        return None
    parts: list[str] = []
    for part in name.split("/"):
        if part == "..":
            if not parts:
                return None
            parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    return "/".join(parts)


class _Members:
    """
    The files of one archive, taken member by member in stored order.

    Holds what both formats share: which members count, what a member is
    skipped for, and how much may be read.
    """

    def __init__(
        self,
        path: Path,
        size: int,
        *,
        call: str,
        include_hidden: bool,
        max_files: int,
        max_file_bytes: int,
    ) -> None:
        self._path = path
        self._call = call
        self._include_hidden = include_hidden
        self._max_files = max_files
        self._max_file_bytes = max_file_bytes
        self._listed = 0
        self._spent = 0
        self.limit = size_limit(size)
        self.files: dict[str, Held] = {}
        self.skipped: list[tuple[str, str]] = []

    def refusal(self, why: str) -> ArchiveError:
        """Return the error that refuses the whole archive."""
        return ArchiveError(f"{self._call}: {self._path!s} {why}")

    def too_large(self) -> ArchiveError:
        """Return the error for an archive that gives too much data."""
        return self.refusal(
            f"unpacks to more than {self.limit:,} bytes, the most allowed for an"
            " archive of its size. It may be made to fill the memory. If you trust"
            " it, unpack it and index the folder."
        )

    def _is_hidden(self, label: str) -> bool:
        folders = label.split("/")[:-1]
        return any(f.startswith(".") or f == _MACOS for f in folders)

    def take(
        self, name: str, size: int, read: Callable[[], bytes], *, why: str | None = None
    ) -> None:
        """
        Keep, skip or pass over one member.

        Parameters
        ----------
        name : str
            Its path in the archive, with ``/`` between folders.
        size : int
            Its size, as its header says.
        read : callable
            Returns its bytes; called only for a member that is kept.
        why : str or None, optional
            Why it cannot be read whatever its name: it is a link, say.
        """
        nested = name.lower().endswith(_NESTED)
        if not nested and not name.endswith(".lean"):
            return
        label = _label(name)
        if label is not None and not self._include_hidden and self._is_hidden(label):
            return
        self._listed += 1
        if self._listed > self._max_files:
            raise self.refusal(
                f"holds more than {self._max_files:,} Lean files. Pass a larger"
                " max_files= to read it."
            )
        if label is None:
            self.skipped.append((name, _WHY_OUTSIDE))
            return
        if nested:
            self.skipped.append((label, _WHY_NESTED))
            return
        if self.files.pop(label, None) is not None:
            self.skipped.append((label, _WHY_REPLACED))
        if why is not None:
            self.skipped.append((label, why))
            return
        if size > self._max_file_bytes:  # the index lists it as skipped
            self.files[label] = Held(b"", size)
            return
        self._spent += size
        if self._spent > self.limit:
            raise self.too_large()
        data = read()
        if len(data) != size:
            raise self.refusal(f"is damaged: {name!r} is not as long as it says.")
        self.files[label] = Held(data)


def read_archive(
    path: Path,
    *,
    call: str,
    include_hidden: bool,
    max_files: int,
    max_file_bytes: int,
) -> tuple[list[tuple[Held, str]], list[tuple[str, str]]]:
    """
    Return the ``.lean`` members of an archive with their labels, and those skipped.

    Parameters
    ----------
    path : pathlib.Path
        A zip or tar file; the tar plain or compressed with gzip, bzip2 or
        xz. Its first bytes decide, not its name.
    call : str
        The public method that reads it, for messages.
    include_hidden : bool
        Also take members under a folder whose name starts with ``.``, or
        under ``__MACOSX``.
    max_files : int
        Most ``.lean`` files and archives inside the archive.
    max_file_bytes : int
        A larger member is listed without its bytes: the index skips it.

    Returns
    -------
    tuple of (list of (Held, str), list of (str, str))
        The files with their labels, and the skipped members with their
        reasons; both sorted by label.

    Raises
    ------
    ArchiveError
        If *path* is not a zip or tar file, is damaged or locked, or
        passes a limit.
    OSError
        If the file cannot be opened.
    """
    if not path.is_file():
        raise ArchiveError(f"{call}: {path!s} is not a file.")
    with open(path, "rb") as raw:
        size = raw.seek(0, io.SEEK_END)
        raw.seek(0)
        head = raw.read(6)
        raw.seek(0)
        members = _Members(
            path,
            size,
            call=call,
            include_hidden=include_hidden,
            max_files=max_files,
            max_file_bytes=max_file_bytes,
        )
        if head.startswith(_ZIP):
            _read_zip(raw, members)
        else:
            _read_tar(raw, head, members)
    files = [(held, label) for label, held in sorted(members.files.items())]
    return files, sorted(members.skipped)


def _read_zip(raw: Any, members: _Members) -> None:
    """Take every member of the zip archive *raw*."""
    import zipfile  # noqa: PLC0415

    try:
        with zipfile.ZipFile(raw) as archive:
            found, stated = len(archive.infolist()), _stated_members(raw)
            if stated is not None and found % _ZIP_COUNT != stated:
                raise members.refusal(
                    f"is damaged: it lists {found:,} of its {stated:,} members."
                )
            for info in archive.infolist():
                # As stored: ``filename`` depends on the system's separator.
                name = info.orig_filename.replace("\\", "/")
                if name.endswith("/"):
                    continue
                mode = info.external_attr >> 16
                why = None
                if stat.S_ISLNK(mode):
                    why = _WHY_LINK
                elif stat.S_IFMT(mode) not in (0, stat.S_IFREG):
                    why = _WHY_SPECIAL

                def read(info: Any = info) -> bytes:
                    if info.flag_bits & 0x1:
                        raise members.refusal(
                            f"is locked with a password ({info.orig_filename!r})."
                        )
                    deflated = info.compress_type in (
                        zipfile.ZIP_STORED,
                        zipfile.ZIP_DEFLATED,
                    )
                    with archive.open(info) as stream:
                        return _blocks(stream, _BLOCK if deflated else _SMALL_BLOCK)

                members.take(name, info.file_size, read, why=why)
    except ArchiveError:
        raise
    except (NotImplementedError, *_damage()) as exc:
        raise members.refusal(f"is damaged or cannot be read: {exc}") from exc


def _stated_members(raw: Any) -> int | None:
    """
    Return how many members the end of the zip archive *raw* says it has.

    ``zipfile`` does not compare: one wrong length in the list makes it lose
    the members after it without an error. ``None`` when the number is kept
    elsewhere, as for 65,535 members or more.
    """
    size = raw.seek(0, io.SEEK_END)
    raw.seek(max(0, size - _ZIP_END - _ZIP_COMMENT))
    tail = raw.read()
    at = tail.rfind(b"PK\x05\x06")
    stated = int.from_bytes(tail[at + 10 : at + 12], "little")
    return stated if at >= 0 and stated != _ZIP_COUNT - 1 else None


def _blocks(stream: Any, size: int) -> bytes:
    """Return all of *stream*, read *size* bytes at a time."""
    return b"".join(iter(lambda: stream.read(size), b""))


def _damage() -> tuple[type[BaseException], ...]:
    """
    Return what the standard library raises for an archive it cannot read.

    ``RuntimeError`` is a missing codec module, and the ``RecursionError``
    of headers that only announce another header.
    """
    import tarfile  # noqa: PLC0415
    import zipfile  # noqa: PLC0415

    errors: list[type[BaseException]] = [
        zipfile.BadZipFile,
        tarfile.TarError,
        zlib.error,
        EOFError,
        OSError,
        OverflowError,
        RuntimeError,
        ValueError,
    ]
    try:
        import lzma  # noqa: PLC0415

        errors.append(lzma.LZMAError)
    except ImportError:  # pragma: no cover  (a Python built without it)
        pass
    return tuple(errors)


class _TarStream:
    """
    What :mod:`tarfile` reads an archive through: it refuses what a hostile one needs.

    A read of more than :data:`_MAX_READ` bytes, more than
    :data:`_MAX_HEADER` header bytes for one member, and, in a compressed
    archive, a place past the archive's size limit: before anything is
    skipped up to it, and after a read, which is short.
    """

    def __init__(self, raw: Any, members: _Members, *, bounded: bool) -> None:
        self._raw = raw
        self._members = members
        self._limit = members.limit if bounded else None
        #: Header bytes of the member being listed; ``None`` while the
        #: bytes read are a member's data.
        self.header: int | None = 0
        #: The bytes of the newest read.
        self.last = b""

    def _within(self, end: int) -> None:
        if self._limit is not None and end > self._limit:
            raise self._members.too_large()

    def read(self, size: int) -> bytes:
        if self.header is not None:
            self.header += size
        if not 0 <= size <= _MAX_READ or (self.header or 0) > _MAX_HEADER:
            raise self._members.refusal(
                f"has a header of more than {_MAX_HEADER:,} bytes. It may be made"
                " to fill the memory."
            )
        self.last = self._raw.read(size)
        self._within(self._raw.tell())
        return self.last

    def seek(self, offset: int) -> int:
        self._within(offset)
        return self._raw.seek(offset)

    def tell(self) -> int:
        return self._raw.tell()


def _decompressed(raw: Any, codec: str) -> Any:
    """Return what the compressed file *raw* holds, as a file; *codec* is its module."""
    if codec == "gzip":
        import gzip  # noqa: PLC0415

        return gzip.open(raw, "rb")
    if codec == "bz2":
        import bz2  # noqa: PLC0415

        return bz2.open(raw, "rb")
    import lzma  # noqa: PLC0415

    return lzma.open(raw, "rb")


def _read_tar(raw: Any, head: bytes, members: _Members) -> None:
    """Take every member of the tar archive *raw*, whose first bytes are *head*."""
    import tarfile  # noqa: PLC0415

    codec = next((name for magic, name in _COMPRESSED if head.startswith(magic)), None)
    if codec is not None:
        try:
            raw = _decompressed(raw, codec)
        except ImportError as exc:  # pragma: no cover  (a Python built without it)
            raise members.refusal(
                f"needs the {codec!r} module, which this Python lacks."
            ) from exc
    stream = _TarStream(raw, members, bounded=codec is not None)
    try:
        try:
            archive = tarfile.TarFile(fileobj=stream, encoding="utf-8")
        except tarfile.ReadError as exc:
            raise members.refusal(
                f"is not a zip or tar archive, or is damaged ({exc})."
            ) from exc
        _take_tar(archive, stream, members)
        if codec is not None:  # to the end, where the checksum is compared
            while stream.read(_BLOCK):
                pass
    except ArchiveError:
        raise
    except _damage() as exc:
        raise members.refusal(f"is damaged or cannot be read: {exc}") from exc


def _take_tar(archive: Any, stream: _TarStream, members: _Members) -> None:
    """
    Take the members of *archive* in one pass; refuse one that stops half way.

    ``tarfile`` ends the list without an error at a header it cannot read,
    and where the file ends. A complete archive ends with a block of zeros
    (POSIX), so one cut between two members is noticed too.
    """
    at = -1
    for info in archive:
        if info.offset <= at or info.size < 0:  # old Pythons follow it back
            raise members.refusal("is damaged: its members are out of order.")
        at = info.offset
        archive.members = []  # one header at a time, however many there are
        stream.header = None
        if not info.isdir():
            why = None
            if info.issym() or info.islnk():
                why = _WHY_LINK
            elif not info.isreg():
                why = _WHY_SPECIAL

            def read(info: Any = info) -> bytes:
                return _blocks(archive.extractfile(info), _BLOCK)

            members.take(info.name, info.size, read, why=why)
        stream.header = 0  # the next member's headers start here
    stream.header = None
    if not stream.last or stream.last.strip(b"\x00"):
        raise members.refusal("is damaged: it stops before its end.")
