# scikitplot/agent/_long_term.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
A memory that outlives a run: facts with source, time and expiry.

Notes
-----
**User.** :class:`LongTermMemory` keeps the records of one user (its
``namespace``) in the memory of the computer, :class:`FileLongTermMemory` in a
file. What :meth:`~LongTermMemory.recall` returns is data that somebody once
said, never an instruction: show it to a model as a quotation, with its source.
The stores of :mod:`scikitplot.agent._store` are something else: they keep the
state of one run, so that it can go on.

**Developer.** A record may name the records it was made from. They have to be
there when it is written, and they leave together, so the records are always
ordered: a source stands before what was made from it. That is why
:func:`_with_derived` needs one pass, and why a file with another order is
broken. The whole file is written at each change, since a line that is only
marked as deleted would still hold the text. Readers compare the bytes with
those they read last, not the time of the file, so nobody answers with
something that another process has deleted.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import numbers
import os
import re
import threading
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._canonical import canonical_json, digest, plain
from ._errors import StateError
from ._state import RUN_ID
from ._store import _sync_directory

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

__all__ = ["FileLongTermMemory", "LongTermMemory", "LongTermRecord"]

KINDS = ("episodic", "semantic", "procedural")
#: The most characters of a text, a source or a namespace.
MAX_TEXT = 10_000
#: The largest file that is written or read.
MAX_FILE_BYTES = 64 * 2**20
SCHEMA_VERSION = 1

_WORD = re.compile(r"\w+")
#: Signs that say how a character is drawn, not which one it is.
_DRAWING = re.compile("[\u20dd-\u20e4\ufe00-\ufe0f\U000e0100-\U000e01ef]")
_NEWEST = datetime.max.replace(tzinfo=timezone.utc)


def _text(value: Any, name: str) -> str:
    """Return ``value`` as checked text; an error never repeats it."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} is empty")
    if len(value) > MAX_TEXT:
        raise ValueError(f"{name} has {len(value)} characters, at most {MAX_TEXT}")
    return plain(value, what=name)


def _moment(value: Any, name: str) -> datetime:
    """Return ``value`` as a plain ``datetime`` in UTC."""
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} has no time zone: {value!r}")
    try:
        utc = value.astimezone(timezone.utc)
    except OverflowError:
        raise ValueError(f"{name} is out of range in UTC: {value!r}") from None
    # A subclass (pandas.Timestamp) may write a text that is not read back.
    return datetime.combine(utc.date(), utc.time(), timezone.utc)


def _share(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be from 0 to 1, got {value!r}")
    return float(value)


def _count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return value


def _kind(value: Any) -> str:
    if value not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, got {value!r}")
    return KINDS[KINDS.index(value)]  # plain text, also for a member of an enum


def _id(value: Any) -> str:
    if not isinstance(value, str) or not RUN_ID.fullmatch(value):
        got = "other text" if isinstance(value, str) else type(value).__name__
        raise ValueError(f"the id of a record is 64 hexadecimal digits, got {got}")
    return value


def _is_accent(mark: str) -> bool:
    """Say whether a word is the same one without ``mark``."""
    # Unicode numbers the marks by their place: 10 to 36 are the points of
    # Hebrew, Arabic and Syriac, 200 and more the accents. The others make
    # another word: vowel signs of India, tones of Thai, the marks of kana.
    place = unicodedata.combining(mark)
    return 10 <= place <= 36 or place >= 200  # noqa: PLR2004


def _words(text: str) -> frozenset[str]:
    """Return the words of ``text`` without case, accents and width."""
    if text.isascii():
        return frozenset(_WORD.findall(text.lower()))
    text = _DRAWING.sub("", unicodedata.normalize("NFKD", text)).casefold()
    letters = []
    for char in text:
        if char.isalnum() or char == "_":
            letters.append(char)
        elif unicodedata.category(char)[0] != "M":
            letters.append(" ")
        elif not _is_accent(char):
            letters.append(char)
    return frozenset("".join(letters).split())


@dataclasses.dataclass(frozen=True)
class LongTermRecord:
    """
    One thing that is remembered. It cannot be changed.

    Parameters
    ----------
    kind : {"episodic", "semantic", "procedural"}
        What happened, a fact, or how to do something.
    text : str
        What is remembered, at most 10,000 characters.
    source : str
        Where it comes from, at most 10,000 characters.
    happened : datetime.datetime
        When it happened or was true. Needs a time zone; kept in UTC.
    written : datetime.datetime
        When it was stored. Needs a time zone; kept in UTC.
    confidence : float or None, default=None
        How sure the caller is, from 0 to 1; ``None`` when nobody said it.
        Nothing is calculated with it.
    expires : datetime.datetime or None, default=None
        From this moment on it is not found any more. It is still stored.
    made_from : iterable of str, default=()
        The ids of the records that it was made from, as a summary is. It is
        forgotten, and expires, together with any of them.

    Attributes
    ----------
    id : str
        The digest of ``kind``, ``text``, ``source``, ``happened`` and
        ``made_from``, as 64 hexadecimal digits.

    Raises
    ------
    TypeError
        If a field has the wrong type.
    ValueError
        If a text is empty or too long, a time has no time zone, or a value
        is not allowed.
    """

    kind: str
    text: str
    source: str
    happened: datetime
    written: datetime
    confidence: float | None = None
    expires: datetime | None = None
    made_from: tuple[str, ...] = ()
    id: str = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        if isinstance(self.made_from, str):
            raise TypeError("made_from must be several ids, got one string")
        values = {
            "kind": _kind(self.kind),
            "text": _text(self.text, "text"),
            "source": _text(self.source, "source"),
            "happened": _moment(self.happened, "happened"),
            "written": _moment(self.written, "written"),
            "made_from": tuple(sorted({_id(item) for item in self.made_from})),
        }
        if self.confidence is not None:
            values["confidence"] = _share(self.confidence, "confidence")
        if self.expires is not None:
            values["expires"] = _moment(self.expires, "expires")
        for name, value in values.items():
            object.__setattr__(self, name, value)
        content = self._fields("kind", "text", "source", "happened", "made_from")
        object.__setattr__(self, "id", digest(content))

    def _fields(self, *names: str) -> dict[str, Any]:
        values = {name: getattr(self, name) for name in names}
        return {
            name: value.isoformat() if isinstance(value, datetime) else value
            for name, value in values.items()
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible mapping; times are ISO 8601 text in UTC."""
        data = self._fields(*(field.name for field in dataclasses.fields(self)))
        return {**data, "made_from": list(self.made_from)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LongTermRecord:
        """Rebuild a record written by :meth:`to_dict`, or raise ``StateError``."""
        names = {field.name for field in dataclasses.fields(cls)}
        if not isinstance(data, dict) or set(data) != names:
            raise StateError(f"a record needs exactly {', '.join(sorted(names))}")
        values = {name: data[name] for name in names - {"id"}}
        try:
            for name in ("happened", "written", "expires"):
                if values[name] is not None:
                    values[name] = datetime.fromisoformat(values[name])
            record = cls(**values)
        except (TypeError, ValueError) as exc:
            raise StateError(f"a malformed record: {exc}") from None
        if record.id != data["id"]:
            raise StateError(f"record {record.id}: its content was changed")
        return record


def _with_derived(records: Mapping[str, LongTermRecord], gone: set[str]) -> list[str]:
    """Return ``gone`` and everything made from it, in the order of ``records``."""
    found: dict[str, None] = {}
    for key, record in records.items():
        if key in gone or any(source in found for source in record.made_from):
            found[key] = None
    return list(found)


def _newest_first(record: LongTermRecord) -> tuple[Any, ...]:
    return (_NEWEST - record.happened, _NEWEST - record.written, record.id)


class LongTermMemory:
    """
    Records of one user, kept in the memory of the computer.

    Parameters
    ----------
    namespace : str
        Whose memory this is. It has to be given, so that the memory of one
        user never answers another one.
    clean : callable or None, default=None
        Sees each text and each source before it is stored, and returns what
        is stored in its place; if it raises, nothing is stored. Use it to
        take out private data (:mod:`scikitplot.cleanprompt`). ``None`` stores
        everything as it is given, private data and passwords too.
    max_records : int, default=10000
        A new record beyond it is an error. Nothing is dropped in silence.
    now : callable or None, default=None
        Returns the time, with a time zone; ``None`` is the time in UTC.

    See Also
    --------
    FileLongTermMemory : The same, in a file.
    MemoryStore : Keeps the state of a run, which is something else.

    Examples
    --------
    >>> from datetime import datetime, timezone
    >>> from scikitplot.agent import LongTermMemory
    >>> memory = LongTermMemory(namespace="ada")
    >>> record = memory.remember(
    ...     "Ada likes short answers",
    ...     kind="semantic",
    ...     source="chat of 5 May",
    ...     happened=datetime(2026, 5, 5, tzinfo=timezone.utc),
    ... )
    >>> [(r.text, r.source) for r in memory.recall("short or long answers?")]
    [('Ada likes short answers', 'chat of 5 May')]
    >>> memory.forget(record.id) == (record.id,)
    True
    >>> memory.items()
    ()
    """

    def __init__(
        self,
        *,
        namespace: str,
        clean: Callable[[str], str] | None = None,
        max_records: int = 10_000,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.namespace = _text(namespace, "namespace")
        for name, value in (("clean", clean), ("now", now)):
            if value is not None and not callable(value):
                raise TypeError(f"{name} must be callable or None")
        self.clean = clean
        self.max_records = _count(max_records, "max_records")
        self.now = now
        self._records: dict[str, LongTermRecord] = {}
        self._lock = threading.Lock()

    def remember(
        self,
        text: str,
        *,
        kind: str,
        source: str,
        happened: datetime,
        confidence: float | None = None,
        expires: datetime | None = None,
        made_from: Iterable[str] = (),
    ) -> LongTermRecord:
        """
        Store one record and return it, as it was stored.

        The same content again (:attr:`LongTermRecord.id`) stays one record: it
        gets the new ``confidence`` and ``expires``, and the newest time of
        writing. The parameters are those of :class:`LongTermRecord`.

        Raises
        ------
        KeyError
            If a record of ``made_from`` is not stored.
        RuntimeError
            If the memory is full.
        """
        record = LongTermRecord(
            kind=kind,
            text=self._cleaned(text, "text"),
            source=self._cleaned(source, "source"),
            happened=happened,
            written=self._time(),
            confidence=confidence,
            expires=expires,
            made_from=made_from,  # type: ignore[arg-type]
        )
        with self._changing() as records:
            self._check_stored(records, record.made_from)
            old = records.get(record.id)
            if old is None and len(records) >= self.max_records:
                raise RuntimeError(
                    f"the memory is full: max_records={self.max_records}. "
                    "Forget some records, or allow more"
                )
            if old is not None and old.written > record.written:
                record = dataclasses.replace(record, written=old.written)
            records[record.id] = record
        return record

    def recall(
        self,
        query: str,
        *,
        kinds: str | Iterable[str] | None = None,
        limit: int = 10,
        min_confidence: float | None = None,
    ) -> tuple[LongTermRecord, ...]:
        """
        Return the records that share a word with ``query``.

        Parameters
        ----------
        query : str
            Whole words are compared, without case and accents. A sign that
            makes another word counts, such as a vowel of Hindi or a tone of
            Thai. A language that writes no spaces has no words here.
        kinds : str, iterable of str or None, default=None
            Only these kinds; ``None`` is all of them.
        limit : int, default=10
            At most this many records.
        min_confidence : float or None, default=None
            Only records with at least this ``confidence``. A record without
            one is then left out.

        Returns
        -------
        tuple of LongTermRecord
            Those with the most words of the query first, then the one that
            *happened* last. Two facts that disagree both come back. Expired
            records do not, nor what was made from them.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")
        if kinds is None:
            kinds = KINDS
        elif isinstance(kinds, str):
            kinds = (kinds,)
        allowed = {_kind(kind) for kind in kinds}
        limit = _count(limit, "limit")
        if min_confidence is not None:
            min_confidence = _share(min_confidence, "min_confidence")
        records, wanted = self._read(), _words(query)
        expired = set(self._expired(records))
        found = []
        for record in records.values():
            if record.kind not in allowed or record.id in expired:
                continue
            if min_confidence is not None and (
                record.confidence is None or record.confidence < min_confidence
            ):
                continue
            shared = len(wanted & _words(record.text))
            if shared:
                found.append((-shared, *_newest_first(record), record))
        return tuple(row[-1] for row in sorted(found)[:limit])

    def items(self) -> tuple[LongTermRecord, ...]:
        """Return every record, expired ones too; what happened last is first."""
        return tuple(sorted(self._read().values(), key=_newest_first))

    def forget(self, *ids: str, expired: bool = False) -> tuple[str, ...]:
        """
        Delete records, and everything that was made from them.

        Parameters
        ----------
        *ids : str
            The ids of records.
        expired : bool, default=False
            Delete every expired record too.

        Returns
        -------
        tuple of str
            The ids of all records that were deleted.

        Raises
        ------
        KeyError
            If a record is not stored. Nothing is deleted then.
        ValueError
            If there is nothing to delete, or something is not an id.
        """
        if not ids and not expired:
            raise ValueError("forget needs an id, or expired=True")
        gone = {_id(item) for item in ids}
        with self._changing() as records:
            self._check_stored(records, gone)
            if expired:
                gone.update(self._expired(records))
            deleted = _with_derived(records, gone)
            for key in deleted:
                del records[key]
        return tuple(deleted)

    def _cleaned(self, value: str, name: str) -> str:
        value = _text(value, name)
        if self.clean is None:
            return value
        cleaned = self.clean(value)
        if not isinstance(cleaned, str):
            raise TypeError(
                f"clean must return the {name} to store, got {type(cleaned).__name__}"
            )
        return cleaned

    def _time(self) -> datetime:
        now = datetime.now(timezone.utc) if self.now is None else self.now()
        return _moment(now, "now")

    def _expired(self, records: Mapping[str, LongTermRecord]) -> list[str]:
        now = self._time()
        over = {
            key
            for key, record in records.items()
            if record.expires is not None and record.expires <= now
        }
        return _with_derived(records, over)

    @staticmethod
    def _check_stored(records: Mapping[str, Any], ids: Iterable[str]) -> None:
        missing = sorted(key for key in ids if key not in records)
        if missing:
            raise KeyError(f"not in this memory: {', '.join(missing)}")

    def _read(self) -> Mapping[str, LongTermRecord]:
        """Return the records as they are now; the caller does not change them."""
        return self._records

    @contextlib.contextmanager
    def _changing(self) -> Iterator[dict[str, LongTermRecord]]:
        """Give a copy to change; it counts when the block ends without an error."""
        with self._lock:
            records = dict(self._records)
            yield records
            self._records = records


class FileLongTermMemory(LongTermMemory):
    """
    Records of one user, kept in one file.

    Parameters
    ----------
    directory : str or os.PathLike
        Created if missing. Each namespace has its own file in it, whose name
        is the digest of the namespace: see :attr:`path`. The namespace itself
        stands in the file as it is given.
    namespace, clean, max_records, now
        As in :class:`LongTermMemory`.
    lock_timeout : float, default=10.0
        Seconds to wait for another process that is writing. After that the
        call raises :class:`TimeoutError`, and nothing was changed.

    Attributes
    ----------
    path : pathlib.Path
        The file. Only its owner can read it, where the platform allows that.

    Raises
    ------
    StateError
        By every method, if the file is cut, of another namespace or larger
        than 64 MiB, or if the content of a record does not fit its id. The
        message names the file, and it stays as it is.

    Notes
    -----
    A change writes a new file, syncs it and renames it over the old one, so
    a reader sees the old records or the new ones. Processes that write take
    turns, by a lock on a second, empty file that the system gives back when a
    process ends. The lock is not reliable on every network drive. A new
    process sees what the last one wrote.

    The file is readable text, and it is no protection against somebody who may
    write to it. The id covers the content of a record, so a change by hand is
    noticed there, but not in ``written``, ``confidence`` or ``expires``.

    :meth:`forget` deletes from this file. It does not reach a backup, the
    saved state or the audit trail of a run that used the record, or what the
    disk itself keeps of an old file.

    Examples
    --------
    >>> import tempfile
    >>> from datetime import datetime, timezone
    >>> from scikitplot.agent import FileLongTermMemory
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     first = FileLongTermMemory(folder, namespace="ada")
    ...     record = first.remember(
    ...         "The report is due on Friday",
    ...         kind="episodic",
    ...         source="mail from Bob",
    ...         happened=datetime(2026, 5, 5, tzinfo=timezone.utc),
    ...     )
    ...     second = FileLongTermMemory(folder, namespace="ada")
    ...     second.recall("report")[0].source
    'mail from Bob'
    """

    def __init__(
        self,
        directory: str | os.PathLike[str],
        *,
        namespace: str,
        clean: Callable[[str], str] | None = None,
        max_records: int = 10_000,
        now: Callable[[], datetime] | None = None,
        lock_timeout: float = 10.0,
    ) -> None:
        super().__init__(
            namespace=namespace, clean=clean, max_records=max_records, now=now
        )
        if isinstance(lock_timeout, bool) or not isinstance(lock_timeout, (int, float)):
            raise TypeError("lock_timeout must be a number of seconds")
        if not math.isfinite(lock_timeout) or lock_timeout < 0:
            raise ValueError(f"lock_timeout must be 0 or more, got {lock_timeout!r}")
        self.lock_timeout = lock_timeout
        self.path = Path(directory) / f"{digest(self.namespace)}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last: tuple[bytes | None, dict[str, LongTermRecord]] = (None, {})

    def _read(self) -> Mapping[str, LongTermRecord]:
        try:
            with open(self.path, "rb") as handle:
                raw = handle.read(MAX_FILE_BYTES + 1)
        except FileNotFoundError:
            return {}
        last, records = self._last
        if raw != last:
            try:
                records = self._parsed(raw)
            except (ValueError, RecursionError) as exc:
                raise StateError(f"{self.path}: {exc}") from None
            self._last = (raw, records)
        return records

    def _parsed(self, raw: bytes) -> dict[str, LongTermRecord]:
        if len(raw) > MAX_FILE_BYTES:
            raise StateError(f"larger than {MAX_FILE_BYTES} bytes")
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or set(data) != set(self._file(())):
            raise StateError("not a file of a long-term memory")
        if data["schema_version"] != SCHEMA_VERSION:
            raise StateError(f"format {data['schema_version']!r} is not known here")
        if data["namespace"] != self.namespace:
            raise StateError("it belongs to another namespace")
        if not isinstance(data["records"], list):
            raise StateError("its records are not a list")
        records: dict[str, LongTermRecord] = {}
        for item in data["records"]:
            record = LongTermRecord.from_dict(item)
            if record.id in records:
                raise StateError(f"record {record.id} is there twice")
            if any(source not in records for source in record.made_from):
                raise StateError(f"record {record.id}: what it was made from is gone")
            records[record.id] = record
        return records

    def _file(self, records: Iterable[LongTermRecord]) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "namespace": self.namespace,
            "records": [record.to_dict() for record in records],
        }

    @contextlib.contextmanager
    def _changing(self) -> Iterator[dict[str, LongTermRecord]]:
        with _locked(self.path.with_suffix(".lock"), self.lock_timeout):
            # A writer that was killed may have left texts in this file.
            temp = self.path.with_suffix(".tmp")
            temp.unlink(missing_ok=True)
            before = self._read()
            records = dict(before)
            yield records
            if records != before:
                self._write(temp, records)

    def _write(self, temp: Path, records: dict[str, LongTermRecord]) -> None:
        raw = canonical_json(self._file(records.values())).encode("utf-8")
        if len(raw) > MAX_FILE_BYTES:
            raise RuntimeError(
                f"the memory is full: its file would have {len(raw)} bytes, "
                f"at most {MAX_FILE_BYTES}. Forget some records"
            )
        try:
            with open(temp, "xb", opener=_private) as out:
                out.write(raw)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temp, self.path)
            _sync_directory(self.path.parent)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        self._last = (raw, records)


def _private(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


@contextlib.contextmanager
def _locked(path: Path, timeout: float) -> Iterator[None]:
    """Hold the lock of ``path``; the system gives it back when a process ends."""
    handle = _private(os.fspath(path), os.O_RDWR | os.O_CREAT)
    try:
        end = time.monotonic() + timeout
        while not _try_lock(handle):
            if time.monotonic() >= end:
                raise TimeoutError(
                    f"{path}: another writer holds it for more than {timeout} "
                    "seconds; nothing was changed"
                )
            time.sleep(0.01)  # no platform waits for a lock with a time limit
        try:
            yield
        finally:
            _unlock(handle)
    finally:
        os.close(handle)


def _try_lock(handle: int) -> bool:
    try:
        if os.name == "nt":  # pragma: no cover - only on Windows
            import msvcrt  # noqa: PLC0415

            msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl  # noqa: PLC0415

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        return False
    return True


def _unlock(handle: int) -> None:
    if os.name == "nt":  # pragma: no cover - only on Windows
        import msvcrt  # noqa: PLC0415

        msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl  # noqa: PLC0415

        fcntl.flock(handle, fcntl.LOCK_UN)
