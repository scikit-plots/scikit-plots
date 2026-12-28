# scikitplot/corpus/_reuse.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Reuse what an earlier build read, for files that did not change.

``BuilderConfig(reuse_dir="my-store")`` turns it on. A build then reads only
new and changed files, and its result equals that of a full build.

Notes
-----
**User.** The folder holds the text of your files in readable form, about as
large as the files or larger. Keep it as private as the files, and let only
people write to it whom you trust with your corpus: who can change the folder
can change the text. It holds JSON and no code. Use one folder for one set of
settings; pieces that no build uses any more are deleted.

These changes are not seen: another version of a package that a reading
package itself needs, a model or language file that was exchanged under the
same name, and what your own class does while its ``fingerprint`` stays.

**Developer.** Two kinds of file. ``pieces/<xx>/<key>.json`` holds what one
source gave, as the reader and chunker returned it; later stages (names of
the documents, normalisation, enrichment, embedding, index) run on every
build. The key is the digest of everything that decides about these pieces:
the content, the file name (documents carry it), the subtitle files a sound or
film is read with, the settings, our own source code and the versions of the
packages that read. So a pieces file is right or absent, never stale, and
needs no lock. ``corpus-reuse.json``, the book, says which path had which
content. It serves the report and the removal of old pieces; it never decides
that a file is unchanged.

Our source is hashed because a version number does not grow between two
commits, and a number for each reader would have to be remembered by hand.

A source is not stored when its pieces could differ next time or cannot be
written without loss: something in it could not be read, a tool failed, it
changed while it was read, or a setting has no name that survives the process
(:mod:`scikitplot.corpus._canonical`). :attr:`ReuseReport.not_stored` says why.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import threading
from bisect import bisect_left
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ._atomic import atomic_write_bytes
from ._canonical import CanonicalError, canonical_digest
from ._capabilities import distribution_version
from ._schema import CorpusDocument

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

logger = logging.getLogger(__name__)

__all__ = ["ReuseReport"]

_FORMAT = "scikitplot-corpus-reuse"
_VERSION = 1
_BOOK = "corpus-reuse.json"
_KEY = re.compile(r"[0-9a-f]{64}")

#: Import name -> distribution of each package that reading or cutting can
#: use. ``test__reuse.py`` compares it with the imports in the code.
PACKAGES = {
    "MeCab": "mecab-python3",
    "PIL": "pillow",
    "bs4": "beautifulsoup4",
    "camel_tools": "camel-tools",
    "chardet": "chardet",
    "charset_normalizer": "charset-normalizer",
    "easyocr": "easyocr",
    "faster_whisper": "faster-whisper",
    "fugashi": "fugashi",
    "gensim": "gensim",
    "jieba": "jieba",
    "khmernltk": "khmer-nltk",
    "kss": "kss",
    "librosa": "librosa",
    "lxml": "lxml",
    "mutagen": "mutagen",
    "nltk": "nltk",
    "numpy": "numpy",
    "pandas": "pandas",
    "pdfminer": "pdfminer.six",
    "pypdf": "pypdf",
    "pypdfium2": "pypdfium2",
    "pytesseract": "pytesseract",
    "pythainlp": "pythainlp",
    "regex": "regex",
    "sentence_transformers": "sentence-transformers",
    "soundfile": "soundfile",
    "spacy": "spacy",
    "sudachipy": "sudachipy",
    "tomli": "tomli",
    "whisper": "openai-whisper",
    "yaml": "pyyaml",
}

#: Programs outside of Python that a reader starts through a package.
_PROGRAMS = ("ffmpeg", "tesseract")

#: Reasons of ``ReadCoverage`` that mean "it did not work", not "left out".
_FAILED_PARTS = ("error", "unreadable", "unwritable-name")


# ---------------------------------------------------------------------------
# What the user is told
# ---------------------------------------------------------------------------


@dataclass
class ReuseReport:
    """
    What one build took from its store, and what it read.

    Parameters
    ----------
    unchanged : int
        Files whose pieces came from the store. A file that was only moved to
        another folder counts here.
    read_again : int
        Files known from an earlier build that were read again: changed, or
        read under other settings.
    new : int
        Files read for the first time.
    failed : int
        Files that could not be read. The next build tries them again.
    removed : int
        Files of an earlier build that are gone, with their pieces.
    not_stored : dict of str to str
        Path or address -> why its pieces were not stored. The next build
        reads it again.
    notice : str
        Why everything was read again, or ``""``.

    See Also
    --------
    BuilderConfig : ``reuse_dir`` turns the store on.

    Examples
    --------
    >>> print(ReuseReport(unchanged=298, read_again=1, removed=1).summary())
    299 files: 298 unchanged, 1 read again, 1 removed
    """

    unchanged: int = 0
    read_again: int = 0
    new: int = 0
    failed: int = 0
    removed: int = 0
    not_stored: dict[str, str] = field(default_factory=dict)
    notice: str = ""

    def summary(self) -> str:
        """
        Return the counts as one line.

        Returns
        -------
        str
            Counts that are zero are left out.
        """
        total = self.unchanged + self.read_again + self.new + self.failed
        counts = [
            (self.unchanged, "unchanged"),
            (self.read_again, "read again"),
            (self.new, "new"),
            (self.failed, "failed"),
            (self.removed, "removed"),
            (len(self.not_stored), "not stored"),
        ]
        parts = ", ".join(f"{count} {word}" for count, word in counts if count)
        line = f"{total} file{'' if total == 1 else 's'}: {parts or 'nothing to do'}"
        return f"{line} ({self.notice})" if self.notice else line


# ---------------------------------------------------------------------------
# What decides about the pieces of a file
# ---------------------------------------------------------------------------


def _file_digest(path: Path) -> str:
    """Return the SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_digest() -> str:
    """Return one digest of the code that reads and cuts (about 10 ms)."""
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    # An installation without its .py files has only these numbers.
    for name in ("scikit-plots", "scikit-plots-corpus"):
        digest.update(str(distribution_version(name)).encode())
    # LeanReader uses the parser of scikitplot.lean.
    for root in (package, package.parent / "lean"):
        for path in sorted(root.rglob("*.py")):
            if "tests" not in path.relative_to(root).parts:
                digest.update(path.relative_to(root.parent).as_posix().encode())
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def environment() -> dict[str, str | None]:
    """
    Return what decides about a result beside the file and the settings.

    Returns
    -------
    dict of str to (str or None)
        Python, the system, our own code, the packages of :data:`PACKAGES`
        and the programs a reader starts. ``None``: not installed.
    """
    found: dict[str, str | None] = {
        "Python": platform.python_version(),
        "system": os.name,
        "scikit-plots": _source_digest(),
    }
    for name in PACKAGES.values():
        found[name] = distribution_version(name)
    for name in _PROGRAMS:
        program = shutil.which(name)
        stat = os.stat(program) if program else None
        found[name] = f"{stat.st_size}:{stat.st_mtime_ns}" if stat else None
    return found


def _class_name(cls: type, label: str) -> Any:
    """Return a name for *cls* that holds in every process, or refuse it."""
    from ._readers import CustomReader  # noqa: PLC0415

    name = f"{cls.__module__}.{cls.__qualname__}"
    ours = cls.__module__.startswith("scikitplot.corpus.")
    if ours and not issubclass(cls, CustomReader):
        return name
    mark = getattr(cls, "fingerprint", None)
    if isinstance(mark, str):
        return [name, mark]
    raise CanonicalError(
        f"{label} is your own class {cls.__qualname__}, and nothing says when its "
        "result changes. Give the class a `fingerprint` text, and change it with "
        "the code."
    )


def _companions(path: Path, reader: type) -> list[Path]:
    """Return the files beside *path* that its reader may read with it."""
    from ._readers import _audio, _subtitle, _video  # noqa: PLC0415

    if not issubclass(reader, (_audio.AudioReader, _video.VideoReader)):
        return []
    endings = (*_audio._COMPANION_EXTENSIONS, *_video._SUBTITLE_EXTENSIONS)
    listing = _subtitle._listing(str(path.parent))
    prefix = path.stem.lower() + "."
    found = []
    for lower, name in listing[bisect_left(listing, (prefix,)) :]:
        if not lower.startswith(prefix):
            break
        if lower.endswith(endings):
            found.append(path.parent / name)
    return found


def settings_of(  # noqa: PLR0913
    path: Path,
    *,
    config: Any,
    builder: Any,
    chunker: Any,
    chunker_spec: Any,
    filter_spec: Any,
    options: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Return the settings that decide about the pieces of one file.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    config : BuilderConfig
        The settings of the build.
    builder : CorpusBuilder
        Its class and its factories can change how a file is read.
    chunker : object or None
        The chunker in use.
    chunker_spec, filter_spec : object
        The settings from which the chunker and the filter in use were made. A
        builder keeps both when its config is changed afterwards.
    options : mapping
        What the build says about the source: title, author, collection.

    Returns
    -------
    dict
        A value for :func:`~scikitplot.corpus._canonical.canonical_digest`.

    Raises
    ------
    CanonicalError
        If a class of the user reads or cuts the file and has no
        ``fingerprint``.
    """
    from ._archive_handler import is_archive  # noqa: PLC0415
    from ._base import DocumentReader  # noqa: PLC0415
    from ._corpus_builder import CorpusBuilder  # noqa: PLC0415
    from ._readers import ZipReader  # noqa: PLC0415

    ending = path.suffix.lower()
    readers = DocumentReader._registry
    reader = readers.get(ending)
    settings: dict[str, Any] = {
        "source": dict(options),
        "source_type": config.source_type,
        "default_language": config.default_language,
        "filter_kwargs": filter_spec,
        "chunker": chunker_spec,
    }
    if type(builder) is not CorpusBuilder:
        settings["builder"] = builder
    for name in ("reader_factory", "chunker_factory", "filter_factory"):
        factory = getattr(builder.factories, name, None)
        if factory is not None:
            settings[name] = factory
    if isinstance(chunker_spec[0], str) and "chunker_factory" not in settings:
        # A name can stand for a class of the user (register_chunker).
        cutter = type(getattr(chunker, "inner", chunker))
        settings["chunker_class"] = _class_name(cutter, "the chunker")
        # An option can name an installed package: a spaCy model.
        settings["chunker_models"] = {
            value: distribution_version(value)
            for value in chunker_spec[1].values()
            if isinstance(value, str) and value
        }
    if is_archive(path) or (reader and issubclass(reader, ZipReader)):
        # Its members go to any reader.
        settings["readers"] = {
            key: _class_name(cls, f"the reader for {key!r}")
            for key, cls in readers.items()
        }
        settings["reader_kwargs"] = config.reader_kwargs
        settings["limits"] = (config.max_archive_files, config.max_archive_bytes)
    elif reader is not None:
        settings["readers"] = _class_name(reader, f"the reader for {ending!r}")
        settings["reader_kwargs"] = config.reader_kwargs.get(ending, {})
    return settings


def read_problem(reader: Any) -> str | None:
    """
    Return what did not work while *reader* read, or ``None``.

    Parameters
    ----------
    reader : DocumentReader
        A reader after :meth:`get_documents`.

    Returns
    -------
    str or None
        A tool that failed, or parts that could not be read. A part that the
        reader leaves out by rule (hidden, unsupported) is no problem.
    """
    for outcome in getattr(reader, "_backend_outcomes", ()):
        if getattr(outcome, "errors", ()):
            return "a tool for reading it failed"
    skipped = getattr(getattr(reader, "coverage", None), "skipped", None) or {}
    count = sum(skipped.get(reason, 0) for reason in _FAILED_PARTS)
    return f"{count} part(s) of it could not be read" if count else None


# ---------------------------------------------------------------------------
# The folder
# ---------------------------------------------------------------------------


def _absolute(path: Any) -> str:
    """Return the path under which the book knows a file."""
    return os.path.normcase(os.path.abspath(path))


def _stamp(paths: Iterable[Path]) -> list[tuple[int, int]]:
    """Return size and time of files, to notice a change while they are read."""
    return [(s.st_size, s.st_mtime_ns) for s in map(os.stat, paths)]


class SourceStore:
    """
    The folder of one build, from its opening to the report.

    Parameters
    ----------
    folder : str or pathlib.Path
        Where the store is; made when it is missing.
    bases : iterable of pathlib.Path
        The files and folders that are built.

    Raises
    ------
    ValueError
        If the folder is empty text, or lies in a folder that is built: its
        files would become sources of the corpus.
    OSError
        If the folder cannot be made.

    Notes
    -----
    **Developer.** One object serves one build; its methods may be called from
    several threads. Two builds may use the folder at once: each file is
    written beside its place and exchanged in one step, and a pieces file that
    another build has deleted is read again from its source.
    """

    def __init__(self, folder: Any, bases: Iterable[Path]) -> None:
        if not str(folder).strip():
            raise ValueError("reuse_dir must name a folder; got empty text.")
        self._root = Path(folder).absolute()
        self._bases = [_absolute(base) for base in bases]
        place = _absolute(self._root)
        for base in self._bases:
            if _is_below(place, base) and os.path.isdir(base):
                inner = os.path.relpath(place, base)
                if not any(p.startswith(".") and p != "." for p in Path(inner).parts):
                    raise ValueError(
                        f"reuse_dir {str(folder)!r} lies in the folder {base!r} that is "
                        "built, so its files would be read as sources. Choose a folder "
                        "outside of it, or a name that begins with a dot."
                    )
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seen: dict[str, dict[str, Any]] = {}
        self._environment = environment()
        self._environment_digest = canonical_digest(self._environment)
        self.report = ReuseReport()
        book, damage = self._read_book()
        #: ``False``: nothing of the store is taken in this build.
        self._usable = damage is None
        self._known = book["sources"]
        if damage is not None:
            self.report.notice = f"the store was {damage}, so every file was read"
            logger.warning(
                "The store in %s is %s; every file is read again.", self._root, damage
            )
        elif self._known and book["environment"] != self._environment:
            before = book["environment"]
            names = sorted(
                name
                for name in {*before, *self._environment}
                if before.get(name) != self._environment.get(name)
            )
            self.report.notice = f"other version of {', '.join(names)}"

    # -- one source ---------------------------------------------------------

    def documents(
        self,
        path: Path,
        settings: Callable[[], Mapping[str, Any]],
        read: Callable[[], tuple[list[Any], int, str | None]],
    ) -> tuple[list[Any], int]:
        """
        Return the pieces of one file, from the store or from *read*.

        Parameters
        ----------
        path : pathlib.Path
            The file.
        settings : callable
            Returns its settings (:func:`settings_of`).
        read : callable
            Reads the file: ``(documents, left out by the filter, problem)``.

        Returns
        -------
        tuple of (list of CorpusDocument, int)
            The pieces, and how many the filter left out.

        Raises
        ------
        Exception
            What *read* raises. The next build tries the file again.
        """
        name = _absolute(path)
        entry: dict[str, Any] = {}
        key = why = None
        files = [path]
        try:
            from ._base import DocumentReader  # noqa: PLC0415

            files += _companions(
                path, DocumentReader._registry.get(path.suffix.lower(), object)
            )
            stamp = _stamp(files)
            digests = [[file.name, _file_digest(file)] for file in files]
            entry = {"size": stamp[0][0], "sha256": digests[0][1]}
            key = canonical_digest(
                {
                    "files": digests,
                    "environment": self._environment_digest,
                    "settings": settings(),
                }
            )
        except (CanonicalError, UnicodeError) as exc:
            why = str(exc)
        except OSError as exc:
            why = f"it could not be read for its hash: {exc}"

        if key is not None and self._usable:
            kept = self._load(key)
            if kept is not None:
                entry.update(key=key, pieces=len(kept[0]))
                self._note(name, "unchanged", entry)
                return kept

        try:
            documents, omitted, problem = read()
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            self._note(name, "failed", entry)
            raise
        why = why or problem
        if why is None:
            try:
                if _stamp(files) != stamp:
                    why = "it changed while it was read"
                else:
                    why = self._save(key, documents, omitted)
            except OSError as exc:
                why = f"it could not be stored: {exc}"
        if why is None:
            entry.update(key=key, pieces=len(documents))
        else:
            entry["not_stored"] = why
        self._note(name, "read_again" if name in self._known else "new", entry, why)
        return documents, omitted

    def pass_by(self, source: str, why: str) -> None:
        """Tell that a source is no part of the store, and why."""
        with self._lock:
            self.report.not_stored[source] = why

    def _note(
        self, name: str, count: str, entry: dict[str, Any], why: str | None = None
    ) -> None:
        """Count one source, once also when it is named twice."""
        with self._lock:
            if name not in self._seen:
                setattr(self.report, count, getattr(self.report, count) + 1)
            self._seen[name] = entry
            if why is not None:
                self.report.not_stored[name] = why

    # -- pieces -------------------------------------------------------------

    def _place(self, key: str) -> Path:
        """Return the file for the pieces with *key*."""
        return self._root / "pieces" / key[:2] / f"{key}.json"

    def _load(self, key: str) -> tuple[list[Any], int] | None:
        """Return stored pieces, or ``None`` when there are none or a bad file."""
        place = self._place(key)
        try:
            head, _, body = place.read_bytes().partition(b"\n")
            header = json.loads(head)
            omitted = header["omitted"]
            if header != self._header(key, body, omitted) or type(omitted) is not int:
                raise ValueError("its first line does not fit the rest")
            return [CorpusDocument.from_dict(row) for row in json.loads(body)], omitted
        except FileNotFoundError:
            return None
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
            logger.warning("%s is damaged (%s); its source is read.", place, exc)
            return None

    def _save(self, key: str, documents: list[Any], omitted: int) -> str | None:
        """Store pieces, or return why they cannot be stored."""
        if any(
            document.raw_bytes is not None
            or document.raw_tensor is not None
            or document.embedding is not None
            for document in documents
        ):
            return "its pieces hold pictures, sound or vectors"
        # A field that is missing is None for from_dict; that halves the file.
        rows = [
            {
                name: value
                for name, value in document.to_dict().items()
                if value is not None
            }
            for document in documents
        ]
        try:
            text = json.dumps(
                rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
            body = text.encode("utf-8")
            # A tuple comes back as a list, a key 1 as "1". That from_dict
            # undoes to_dict is a promise of the schema; a test holds it to it.
            if json.loads(body) != rows:
                return "its pieces hold values that JSON cannot keep"
        except (ValueError, TypeError, RecursionError) as exc:
            return f"its pieces hold values that JSON cannot keep: {exc}"
        header = json.dumps(self._header(key, body, omitted)).encode("ascii")
        atomic_write_bytes(self._place(key), header + b"\n" + body)
        return None

    @staticmethod
    def _header(key: str, body: bytes, omitted: int) -> dict[str, Any]:
        """Return the first line of a pieces file."""
        return {
            "format": _FORMAT,
            "version": _VERSION,
            "key": key,
            "sha256": hashlib.sha256(body).hexdigest(),
            "omitted": omitted,
        }

    # -- book ---------------------------------------------------------------

    def _read_book(self) -> tuple[dict[str, Any], str | None]:
        """Return the book and what is wrong with it; an absent one is empty."""
        empty: dict[str, Any] = {"environment": {}, "sources": {}}
        try:
            book = json.loads((self._root / _BOOK).read_bytes())
        except FileNotFoundError:
            return empty, None
        except (OSError, ValueError, RecursionError):
            return empty, "damaged"
        if not isinstance(book, dict) or book.get("format") != _FORMAT:
            return empty, "damaged"
        if book.get("version") != _VERSION:
            return empty, f"of another version ({book.get('version')!r})"
        sources = book.get("sources")
        # A key becomes a file name, and that file can be deleted.
        if (
            not isinstance(book.get("environment"), dict)
            or not isinstance(sources, dict)
            or not all(
                isinstance(entry, dict)
                and ("key" not in entry or _is_key(entry["key"]))
                for entry in sources.values()
            )
        ):
            return empty, "damaged"
        return book, None

    def finish(self) -> ReuseReport:
        """
        Write the book, delete pieces that are used no more, and report.

        Returns
        -------
        ReuseReport
            The counts of this build.
        """
        # Read again: another build may have written since this one began.
        sources = self._read_book()[0]["sources"]
        unused = set()
        # A folder that is missing as a whole can be a drive that is not there.
        folders = [base for base in self._bases if os.path.isdir(base)]
        for name in [name for name in sources if name not in self._seen]:
            if any(_is_below(name, base) for base in folders) and not (
                os.path.exists(name)
            ):
                unused.add(sources.pop(name).get("key"))
                self.report.removed += 1
        for name, entry in self._seen.items():
            unused.add(sources.get(name, {}).get("key"))
            sources[name] = entry
        unused -= {entry.get("key") for entry in sources.values()} | {None}
        book = {
            "format": _FORMAT,
            "version": _VERSION,
            "environment": self._environment,
            "sources": sources,
        }
        try:
            atomic_write_bytes(
                self._root / _BOOK,
                json.dumps(book, indent=1, sort_keys=True).encode("ascii"),
            )
            for key in unused:
                self._place(key).unlink(missing_ok=True)
        except OSError as exc:
            # The corpus is built; hours of reading are not thrown away for it.
            logger.error("The store in %s could not be finished: %s", self._root, exc)
        return self.report


def _is_key(value: Any) -> bool:
    """Return whether *value* is a key, and so safe as the name of a file."""
    return isinstance(value, str) and _KEY.fullmatch(value) is not None


def _is_below(name: str, base: str) -> bool:
    """Return whether *name* is *base* or a file or folder in it."""
    return name == base or name.startswith(base.rstrip(os.sep) + os.sep)
