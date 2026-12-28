# corpus/tests/test__reuse.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Tests for ``BuilderConfig(reuse_dir=...)`` and scikitplot.corpus._reuse.

The rule behind all of them: a build with the store gives what a build without
it gives, whatever happened to the files, the settings or the store between.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import logging
import os
import random
import shutil
import sys
import threading
import zipfile
from pathlib import Path

import pytest

from .. import _reuse
from .._base import DocumentReader
from .._canonical import CanonicalError
from .._chunkers import SentenceChunker
from .._corpus_builder import BuilderConfig, CorpusBuilder
from .._custom_hooks import BuilderFactories
from .._readers import CustomReader, TextReader
from .._registry import registry
from .._reuse import ReuseReport, SourceStore
from .._schema import CorpusDocument

#: Settings of later stages, which run on every build, and of web sources.
LATER_OR_WEB = {
    "build_index", "doc_id_scheme", "download_max_retries", "download_policy",
    "download_retry_backoff", "download_timeout", "downloader_kwargs", "embed",
    "embedding_kwargs", "embedding_model", "enrich", "enricher_kwargs",
    "index_kwargs", "max_download_bytes", "max_workers", "normalize",
    "normalizer_kwargs", "normalizer_steps", "probe_url_content_type",
    "probe_url_timeout", "retrieval_config", "reuse_dir", "security_filter",
}  # fmt: skip

WORDS = "blue giraffe walks slowly over the wide field near old bridge water".split()


def _text(rng: random.Random, sentences: int | None = None) -> str:
    """Return a few sentences that the default filter keeps."""
    count = sentences or rng.randint(1, 4)
    return " ".join(
        " ".join(rng.choices(WORDS, k=8)).capitalize() + "." for _ in range(count)
    )


def _view(result) -> tuple:
    """Return everything of a result that a user can compare."""
    return (
        [document.to_dict() for document in result.documents],
        result.n_sources,
        result.n_raw,
        result.n_filtered,
        result.n_normalised,
        [(error.source_id, error.message) for error in result.errors],
    )


def _build(folder, store=None, *, factories=None, **settings):
    """Build *folder* with a new builder, as the next run of a program would."""
    config = BuilderConfig(reuse_dir=store, **settings)
    return CorpusBuilder(config, factories=factories).build(str(folder))


def _same(folder, store, **settings) -> ReuseReport:
    """Build with the store and without; both must be equal. Return the report."""
    result = _build(folder, store, **settings)
    assert _view(result) == _view(_build(folder, **settings))
    return result.reuse


def _counts(report: ReuseReport) -> dict[str, int]:
    """Return the counts of a report that are not zero."""
    names = ("unchanged", "read_again", "new", "failed", "removed")
    return {name: getattr(report, name) for name in names if getattr(report, name)}


def _pieces(store: Path) -> list[Path]:
    return sorted((store / "pieces").rglob("*.json"))


@pytest.fixture(autouse=True)
def _close_builders(monkeypatch):
    """Close each builder of a test, so that no temporary folder is left."""
    builders = []
    original = CorpusBuilder.__init__

    def opened(self, *args, **kwargs):
        original(self, *args, **kwargs)
        builders.append(self)

    monkeypatch.setattr(CorpusBuilder, "__init__", opened)
    yield
    for builder in builders:
        builder.close()


@pytest.fixture
def quiet(monkeypatch) -> None:
    """Keep hundreds of expected messages, or broken names, out of the output."""
    monkeypatch.setattr(logging.root.manager, "disable", logging.CRITICAL)


@pytest.fixture(autouse=True)
def _only_our_readers(monkeypatch) -> None:
    """Leave out the readers that other tests have registered and left there."""
    ours = {
        ending: reader
        for ending, reader in DocumentReader._registry.items()
        if reader.__module__.startswith("scikitplot.corpus._readers.")
        and not issubclass(reader, CustomReader)
    }
    monkeypatch.setattr(DocumentReader, "_registry", ours)


@pytest.fixture
def folder(tmp_path) -> Path:
    """Return a folder with four text files."""
    rng = random.Random(7)
    place = tmp_path / "docs"
    place.mkdir()
    for number in range(4):
        (place / f"f{number}.txt").write_text(_text(rng), encoding="utf-8")
    return place


@pytest.fixture
def store(tmp_path) -> Path:
    return tmp_path / "store"


@pytest.fixture
def reads(monkeypatch) -> list[str]:
    """Return the names of the files that a reader opens."""
    names: list[str] = []
    original = DocumentReader.get_documents

    def counted(self, *args, **kwargs):
        names.append(self.input_path.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DocumentReader, "get_documents", counted)
    return names


class TestEqualToAFullBuild:
    """The proof: random changes, and a full build after each of them."""

    SETTINGS = (
        {},
        {"chunker": "paragraph"},
        {"chunker_kwargs": {"overlap": 1}},
        {"filter_kwargs": {"min_words": 9}},
        {"source_title": "A title", "default_language": "en"},
        {"reader_kwargs": {".txt": {"encoding": "latin-1"}}},
        {"normalize": False},
    )

    def _change(self, rng: random.Random, folder: Path, state: dict) -> None:
        """Make one random change to the files, the settings or the packages."""
        files = sorted(path for path in folder.rglob("*") if path.is_file())
        state["n"] += 1
        fresh = folder / rng.choice(["", "sub"]) / f"n{state['n']}.txt"
        fresh.parent.mkdir(exist_ok=True)
        path = rng.choice(files)
        action = rng.choice(
            ["add", "edit", "rename", "copy", "delete", "set", "touch", "bad", "tool"]
        )
        if action == "add":
            fresh.write_text(_text(rng), encoding="utf-8")
        elif action == "edit":
            path.write_text(_text(rng), encoding="utf-8")
        elif action == "rename":
            path.rename(fresh.with_suffix(path.suffix))
        elif action == "copy":
            shutil.copy(path, fresh.with_suffix(path.suffix))
        elif action == "delete" and len(files) > 1:
            path.unlink()
        elif action == "set":
            state["settings"] = rng.choice(self.SETTINGS)
        elif action == "touch":
            os.utime(path, (1, state["n"]))
        elif action == "bad":
            fresh.with_suffix(".json").write_text("{", encoding="utf-8")
        elif action == "tool":
            state["tools"]["lxml"] = str(state["n"])

    @pytest.mark.usefixtures("quiet")
    def test_after_each_of_many_random_changes(self, tmp_path, monkeypatch) -> None:
        state: dict = {"n": 0, "tools": {}}
        monkeypatch.setattr(_reuse, "environment", lambda: dict(state["tools"]))
        taken = 0
        for seed in range(100):
            rng = random.Random(seed)
            folder, store = tmp_path / f"d{seed}", tmp_path / f"s{seed}"
            folder.mkdir()
            state["settings"] = {}
            for number in range(3):
                (folder / f"f{number}.txt").write_text(_text(rng), encoding="utf-8")
            for step in range(6):
                report = _same(folder, store, **state["settings"])
                assert not report.not_stored, (seed, step)
                taken += report.unchanged
                self._change(rng, folder, state)
        assert taken > 500  # it did reuse, so the comparison says something


class TestWhatIsReadAgain:
    def test_only_what_changed(self, folder, store, reads) -> None:
        assert _counts(_build(folder, store).reuse) == {"new": 4}
        assert len(reads) == 4
        reads.clear()
        assert _counts(_build(folder, store).reuse) == {"unchanged": 4}
        assert reads == []
        (folder / "f1.txt").write_text(_text(random.Random(1)), encoding="utf-8")
        (folder / "f2.txt").unlink()
        (folder / "f9.txt").write_text(_text(random.Random(2)), encoding="utf-8")
        report = _build(folder, store).reuse
        assert reads == ["f1.txt", "f9.txt"]
        assert _counts(report) == {
            "unchanged": 2, "read_again": 1, "new": 1, "removed": 1,
        }  # fmt: skip
        assert report.summary() == (
            "4 files: 2 unchanged, 1 read again, 1 new, 1 removed"
        )
        assert _same(folder, store).unchanged == 4

    def test_the_content_decides_not_size_and_time(self, folder, store) -> None:
        _build(folder, store)
        path = folder / "f0.txt"
        before = path.stat()
        path.write_bytes(path.read_bytes().swapcase())
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert path.stat().st_size == before.st_size
        assert _counts(_same(folder, store)) == {"unchanged": 3, "read_again": 1}
        for path in folder.iterdir():
            os.utime(path, (1, 1))
        assert _counts(_same(folder, store)) == {"unchanged": 4}

    @pytest.mark.parametrize(
        "settings",
        [
            {"chunker": "paragraph"},
            {"chunker": None},
            {"chunker_kwargs": {"overlap": 1}},
            {"filter_kwargs": {"min_words": 9}},
            {"reader_kwargs": {".txt": {"encoding": "latin-1"}}},
            {"source_title": "T"},
            {"source_author": "A"},
            {"collection_id": "C"},
            {"source_type": "book"},
            {"default_language": "en"},
        ],
        ids=lambda settings: "-".join(settings),
    )
    def test_a_setting_that_changes_the_pieces(self, folder, store, settings) -> None:
        _build(folder, store)
        assert _counts(_same(folder, store, **settings)) == {"read_again": 4}
        assert _counts(_same(folder, store, **settings)) == {"unchanged": 4}

    @pytest.mark.parametrize(
        "settings",
        [
            {"normalize": False},
            {"normalizer_steps": ["lowercase"]},
            {"build_index": True},
            {"max_archive_files": 5},
            {"reader_kwargs": {".md": {"encoding": "latin-1"}}},
        ],
        ids=lambda settings: "-".join(settings),
    )
    def test_a_setting_of_another_stage_or_file(self, folder, store, settings) -> None:
        _build(folder, store)
        assert _counts(_same(folder, store, **settings)) == {"unchanged": 4}

    def test_every_setting_has_its_place(self) -> None:
        """A new setting: does it change what a file gives? Then it is in the key."""
        in_the_key = {
            "chunker", "chunker_kwargs", "default_language", "filter_kwargs",
            "max_archive_bytes", "max_archive_files", "reader_kwargs", "source_type",
            "source_title", "source_author", "collection_id",
        }  # fmt: skip
        names = {field.name for field in dataclasses.fields(BuilderConfig)}
        assert in_the_key <= names
        assert names - in_the_key == LATER_OR_WEB

    def test_settings_changed_on_a_builder_that_has_built(self, folder, store) -> None:
        """A builder keeps its first chunker and filter; the store knows that."""
        builder = CorpusBuilder(BuilderConfig(reuse_dir=store))
        builder.build(str(folder))
        builder.config.chunker = "paragraph"
        builder.config.filter_kwargs = {"min_words": 9}
        assert _counts(builder.build(str(folder)).reuse) == {"unchanged": 4}
        assert _counts(_same(folder, store, chunker="paragraph")) == {"read_again": 4}

    def test_another_version_of_a_package(self, folder, store, monkeypatch) -> None:
        found = _reuse.environment()
        monkeypatch.setattr(_reuse, "environment", lambda: dict(found))
        _build(folder, store)
        found["pypdf"] = "999"
        report = _same(folder, store)
        assert _counts(report) == {"read_again": 4}
        assert report.notice == "other version of pypdf"
        assert _same(folder, store).notice == ""

    def test_our_own_code_is_part_of_the_key(self, tmp_path, monkeypatch) -> None:
        package = tmp_path / "pkg" / "corpus"
        for name in ("_a.py", "_readers/_b.py", "tests/test__a.py"):
            path = package / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x = 1\n", encoding="utf-8")
        lean = tmp_path / "pkg" / "lean" / "_syntax.py"
        lean.parent.mkdir()
        lean.write_text("x = 1\n", encoding="utf-8")
        monkeypatch.setattr(_reuse, "__file__", str(package / "_reuse.py"))
        seen = [_reuse._source_digest()]
        (package / "tests/test__a.py").write_text("x = 2\n", encoding="utf-8")
        assert _reuse._source_digest() == seen[0]
        for path in (package / "_a.py", package / "_readers/_b.py", lean):
            path.write_text("x = 2\n", encoding="utf-8")
            seen.append(_reuse._source_digest())
        assert len(set(seen)) == 4

    def test_a_program_that_was_updated(self, tmp_path, monkeypatch) -> None:
        program = tmp_path / "tesseract"
        monkeypatch.setattr(
            _reuse.shutil,
            "which",
            lambda name: str(program) if program.exists() and name == "tesseract" else None,
        )
        found = [_reuse.environment()["tesseract"]]
        for text in ("1", "22"):
            program.write_text(text, encoding="utf-8")
            found.append(_reuse.environment()["tesseract"])
        assert found[0] is None
        assert len(set(found)) == 3

    def test_every_package_that_reads_or_cuts_is_watched(self) -> None:
        """A new reader with a new package must be added to PACKAGES."""
        root = Path(_reuse.__file__).parent
        # Web only, or types only: no part of what a local file gives.
        other = {"requests", "youtube_transcript_api", "typing_extensions", "scikitplot"}
        # A part of Python since 3.11; before that a reader takes tomli.
        other.add("tomllib")
        # sys.stdlib_module_names is new in Python 3.10.
        known = getattr(sys, "stdlib_module_names", None)
        if known is None:
            pytest.skip("this Python has no list of its own modules")
        found = set()
        for part in ("_readers", "_chunkers"):
            for path in (root / part).glob("*.py"):
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if isinstance(node, ast.Import):
                        found |= {alias.name.split(".")[0] for alias in node.names}
                    elif isinstance(node, ast.ImportFrom) and not node.level:
                        found.add(node.module.split(".")[0])
        assert found - set(known) - other <= set(_reuse.PACKAGES)
        assert "pypdf" in found


class TestPaths:
    def test_same_content_in_two_files_stays_two_sources(self, folder, store) -> None:
        shutil.copy(folder / "f0.txt", folder / "copy.txt")
        (folder / "sub").mkdir()
        shutil.copy(folder / "f0.txt", folder / "sub" / "f0.txt")
        # The two files with one name have equal pieces: one is read.
        assert _counts(_same(folder, store)) == {"new": 5, "unchanged": 1}
        names = [document.input_path for document in _build(folder, store).documents]
        assert {"f0.txt", "copy.txt"} <= set(names)
        (folder / "f0.txt").unlink()
        assert _counts(_same(folder, store)) == {"unchanged": 5, "removed": 1}

    def test_a_moved_file_is_taken_and_a_renamed_one_is_read(self, folder, store) -> None:
        """A piece carries the file name, so another name is another piece."""
        _build(folder, store)
        (folder / "sub").mkdir()
        (folder / "f0.txt").rename(folder / "sub" / "f0.txt")
        (folder / "f1.txt").rename(folder / "g1.txt")
        assert _counts(_same(folder, store)) == {"unchanged": 3, "new": 1, "removed": 2}

    def test_two_folders_share_a_store(self, folder, store, tmp_path) -> None:
        other = tmp_path / "other"
        shutil.copytree(folder, other)
        (other / "f0.txt").write_text(_text(random.Random(3)), encoding="utf-8")
        _build(folder, store)
        assert _counts(_same(other, store)) == {"unchanged": 3, "new": 1}
        assert _counts(_same(folder, store)) == {"unchanged": 4}

    def test_a_file_that_is_there_but_not_asked_for_is_not_removed(
        self, folder, store
    ) -> None:
        _build(folder, store)
        report = _build(folder / "f0.txt", store).reuse
        assert _counts(report) == {"unchanged": 1}
        report = _build(folder / "f[01].txt", store).reuse
        assert _counts(report) == {"unchanged": 2}
        assert _counts(_build(folder, store).reuse) == {"unchanged": 4}

    def test_a_drive_that_is_not_there_keeps_its_pieces(
        self, folder, store, tmp_path
    ) -> None:
        other = tmp_path / "drive"
        shutil.copytree(folder, other)
        for path in other.iterdir():
            path.write_text(_text(random.Random(path.name)), encoding="utf-8")
        both = [str(folder), str(other)]
        CorpusBuilder(BuilderConfig(reuse_dir=store)).build(both)
        other.rename(tmp_path / "away")
        report = CorpusBuilder(BuilderConfig(reuse_dir=store)).build(both).reuse
        assert _counts(report) == {"unchanged": 4}
        (tmp_path / "away").rename(other)
        report = CorpusBuilder(BuilderConfig(reuse_dir=store)).build(both).reuse
        assert _counts(report) == {"unchanged": 8}

    def test_a_file_named_twice_counts_once(self, folder, store) -> None:
        sources = [str(folder / "f0.txt"), str(folder)]
        config = BuilderConfig(reuse_dir=store)
        result = CorpusBuilder(config).build(sources)
        assert _view(result) == _view(CorpusBuilder().build(sources))
        assert _counts(result.reuse) == {"new": 4}

    def test_the_store_may_not_lie_among_the_sources(self, folder) -> None:
        for place in (folder, folder / "store", folder / "a" / "b"):
            with pytest.raises(ValueError, match="lies in the folder"):
                _build(folder, place)
            with pytest.raises(ValueError, match="lies in the folder"):
                _build(folder / "*.txt", place)
        assert not (folder / "store").exists()
        assert _counts(_same(folder, folder / ".store")) == {"new": 4}
        assert _counts(_same(folder, folder / ".store")) == {"unchanged": 4}

    def test_an_empty_name_is_refused(self, folder) -> None:
        with pytest.raises(ValueError, match="must name a folder"):
            _build(folder, " ")

    @pytest.mark.skipif(sys.platform != "linux", reason="names of bytes are for Linux")
    @pytest.mark.usefixtures("quiet")
    def test_a_name_that_is_not_text(self, folder, store) -> None:
        name = os.fsdecode(b"caf\xe9.txt")
        try:
            (folder / name).write_text(_text(random.Random(4)), encoding="utf-8")
        except OSError:
            pytest.skip("this file system refuses such a name")
        report = _build(folder, store).reuse
        assert _counts(report) == {"new": 5}
        count = len(report.not_stored)
        assert count == 1
        assert _counts(_build(folder, store).reuse) == {"unchanged": 4, "read_again": 1}

    def test_an_address_is_read_each_time(self, folder, store, monkeypatch) -> None:
        asked = []

        def ingest(self, url, **kwargs):
            asked.append(url)
            return [CorpusDocument.create("page", 0, "A page of the web is here.")]

        monkeypatch.setattr(CorpusBuilder, "_ingest_url", ingest)
        url = "https://example.org/page"
        for _ in range(2):
            builder = CorpusBuilder(BuilderConfig(reuse_dir=store))
            report = builder.build([url, str(folder)]).reuse
            assert report.not_stored == {url: "an address on the web is always read"}
        assert asked == [url, url]
        assert _counts(report) == {"unchanged": 4}


class TestWhatDidNotWork:
    def test_a_failed_file_is_tried_again(self, folder, store, reads) -> None:
        bad = folder / "bad.json"
        bad.write_text("{", encoding="utf-8")
        for expected in ({"new": 4, "failed": 1}, {"unchanged": 4, "failed": 1}):
            report = _same(folder, store)
            assert _counts(report) == expected
        assert "failed" in report.summary()
        entry = json.loads((store / "corpus-reuse.json").read_bytes())["sources"]
        assert [e["error"] for e in entry.values() if "error" in e]

    def test_a_package_that_comes_later(self, folder, store, monkeypatch) -> None:
        """The file is the same; what failed is tried again all the same."""
        original = TextReader.get_raw_chunks

        def missing(self):
            if self.input_path.name == "f0.txt":
                raise ImportError("install it")
            return original(self)

        monkeypatch.setattr(TextReader, "get_raw_chunks", missing)
        assert _counts(_same(folder, store)) == {"new": 3, "failed": 1}
        monkeypatch.setattr(TextReader, "get_raw_chunks", original)
        assert _counts(_same(folder, store)) == {"unchanged": 3, "read_again": 1}

    @pytest.mark.parametrize("dedicated", [True, False])
    def test_an_archive_with_a_file_that_failed(
        self, folder, store, monkeypatch, dedicated
    ) -> None:
        with zipfile.ZipFile(folder / "a.zip", "w") as archive:
            archive.writestr("in/good.txt", _text(random.Random(5)))
            archive.writestr("in/bad.json", "{")
        with zipfile.ZipFile(folder / "b.zip", "w") as archive:
            archive.writestr("in/good.txt", _text(random.Random(6)))
        if not dedicated:
            monkeypatch.delitem(DocumentReader._registry, ".zip")
            sources = [str(folder / "a.zip"), str(folder / "b.zip")]
            build = CorpusBuilder(BuilderConfig(reuse_dir=store)).build
            assert _counts(build(sources).reuse) == {"new": 2}
            report = build(sources).reuse
            assert _counts(report) == {"unchanged": 1, "read_again": 1}
        else:
            _build(folder, store)
            report = _same(folder, store)
            assert _counts(report) == {"unchanged": 5, "read_again": 1}
        assert [Path(name).name for name in report.not_stored] == ["a.zip"]
        assert "could not be read" in next(iter(report.not_stored.values()))

    def test_an_archive_whose_own_reader_failed(self, store, folder, monkeypatch) -> None:
        with zipfile.ZipFile(folder / "b.zip", "w") as archive:
            archive.writestr("in/good.txt", _text(random.Random(6)))
        reader = DocumentReader._registry[".zip"]

        def broken(self):
            raise MemoryError("not now")

        with monkeypatch.context() as patch:
            patch.setattr(reader, "_iter_raw_chunks", broken)
            report = _build(folder / "b.zip", store).reuse
        assert list(report.not_stored.values()) == ["its own reader failed"]
        assert _counts(_same(folder / "b.zip", store)) == {"read_again": 1}

    def test_a_tool_that_failed_softly(self) -> None:
        class Outcome:
            errors = ("the model could not be loaded",)

        class Reader:
            _backend_outcomes = (Outcome(),)

        assert "tool" in _reuse.read_problem(Reader())
        Outcome.errors = ()
        assert _reuse.read_problem(Reader()) is None

    def test_a_file_that_changes_while_it_is_read(
        self, folder, store, monkeypatch
    ) -> None:
        original = TextReader.get_raw_chunks

        def slow(self):
            chunks = list(original(self))
            if self.input_path.name == "f0.txt":
                self.input_path.write_text("Somebody saved it now.", encoding="utf-8")
            return iter(chunks)

        with monkeypatch.context() as patch:
            patch.setattr(TextReader, "get_raw_chunks", slow)
            report = _build(folder, store).reuse
        assert list(report.not_stored.values()) == ["it changed while it was read"]
        assert _counts(_same(folder, store)) == {"unchanged": 3, "read_again": 1}

    def test_an_interrupted_build_goes_on(self, folder, store, monkeypatch, reads) -> None:
        _build(folder, store)
        book = (store / "corpus-reuse.json").read_bytes()
        for number in range(4):
            path = folder / f"f{number}.txt"
            path.write_text(_text(random.Random(number + 20)), encoding="utf-8")
        original = TextReader.get_raw_chunks

        def stopped(self):
            if self.input_path.name == "f2.txt":
                raise KeyboardInterrupt
            return original(self)

        with monkeypatch.context() as patch:
            patch.setattr(TextReader, "get_raw_chunks", stopped)
            with pytest.raises(KeyboardInterrupt):
                _build(folder, store)
        assert (store / "corpus-reuse.json").read_bytes() == book
        reads.clear()
        assert _counts(_build(folder, store).reuse) == {"unchanged": 2, "read_again": 2}
        assert reads == ["f2.txt", "f3.txt"]
        assert len(_pieces(store)) == 4

    def test_a_store_that_cannot_be_written(self, folder, store, captured_logger) -> None:
        store.mkdir()
        (store / "pieces").write_text("no folder", encoding="utf-8")
        (store / "corpus-reuse.json").mkdir()
        report = _same(folder, store)
        assert len(report.not_stored) == 4
        assert "could not be stored" in next(iter(report.not_stored.values()))


class TestFilesReadTogether:
    """A film is read with the subtitle file beside it."""

    CUES = "1\n00:00:01,000 --> 00:00:04,000\n{}\n"

    @pytest.fixture
    def film(self, folder) -> Path:
        path = folder / "talk.mp4"
        path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        self._say(folder / "talk.srt", "The blue giraffe walks over the field.")
        return path

    def _say(self, path: Path, text: str) -> None:
        path.write_text(self.CUES.format(text), encoding="utf-8")

    def test_another_subtitle_reads_the_film_again(self, film, store) -> None:
        _build(film, store)
        assert _counts(_same(film, store)) == {"unchanged": 1}
        self._say(film.with_suffix(".srt"), "The old bridge is near the water.")
        assert _counts(_same(film, store)) == {"read_again": 1}

    def test_a_new_language_and_a_removed_file(self, film, store) -> None:
        settings = {"default_language": "tr"}
        _build(film, store, **settings)
        self._say(film.with_name("talk.tr.srt"), "The wide field is near the bridge.")
        assert _counts(_same(film, store, **settings)) == {"read_again": 1}
        film.with_suffix(".srt").unlink()
        assert _counts(_same(film, store, **settings)) == {"read_again": 1}

    def test_other_files_of_that_name_say_nothing(self, film, store) -> None:
        _build(film, store)
        film.with_suffix(".pdf").write_bytes(b"%PDF")
        film.with_name("talk2.srt").write_text("x", encoding="utf-8")
        film.with_name("talk.mkv").write_bytes(b"x")
        assert _counts(_same(film, store)) == {"unchanged": 1}

    def test_a_text_file_has_no_companion(self, folder, store) -> None:
        _build(folder / "f0.txt", store)
        self._say(folder / "f0.srt", "The blue giraffe walks.")
        assert _counts(_same(folder / "f0.txt", store)) == {"unchanged": 1}


class TestOwnCode:
    """What the user wrote has no safe name, unless it says one."""

    def _never_stored(self, folder, store, why: str, **settings) -> None:
        for expected in ("new", "read_again"):
            report = _build(folder, store, **settings).reuse
            assert _counts(report) == {expected: 4}
            assert len(report.not_stored) == 4
            assert why in next(iter(report.not_stored.values()))
        assert _pieces(store) == []

    def test_a_chunker_object(self, folder, store) -> None:
        self._never_stored(folder, store, "SentenceChunker", chunker=SentenceChunker())

    def test_a_chunker_object_with_a_fingerprint(self, folder, store) -> None:
        def make(mark):
            chunker = SentenceChunker()
            chunker.fingerprint = mark
            return chunker

        _build(folder, store, chunker=make("one"))
        assert _build(folder, store, chunker=make("one")).reuse.unchanged == 4
        assert _build(folder, store, chunker=make("two")).reuse.read_again == 4

    def test_a_registered_chunker(self, folder, store, monkeypatch) -> None:
        class Mine(SentenceChunker):
            pass

        Mine.__module__ = "my_project"
        registry.register_builtins()
        monkeypatch.setattr(registry, "_chunkers", dict(registry._chunkers))
        registry.register_chunker("mine", Mine)
        self._never_stored(folder, store, "your own class", chunker="mine")
        Mine.fingerprint = "one"
        _build(folder, store, chunker="mine")
        assert _build(folder, store, chunker="mine").reuse.unchanged == 4
        Mine.fingerprint = "two"
        assert _build(folder, store, chunker="mine").reuse.read_again == 4

    @pytest.mark.parametrize("name", ["reader_factory", "chunker_factory", "filter_factory"])
    def test_a_factory(self, folder, store, name) -> None:
        from .._base import DefaultFilter

        def factory(*args, **kwargs):
            if name == "reader_factory":
                return DocumentReader.create(*args, **kwargs)
            return SentenceChunker() if name == "chunker_factory" else DefaultFilter()

        factories = BuilderFactories(**{name: factory})
        self._never_stored(folder, store, name, factories=factories)
        factory.fingerprint = "one"
        _build(folder, store, factories=factories)
        assert _build(folder, store, factories=factories).reuse.unchanged == 4

    def test_a_factory_of_a_later_stage(self, folder, store) -> None:
        factories = BuilderFactories(enricher_factory=lambda: None)
        _build(folder, store, factories=factories)
        assert _build(folder, store, factories=factories).reuse.unchanged == 4

    def test_a_builder_class(self, folder, store) -> None:
        class Mine(CorpusBuilder):
            pass

        for expected in ("new", "read_again"):
            report = Mine(BuilderConfig(reuse_dir=store)).build(str(folder)).reuse
            assert _counts(report) == {expected: 4}
        Mine.fingerprint = "one"
        for expected in ("read_again", "unchanged"):
            report = Mine(BuilderConfig(reuse_dir=store)).build(str(folder)).reuse
            assert _counts(report) == {expected: 4}

    def test_a_reader_is_named_only_for_its_files(self, folder, store, monkeypatch) -> None:
        reader = CustomReader.register(
            name="NoteReader",
            extensions=[".note"],
            extractor=lambda path, **_: path.read_text(encoding="utf-8"),
        )
        # Its class is made in our module, but what it does is the user's.
        with pytest.raises(CanonicalError, match="your own class"):
            _reuse._class_name(CustomReader, "the reader")
        (folder / "a.note").write_text(_text(random.Random(8)), encoding="utf-8")
        with zipfile.ZipFile(folder / "b.zip", "w") as archive:
            archive.writestr("in/c.note", _text(random.Random(9)))
        _build(folder, store)
        report = _same(folder, store)
        assert _counts(report) == {"unchanged": 4, "read_again": 2}
        assert {Path(name).name for name in report.not_stored} == {"a.note", "b.zip"}
        reader.fingerprint = "one"
        _build(folder, store)
        assert _counts(_same(folder, store)) == {"unchanged": 6}

    def test_an_option_without_a_name(self, folder, store) -> None:
        settings = {
            "chunker_kwargs": {
                "backend": "custom",
                "custom_splitter": lambda text: text.split(". "),
            }
        }
        self._never_stored(folder, store, "custom_splitter", **settings)


class TestArchives:
    def test_an_archive_is_one_source(self, folder, store, reads) -> None:
        archive = folder / "a.zip"
        with zipfile.ZipFile(archive, "w") as out:
            out.writestr("in/x.txt", _text(random.Random(1)))
            out.writestr("in/y.txt", _text(random.Random(2)))
        assert _counts(_same(folder, store)) == {"new": 5}
        reads.clear()
        assert _counts(_build(folder, store).reuse) == {"unchanged": 5}
        assert reads == []
        with zipfile.ZipFile(archive, "a") as out:
            out.writestr("in/z.txt", _text(random.Random(3)))
        assert _counts(_same(folder, store)) == {"unchanged": 4, "read_again": 1}

    @pytest.mark.parametrize(
        "settings",
        [
            {"reader_kwargs": {".txt": {"encoding": "latin-1"}}},
            {"max_archive_files": 5},
            {"max_archive_bytes": 10_000},
        ],
        ids=lambda settings: "-".join(settings),
    )
    def test_settings_of_its_members_count(self, folder, store, settings) -> None:
        with zipfile.ZipFile(folder / "a.zip", "w") as out:
            out.writestr("in/x.txt", _text(random.Random(1)))
        _build(folder / "a.zip", store)
        assert _counts(_same(folder / "a.zip", store, **settings)) == {"read_again": 1}


class TestDamagedStore:
    @pytest.mark.parametrize(
        ("book", "said"),
        [
            (b"", "damaged"),
            (b'{"format": "scikitplot-corpus-reuse", "vers', "damaged"),
            (b"\xff\xfe", "damaged"),
            (b"[]", "damaged"),
            (b'{"format": "other"}', "damaged"),
            (b"[" * 200_000, "damaged"),
            (b'{"format": "scikitplot-corpus-reuse", "version": 2}', "of another version"),
            (b'{"format": "scikitplot-corpus-reuse", "version": 1}', "damaged"),
            (
                b'{"format": "scikitplot-corpus-reuse", "version": 1,'
                b' "environment": {}, "sources": {"a": 1}}',
                "damaged",
            ),
        ],
    )
    def test_the_book(self, folder, store, reads, book, said) -> None:
        _build(folder, store)
        (store / "corpus-reuse.json").write_bytes(book)
        reads.clear()
        report = _build(folder, store).reuse
        assert len(reads) == 4  # nothing is taken from a store in doubt
        assert said in report.notice
        assert said in report.summary()
        assert _same(folder, store).notice == ""
        assert _counts(_same(folder, store)) == {"unchanged": 4}

    @pytest.mark.parametrize(
        "key", ["../../victim", "x" * 64, "A" * 64, "a" * 64 + "\n", 7, int("1" * 64), None]
    )
    def test_a_key_that_is_a_path(self, folder, store, tmp_path, key) -> None:
        """The book of a stranger must not delete a file of the user."""
        _build(folder, store)
        victim = tmp_path / "victim.json"
        victim.write_text("mine", encoding="utf-8")
        place = store / "corpus-reuse.json"
        book = json.loads(place.read_bytes())
        gone = _reuse._absolute(folder / "gone.txt")
        book["sources"][gone] = {"key": key}
        place.write_text(json.dumps(book), encoding="utf-8")
        assert "damaged" in _build(folder, store).reuse.notice
        assert victim.read_text(encoding="utf-8") == "mine"

    @pytest.mark.parametrize(
        "damage",
        [
            lambda data: data[:-20],
            lambda data: data.replace(b"giraffe", b"elephant").replace(b"the", b"THE"),
            lambda data: b"",
            lambda data: b"[1]\n[]",
            lambda data: b"\xff" + data,
            lambda data: b"[" * 200_000,
            lambda data: data.replace(b'"version": 1', b'"version": 2', 1),
            lambda data: data.partition(b"\n")[0],
        ],
        ids=["short", "text", "empty", "list", "bytes", "deep", "version", "head"],
    )
    def test_a_pieces_file(self, folder, store, damage) -> None:
        _build(folder, store)
        place = _pieces(store)[0]
        place.write_bytes(damage(place.read_bytes()))
        assert _counts(_same(folder, store)) == {"unchanged": 3, "read_again": 1}
        assert _counts(_same(folder, store)) == {"unchanged": 4}

    def test_a_pieces_file_with_the_name_of_another(self, folder, store) -> None:
        _build(folder, store)
        one, two = _pieces(store)[:2]
        shutil.copy(one, two)
        assert _counts(_same(folder, store)) == {"unchanged": 3, "read_again": 1}

    def test_a_pieces_file_with_an_unknown_document(self, folder, store) -> None:
        """A right hash over a wrong document is damage too."""
        _build(folder, store)
        place = _pieces(store)[0]
        key, body = place.stem, b'[{"doc_id": "x"}]'
        head = json.dumps(SourceStore._header(key, body, 0)).encode("ascii")
        place.write_bytes(head + b"\n" + body)
        assert _counts(_same(folder, store)) == {"unchanged": 3, "read_again": 1}


class TestTheFolder:
    def test_nothing_is_written_unless_asked(self, folder, tmp_path) -> None:
        result = _build(folder)
        assert result.reuse is None
        assert "Reuse" not in result.summary()
        assert [path.name for path in tmp_path.iterdir()] == ["docs"]

    def test_the_summary_tells_it(self, folder, store) -> None:
        assert "Reuse:      4 files: 4 new" in _build(folder, store).summary()

    def test_pieces_that_nobody_uses_are_deleted(self, folder, store) -> None:
        _build(folder, store)
        first = _pieces(store)
        assert len(first) == 4
        _build(folder, store, chunker="paragraph")
        assert len(_pieces(store)) == 4
        assert not set(first) & set(_pieces(store))
        (folder / "f0.txt").unlink()
        _build(folder, store, chunker="paragraph")
        assert len(_pieces(store)) == 3

    def test_pieces_of_two_paths_stay_for_the_other(self, folder, store) -> None:
        (folder / "sub").mkdir()
        twin = folder / "sub" / "f0.txt"
        shutil.copy(folder / "f0.txt", twin)
        _build(folder, store)
        assert len(_pieces(store)) == 4
        twin.unlink()
        assert _counts(_same(folder, store)) == {"unchanged": 4, "removed": 1}
        assert len(_pieces(store)) == 4

    def test_the_book_says_what_came_out(self, folder, store) -> None:
        result = _build(folder, store)
        book = json.loads((store / "corpus-reuse.json").read_bytes())
        entry = book["sources"][_reuse._absolute(folder / "f0.txt")]
        path = folder / "f0.txt"
        names = [document.input_path for document in result.documents]
        assert entry["size"] == path.stat().st_size
        assert entry["sha256"] == _reuse._file_digest(path)
        assert entry["pieces"] == names.count("f0.txt")
        assert (store / "pieces" / entry["key"][:2] / f"{entry['key']}.json").is_file()

    def test_several_workers(self, folder, store) -> None:
        for number in range(20):
            text = _text(random.Random(number)) + " Too short."
            (folder / f"w{number}.txt").write_text(text, encoding="utf-8")
        settings = {"filter_kwargs": {"min_words": 5}, "max_workers": 4}
        full = _view(_build(folder, filter_kwargs={"min_words": 5}))
        for expected in ("new", "unchanged"):
            result = _build(folder, store, **settings)
            view = _view(result)
            # Several workers give the files in the order they are done.
            assert sorted(d["doc_id"] for d in view[0]) == sorted(
                d["doc_id"] for d in full[0]
            )
            assert view[1:] == full[1:]
            assert _counts(result.reuse) == {expected: 24}
        assert full[3] > 0

    def test_two_builds_at_the_same_time(self, folder, store) -> None:
        for number in range(12):
            text = _text(random.Random(number))
            (folder / f"w{number}.txt").write_text(text, encoding="utf-8")
        full, views, errors = _view(_build(folder)), [], []
        start = threading.Barrier(4)

        def work(chunker: str) -> None:
            try:
                start.wait()
                for _ in range(3):
                    views.append((chunker, _view(_build(folder, store, chunker=chunker))))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        kinds = ("sentence", "paragraph", "sentence", "paragraph")
        threads = [threading.Thread(target=work, args=(kind,)) for kind in kinds]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        other = _view(_build(folder, chunker="paragraph"))
        assert len(views) == 12
        for chunker, view in views:
            assert view == (full if chunker == "sentence" else other)
        assert not list(store.rglob("*.tmp"))

    def test_two_builds_on_one_builder(self, store, tmp_path) -> None:
        """What the store keeps of a file is of that file, not of the other."""
        folders = [tmp_path / name for name in ("a", "b")]
        for index, folder in enumerate(folders):
            folder.mkdir()
            for number in range(25):
                text = _text(random.Random(number)) + " Too short." * (index * 3 + 1)
                (folder / f"{index}{number}.txt").write_text(text, encoding="utf-8")
        builder = CorpusBuilder(BuilderConfig(reuse_dir=store))
        start = threading.Barrier(2)

        def work(folder: Path) -> None:
            start.wait()
            builder.build(str(folder))

        threads = [threading.Thread(target=work, args=(f,)) for f in folders]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for folder in folders:
            result = _build(folder, store)
            assert result.reuse.unchanged == 25
            assert result.n_filtered > 0
            assert _view(result) == _view(_build(folder))

    def test_a_build_inside_of_a_reader(self, folder, store, tmp_path) -> None:
        """A note belongs to the source that is read, also when builds nest."""
        inner = tmp_path / "inner"
        inner.mkdir()
        (inner / "bad.zip").write_bytes(b"PK no archive")
        (inner / "a.txt").write_text("No. " + _text(random.Random(3)), encoding="utf-8")

        def factory(source, **kwargs):
            if Path(source).name == "f0.txt":
                _build(inner, tmp_path / "other")
            return DocumentReader.create(source, **kwargs)

        factory.fingerprint = "one"
        factories = BuilderFactories(reader_factory=factory)
        with open(folder / "f0.txt", "a", encoding="utf-8") as stream:
            stream.write(" No. ")
        full = _view(_build(folder))
        assert full[3] > 0
        for expected in ("new", "unchanged"):
            result = _build(folder, store, factories=factories)
            assert _counts(result.reuse) == {expected: 4}
            assert _view(result) == full

    def test_the_book_keeps_what_another_build_wrote(self, folder, store, tmp_path) -> None:
        other = tmp_path / "other"
        other.mkdir()
        (other / "o.txt").write_text(_text(random.Random(5)), encoding="utf-8")
        early = SourceStore(store, [folder])
        _build(other, store)
        early.finish()
        book = json.loads((store / "corpus-reuse.json").read_bytes())
        assert list(book["sources"]) == [_reuse._absolute(other / "o.txt")]
        assert _counts(_build(other, store).reuse) == {"unchanged": 1}

    def test_add_uses_it_too(self, folder, store, tmp_path, reads) -> None:
        other = tmp_path / "other"
        other.mkdir()
        (other / "o.txt").write_text(_text(random.Random(5)), encoding="utf-8")
        for expected in ("new", "unchanged"):
            builder = CorpusBuilder(BuilderConfig(reuse_dir=store))
            assert _counts(builder.build(str(folder)).reuse) == {expected: 4}
            result = builder.add(str(other))
            assert _counts(result.reuse) == {expected: 1}
            assert {d.input_path for d in result.documents} >= {"f0.txt", "o.txt"}
        assert len(reads) == 5

    def test_time_ordered_names_are_new_on_every_build(self, folder, store) -> None:
        one, two = (_build(folder, store, doc_id_scheme="uuid7") for _ in range(2))
        assert _counts(two.reuse) == {"unchanged": 4}
        assert [d.text for d in one.documents] == [d.text for d in two.documents]
        assert not {d.doc_id for d in one.documents} & {d.doc_id for d in two.documents}


class TestPieces:
    """What is written comes back, or is not written."""

    def _through(self, tmp_path, documents):
        path = tmp_path / "a.txt"
        path.write_text("x", encoding="utf-8")
        for _ in range(2):
            store = SourceStore(tmp_path / "store", [path])
            result = store.documents(path, dict, lambda: (documents, 3, None))
            report = store.finish()
        assert result == (documents, 3)
        return result[0], report

    def test_every_field_comes_back(self, tmp_path) -> None:
        values = {
            "source_title": "T", "language": "en", "page_number": 3, "act": 1,
            "bbox": (0.5, 1.0, 2.0, 3.0), "raw_shape": (1, 2), "raw_dtype": "uint8",
            "confidence": 0.1 + 0.2, "timecode_start": 1e-9, "tokens": ["a", "\u2028"],
            "is_mixed_script": False, "char_start": 0, "raw_text": "",
            "metadata": {"n": 1, "f": 1.0, "deep": {"list": [1, None, "ğ"]}},
        }  # fmt: skip
        document = CorpusDocument.create("a.txt", 0, "Çok güzel \U0001f992 text.", **values)
        (back,), report = self._through(tmp_path, [document])
        assert _counts(report) == {"unchanged": 1}
        for field in dataclasses.fields(CorpusDocument):
            before, after = getattr(document, field.name), getattr(back, field.name)
            assert (type(after), after) == (type(before), before), field.name

    @pytest.mark.parametrize(
        "changes",
        [
            {"raw_bytes": b"JPEG"},
            {"raw_tensor": object()},
            {"embedding": [0.1, 0.2]},
            {"metadata": {"size": (1, 2)}},
            {"metadata": {1: "one"}},
            {"metadata": {"ratio": float("nan")}},
            {"metadata": {"ratio": float("inf")}},
            {"metadata": {"path": Path("a")}},
            {"metadata": {"text": "\ud800"}},
        ],
        ids=["bytes", "tensor", "vector", "tuple", "key", "nan", "inf", "object", "surrogate"],
    )
    def test_what_json_loses_is_not_stored(self, tmp_path, changes) -> None:
        document = CorpusDocument.create("a.txt", 0, "Some text.").replace(**changes)
        (back,), report = self._through(tmp_path, [document])
        assert back is document
        assert _counts(report) == {"read_again": 1}
        assert "its pieces hold" in next(iter(report.not_stored.values()))


@pytest.mark.parametrize(
    ("report", "line"),
    [
        (ReuseReport(), "0 files: nothing to do"),
        (ReuseReport(unchanged=1), "1 file: 1 unchanged"),
        (
            ReuseReport(unchanged=298, read_again=1, failed=1, removed=1),
            "300 files: 298 unchanged, 1 read again, 1 failed, 1 removed",
        ),
        (
            ReuseReport(new=2, not_stored={"a": "b"}, notice="why"),
            "2 files: 2 new, 1 not stored (why)",
        ),
    ],
)
def test_the_line_of_a_report(report, line) -> None:
    assert report.summary() == line
