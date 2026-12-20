"""
Tests for archive readers and companion files (CX-55).

A video or audio member's reader reads the subtitle or transcript file
stored beside it (``clip.mp4`` with ``clip.srt``). The same files must give
the same chunks from a folder, a zip and a tar, whatever order the archiving
tool stored them in. Every archive member is extracted before any is read.
"""

from __future__ import annotations

import io
import tarfile
import zipfile

import pytest

from ... import _readers  # noqa: F401  (registers every reader)
from ..._base import DocumentReader
from .._tar import TarReader
from .._zip import ArchiveBudgetError, ZipReader

_SRT = b"1\n00:00:00,000 --> 00:00:02,000\nThe subtitle cue.\n"
_VTT = b"WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nThe transcript cue.\n"

#: Media and companion pairs, stored media first. Each companion sorts after
#: its media file (``.mp4`` < ``.srt``, ``.mp3`` < ``.vtt``): the order that
#: lost the text.
_SETS = {
    "video": [("clip.mp4", b"\x00" * 64), ("clip.srt", _SRT)],
    "audio": [("song.mp3", b"\x00" * 64), ("song.vtt", _VTT)],
    "nested-folder": [("talks/a.mp4", b"\x00" * 64), ("talks/a.srt", _SRT)],
}


def _zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members:
            zf.writestr(name, data)
    return path


def _tar(path, members):
    with tarfile.open(path, "w") as tf:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def _texts(chunks, prefix):
    """``(member, text)`` per chunk, *prefix* (``archive/``) removed."""
    return [(c["input_path"][len(prefix) :], c["text"]) for c in chunks]


def _from_folder(folder, members):
    """The chunks each file gives when read from *folder*, in natural order."""
    for name, data in members:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
    out = []
    for name in sorted(name for name, _ in members):
        reader = DocumentReader.create(folder / name, filename_override=name)
        out += [(name, c["text"]) for c in reader.get_raw_chunks()]
    return out


@pytest.mark.parametrize("kind", sorted(_SETS))
@pytest.mark.parametrize("stored", ["media-first", "companion-first"])
def test_zip_tar_and_folder_give_the_same_chunks(tmp_path, kind, stored):
    members = _SETS[kind] if stored == "media-first" else _SETS[kind][::-1]
    folder = _from_folder(tmp_path / "folder", members)
    assert any("The " in text for _, text in folder), "the companion is read"
    zip_reader = ZipReader(input_path=_zip(tmp_path / "a.zip", members))
    tar_reader = TarReader(input_path=_tar(tmp_path / "a.tar", members))
    assert _texts(zip_reader.get_raw_chunks(), "a.zip/") == folder
    assert _texts(tar_reader.get_raw_chunks(), "a.tar/") == folder
    assert zip_reader.coverage.read == tar_reader.coverage.read == 2
    assert zip_reader.coverage.empty == tar_reader.coverage.empty == 0


def test_the_video_member_gives_its_subtitle_text(tmp_path):
    """The reported case: the video was empty before its subtitle was extracted."""
    path = _zip(tmp_path / "a.zip", _SETS["video"])
    reader = ZipReader(input_path=path)
    chunks = {c["input_path"]: c["text"] for c in reader.get_raw_chunks()}
    assert "The subtitle cue." in chunks["a.zip/clip.mp4"]
    assert (reader.coverage.read, reader.coverage.empty) == (2, 0)


def test_the_last_copy_of_a_name_wins_ignoring_case(tmp_path):
    """As in a tar: extracting every member first keeps one file per name."""
    copies = [("doc.txt", b"First copy."), ("DOC.TXT", b"Second copy."), ("doc.txt", b"Third copy.")]
    with pytest.warns(UserWarning, match="Duplicate name"):  # zipfile, when writing
        path = _zip(tmp_path / "a.zip", copies)
    reader = ZipReader(input_path=path)
    chunks = list(reader.get_raw_chunks())
    assert len(chunks) == 1 and "Third copy." in chunks[0]["text"]
    assert reader.coverage.skipped == {"duplicate": 2}


def test_truncate_keeps_the_members_extracted_before_the_limit(tmp_path):
    """The members kept are the natural-order prefix, as before (CX-41)."""
    members = [(f"p{i}.txt", f"Page {i} text.".encode() + b" " * 600) for i in (1, 2, 10, 11)]
    path = _zip(tmp_path / "a.zip", members[::-1])
    reader = ZipReader(input_path=path, max_total_bytes=1300, on_text_limit="truncate")
    kept = [c["input_path"] for c in reader.get_raw_chunks()]
    assert kept == ["a.zip/p1.txt", "a.zip/p2.txt"]
    assert reader.coverage.skipped == {"over-budget": 2}


def test_over_the_budget_without_truncate_reads_nothing(tmp_path):
    members = [("a.txt", b"x" * 900), ("b.txt", b"y" * 900)]
    reader = ZipReader(input_path=_zip(tmp_path / "a.zip", members), max_total_bytes=1000)
    seen = []
    with pytest.raises(ArchiveBudgetError, match="Possible zip bomb"):
        seen.extend(reader.get_raw_chunks())
    assert seen == []


def test_a_nested_archive_keeps_to_its_own_limit(tmp_path):
    """A small inner zip may not inflate past its own limit, even with budget left.

    The outer archive has no ratio limit, so the tree's budget is large; the
    inner archive's own limit (from its size and the default ratio) is
    4 MiB, and its two members inflate to 6 MiB. Each member is 3 MiB of
    four-byte characters, so its text stays under the inner text limit and
    only the byte limit can refuse it.
    """
    inner = tmp_path / "inner.zip"
    member = ("\U0001f600" * (3 * 1024 * 1024 // 4)).encode("utf-8")
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("a.txt", "b.txt"):
            zf.writestr(name, member)
    outer = _zip(tmp_path / "outer.zip", [("inner.zip", inner.read_bytes())])
    reader = ZipReader(input_path=outer, max_text_chars_per_byte=None)
    with pytest.raises(ArchiveBudgetError, match="b.txt.*for an archive of"):
        list(reader.get_raw_chunks())
