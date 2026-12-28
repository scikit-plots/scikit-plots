# corpus/tests/test__archive_complete.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
An archive that lost members is refused, never read in part
============================================================

``tarfile`` and ``zipfile`` end the list of members without an error when it is
damaged. Every way into the corpus that lists an archive must say so.

Run with::

    pytest scikitplot/corpus/tests/test__archive_complete.py -v
"""

from __future__ import annotations

import bz2
import gzip
import io
import logging
import lzma
import struct
import tarfile
import zipfile
from pathlib import Path

import pytest

from .. import _archive_handler
from .._archive_handler import CompleteTarInfo, extract_archive, zip_members
from .._base import DocumentReader
from .._corpus_builder import BuilderConfig, CorpusBuilder
from .._readers import ALTOReader, OfficeReader, TarReader, ZipReader

TEXT = b"some words of text here\n" * 5
NAMES = ("a.txt", "b.txt", "c.txt")
BLOCK = tarfile.BLOCKSIZE
#: Where the three members of :func:`_tar` end: a header and a data block each.
MEMBERS_END = 3 * 2 * BLOCK
PACK = {
    ".tar": bytes,
    ".tar.gz": gzip.compress,
    ".tar.bz2": bz2.compress,
    ".tar.xz": lzma.compress,
}


def _tar(names=NAMES, text: bytes = TEXT) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name in names:
            info = tarfile.TarInfo(name)
            info.size = len(text)
            archive.addfile(info, io.BytesIO(text))
    return buffer.getvalue()


def _zip(parts=None, comment: bytes = b"") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.comment = comment
        for name, text in (parts or dict.fromkeys(NAMES, TEXT)).items():
            archive.writestr(name, text)
    return buffer.getvalue()


def _entries(data: bytes) -> list[int]:
    """Where each entry of the list of members of a zip begins."""
    return [i for i in range(len(data)) if data.startswith(b"PK\x01\x02", i)]


def _lose(data: bytes, name: str) -> bytes:
    """Let the comment of the entry before *name* take the entry of *name*."""
    entries = _entries(data)
    at = next(
        i for i, e in enumerate(entries) if data.startswith(name.encode(), e + 46)
    )
    end = entries[at + 1] if at + 1 < len(entries) else data.rindex(b"PK\x05\x06")
    damaged = bytearray(data)
    struct.pack_into("<H", damaged, entries[at - 1] + 32, end - entries[at])
    return bytes(damaged)


def _read(path: Path, folder: Path) -> list[str]:
    reader = DocumentReader.create(path)
    return [Path(chunk["input_path"]).name for chunk in reader.get_raw_chunks()]


def _extract(path: Path, folder: Path) -> list[str]:
    return [file.name for file in extract_archive(path, folder / "out")]


WAYS = pytest.mark.parametrize("way", [_read, _extract])


def _refused(way, path: Path, folder: Path, reader: str) -> str:
    """The message of the refusal, which names who refuses and which file."""
    who = reader if way is _read else "extract_archive"
    with pytest.raises(ValueError, match="is damaged") as caught:
        way(path, folder)
    assert str(caught.value).startswith(f"{who}: {path.name!r} is damaged: ")
    return str(caught.value)


class TestTar:
    @WAYS
    @pytest.mark.parametrize("suffix", PACK)
    @pytest.mark.parametrize(
        "cut",
        [
            pytest.param(2 * BLOCK, id="before a header"),
            pytest.param(2 * BLOCK + 100, id="inside a header"),
            pytest.param(3 * BLOCK - 1, id="last byte of a header"),
            pytest.param(3 * BLOCK + 10, id="inside a file"),
            pytest.param(MEMBERS_END, id="before the closing block"),
            pytest.param(MEMBERS_END + BLOCK - 1, id="inside the closing block"),
        ],
    )
    def test_a_cut_tar_is_refused(self, tmp_path, way, suffix, cut):
        path = tmp_path / f"three{suffix}"
        path.write_bytes(PACK[suffix](_tar()[:cut]))
        _refused(way, path, tmp_path, "TarReader")

    @WAYS
    @pytest.mark.parametrize("suffix", PACK)
    def test_a_header_with_one_wrong_bit_is_refused(self, tmp_path, way, suffix):
        data = bytearray(_tar())
        data[2 * BLOCK] ^= 1
        path = tmp_path / f"three{suffix}"
        path.write_bytes(PACK[suffix](bytes(data)))
        assert "bad checksum" in _refused(way, path, tmp_path, "TarReader")

    def test_the_message_says_what_to_look_at(self, tmp_path):
        path = tmp_path / "three.tar"
        path.write_bytes(_tar()[: 2 * BLOCK])
        message = _refused(_read, path, tmp_path, "TarReader")
        assert "without a closing block" in message
        assert "downloaded or copied completely?" in message

    def test_no_cut_is_read_in_part(self, tmp_path):
        data, path = _tar(), tmp_path / "three.tar"
        for cut in range(1, MEMBERS_END + BLOCK, 13):
            path.write_bytes(data[:cut])
            with pytest.raises(ValueError):
                _read(path, tmp_path)
        for cut in (MEMBERS_END + BLOCK, MEMBERS_END + BLOCK + 1, len(data) - 1):
            path.write_bytes(data[:cut])
            assert _read(path, tmp_path) == list(NAMES)

    @WAYS
    @pytest.mark.parametrize("suffix", PACK)
    @pytest.mark.parametrize(
        ("data", "names"),
        [
            pytest.param(_tar(()), (), id="no member"),
            pytest.param(_tar()[: MEMBERS_END + BLOCK], NAMES, id="one block"),
            pytest.param(_tar() + bytes(40 * BLOCK), NAMES, id="many blocks"),
            pytest.param(_tar() + b"signature", NAMES, id="bytes behind"),
            pytest.param(_tar() + _tar(("d.txt",)), NAMES, id="a tar behind"),
            pytest.param(_tar(("x" * 300 + ".txt",)), ("x" * 300 + ".txt",), id="long"),
        ],
    )
    def test_a_whole_tar_is_listed_as_before(self, suffix, data, names, way, tmp_path):
        path = tmp_path / f"whole{suffix}"
        path.write_bytes(PACK[suffix](data))
        if names and len(names[0]) > 255:  # no file system holds this name
            with tarfile.open(path, tarinfo=CompleteTarInfo) as archive:
                assert archive.getnames() == list(names)
        else:
            assert way(path, tmp_path) == list(names)

    @pytest.mark.parametrize("data", [b"", b"no tar", b"no tar" * 200])
    def test_a_file_that_is_no_tar_is_not_called_damaged(self, tmp_path, data):
        path, told = tmp_path / "text.tar", []
        path.write_bytes(data)
        for kind in (tarfile.TarInfo, CompleteTarInfo):
            with pytest.raises(tarfile.ReadError) as caught:
                tarfile.open(path, tarinfo=kind)
            told.append(str(caught.value))
        assert told[0] == told[1]
        with pytest.raises(tarfile.ReadError) as caught:
            extract_archive(path, tmp_path / "out")
        assert "closing block" not in str(caught.value)

    def test_the_check_reads_no_byte_more(self):
        class Counting(io.BytesIO):
            taken = 0

            def read(self, size=-1):
                data = super().read(size)
                self.taken += len(data)
                return data

        taken = []
        for kind in (tarfile.TarInfo, CompleteTarInfo):
            raw = Counting(_tar(text=b"x" * 3_000_000))
            with tarfile.open(fileobj=raw, mode="r:", tarinfo=kind) as archive:
                assert archive.getnames() == list(NAMES)
            taken.append(raw.taken)
        assert taken[0] == taken[1] < 10_000


class TestZip:
    @WAYS
    @pytest.mark.parametrize("name", NAMES[1:])
    @pytest.mark.parametrize("comment", [b"", b"x" * 65_535], ids=["plain", "comment"])
    def test_a_lost_member_is_refused(self, tmp_path, way, name, comment):
        path = tmp_path / "three.zip"
        path.write_bytes(_lose(_zip(comment=comment), name))
        message = _refused(way, path, tmp_path, "ZipReader")
        assert "states 3 members, its list has 2" in message
        assert "downloaded or copied completely?" in message

    @WAYS
    @pytest.mark.parametrize("stated", [0, 2, 4, 0xFFFF])
    def test_a_wrong_number_is_refused(self, tmp_path, way, stated):
        data = bytearray(_zip())
        struct.pack_into("<H", data, len(data) - 12, stated)
        path = tmp_path / "three.zip"
        path.write_bytes(data)
        message = _refused(way, path, tmp_path, "ZipReader")
        assert f"states {stated:,} members, its list has 3" in message

    @WAYS
    @pytest.mark.parametrize(
        "data",
        [
            pytest.param(_zip(), id="plain"),
            pytest.param(_zip(comment=b"about this file"), id="comment"),
            pytest.param(_zip(comment=b"x" * 65_535), id="longest comment"),
            pytest.param(b"#!/bin/sh\n" * 20_000 + _zip(), id="something before"),
        ],
    )
    def test_a_whole_zip_is_read_as_before(self, tmp_path, way, data):
        path = tmp_path / "three.zip"
        path.write_bytes(data)
        assert way(path, tmp_path) == list(NAMES)

    @WAYS
    def test_an_empty_zip_is_whole(self, tmp_path, way):
        path = tmp_path / "none.zip"
        with zipfile.ZipFile(path, "w"):
            pass
        assert way(path, tmp_path) == []

    @WAYS
    def test_the_end_may_hold_its_own_signature(self, tmp_path, way):
        # The list begins at byte 0x06054B50 of what this was cut from, so these
        # four bytes stand inside the end record too.
        data = bytearray(_zip())
        end = len(data) - 22
        begin = struct.unpack_from("<I", data, end + 16)[0]
        moved = int.from_bytes(b"PK\x05\x06", "little")
        for entry in _entries(data):
            offset = struct.unpack_from("<I", data, entry + 42)[0]
            struct.pack_into("<I", data, entry + 42, offset + moved - begin)
        struct.pack_into("<I", data, end + 16, moved)
        path = tmp_path / "three.zip"
        path.write_bytes(data)
        assert way(path, tmp_path) == list(NAMES)

    @WAYS
    @pytest.mark.parametrize("before", [b"", b"MZ" * 500], ids=["alone", "behind"])
    def test_a_small_zip64(self, tmp_path, way, before):
        # Some programs write the large record for few members too.
        plain = _zip()
        end = len(plain) - 22
        count, _, size, begin = struct.unpack_from("<HHII", plain, end + 8)
        record = struct.pack(
            "<4sQHHIIQQQQ", b"PK\x06\x06", 44, 45, 45, 0, 0, count, count, size, begin
        )
        locator = struct.pack("<4sIQI", b"PK\x06\x07", 0, end, 1)
        tail = bytearray(plain[end:])
        struct.pack_into("<HH", tail, 8, 0xFFFF, 0xFFFF)
        path = tmp_path / "three.zip"
        path.write_bytes(before + plain[:end] + record + locator + tail)
        assert way(path, tmp_path) == list(NAMES)
        path.write_bytes(
            before + _lose(plain, "b.txt")[:end] + record + locator + tail
        )
        _refused(way, path, tmp_path, "ZipReader")

    @pytest.mark.parametrize(
        ("optional", "pointer", "stated"),
        [
            pytest.param(b"", 0, 7, id="right before the locator"),
            pytest.param(b"optional fields", 0, 7, id="where the locator says"),
            pytest.param(b"optional fields", 2**64 - 1, 0xFFFF, id="nowhere"),
        ],
    )
    def test_where_the_large_number_stands(self, tmp_path, optional, pointer, stated):
        record = b"PK\x06\x06" + bytes(28) + struct.pack("<Q", 7) + bytes(16)
        locator = struct.pack("<4sIQI", b"PK\x06\x07", 0, pointer, 1)
        end = b"PK\x05\x06" + bytes(4) + b"\xff" * 4 + bytes(10)
        path = tmp_path / "end.zip"
        path.write_bytes(record + optional + locator + end)
        assert _archive_handler._stated_members(path) == stated
        # Without a locator ``zipfile`` does not take the record either.
        path.write_bytes(record + b"xxxx" + locator[4:] + end)
        assert _archive_handler._stated_members(path) == 0xFFFF
        path.write_bytes(end)  # no room for a record before it
        assert _archive_handler._stated_members(path) == 0xFFFF

    def test_as_many_members_as_the_number_can_count_and_more(self, tmp_path):
        path = tmp_path / "many.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for number in range(65_535):
                archive.writestr(f"{number}", b"")
        with zipfile.ZipFile(path) as archive:
            assert len(zip_members(archive, path, "x")) == 65_535
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("one more", b"")
        with zipfile.ZipFile(path) as archive:
            assert len(zip_members(archive, path, "x")) == 65_536
        # Programs without the large record let the number begin again at 0.
        data = path.read_bytes()
        end = bytearray(data[-22:])
        struct.pack_into("<HH", end, 8, 0, 0)
        path.write_bytes(data[: -22 - 20 - 56] + end)
        with zipfile.ZipFile(path) as archive:
            assert len(zip_members(archive, path, "x")) == 65_536

    def test_the_check_reads_only_the_end(self, tmp_path, monkeypatch):
        path, taken = tmp_path / "large.zip", []
        path.write_bytes(_zip({"a.txt": b"x" * 3_000_000}))

        class Counting(io.FileIO):
            def read(self, size=-1):
                data = super().read(size)
                taken.append(len(data))
                return data

        monkeypatch.setattr(
            _archive_handler, "open", lambda p, mode: Counting(p, "r"), raising=False
        )
        with zipfile.ZipFile(path) as archive:
            zip_members(archive, path, "x")
        assert 0 < sum(taken) < 70_000


class TestNothingIsHandedOut:
    @pytest.mark.parametrize(
        ("name", "data"),
        [
            *((f"x{suffix}", PACK[suffix](_tar()[: 4 * BLOCK])) for suffix in PACK),
            ("x.zip", _lose(_zip(), "c.txt")),
        ],
    )
    def test_no_text_comes_out_before_the_error(self, tmp_path, name, data):
        path = tmp_path / name
        path.write_bytes(data)
        chunks = DocumentReader.create(path).get_raw_chunks()
        with pytest.raises(ValueError, match="is damaged"):
            next(chunks)

    @pytest.mark.parametrize(
        ("name", "data"),
        [("x.tar", _tar()[: 4 * BLOCK]), ("x.zip", _lose(_zip(), "c.txt"))],
    )
    def test_nothing_is_left_on_the_disk(self, tmp_path, name, data):
        (tmp_path / name).write_bytes(data)
        with pytest.raises(ValueError, match="is damaged"):
            extract_archive(tmp_path / name, tmp_path / "out")
        assert [file.name for file in tmp_path.iterdir()] == [name]


class TestWhoElseListsAZip:
    def test_the_alto_reader(self, tmp_path):
        page = (
            "<alto><Layout><Page><PrintSpace><TextBlock><TextLine>"
            '<String CONTENT="page{}"/>'
            "</TextLine></TextBlock></PrintSpace></Page></Layout></alto>"
        )
        whole = _zip({f"p{n}.xml": page.format(n) for n in range(3)})
        path = tmp_path / "pages.zip"
        path.write_bytes(whole)
        chunks = list(ALTOReader(input_path=path).get_raw_chunks())
        assert [chunk["text"] for chunk in chunks] == ["page0", "page1", "page2"]
        path.write_bytes(_lose(whole, "p1.xml"))
        with pytest.raises(ValueError, match=r"^ALTOReader: 'pages\.zip' is damaged"):
            next(ALTOReader(input_path=path).get_raw_chunks())

    def test_the_office_reader(self, tmp_path):
        pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
        rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"

        def rels(*targets):
            found = "".join(
                f'<Relationship Id="r{n}" Type="{rel}/{kind}" Target="{target}"/>'
                for n, (kind, target) in enumerate(targets)
            )
            return f'<Relationships xmlns="{pkg}">{found}</Relationships>'

        parts = {
            "_rels/.rels": rels(("officeDocument", "xl/workbook.xml")),
            "xl/workbook.xml": f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
            + "".join(
                f'<sheet name="s{n}" sheetId="{n + 1}" r:id="r{n}"/>' for n in range(3)
            )
            + "</sheets></workbook>",
            "xl/_rels/workbook.xml.rels": rels(
                *(("worksheet", f"worksheets/s{n}.xml") for n in range(3))
            ),
        }
        for n in range(3):
            parts[f"xl/worksheets/s{n}.xml"] = (
                f'<worksheet xmlns="{main}"><sheetData><row r="1"><c r="A1"'
                f' t="inlineStr"><is><t>sheet {n}</t></is></c></row></sheetData>'
                "</worksheet>"
            )
        path = tmp_path / "book.xlsx"
        path.write_bytes(_zip(parts))
        text = " ".join(c["text"] for c in OfficeReader(path).get_raw_chunks())
        assert all(f"sheet {n}" in text for n in range(3))
        path.write_bytes(_lose(_zip(parts), "xl/worksheets/s1.xml"))
        with pytest.raises(ValueError, match=r"^OfficeReader: 'book\.xlsx' is damaged"):
            next(OfficeReader(path).get_raw_chunks())


class TestTheUserIsTold:
    @pytest.mark.parametrize(
        ("inner", "data", "reader"),
        [
            ("cut.tar", _tar()[: 2 * BLOCK], "TarReader"),
            ("bad.zip", _lose(_zip(), "b.txt"), "ZipReader"),
        ],
    )
    @pytest.mark.parametrize("outer", ["outer.zip", "outer.tar"])
    def test_an_archive_in_an_archive(
        self, tmp_path, caplog, inner, data, reader, outer
    ):
        path = tmp_path / outer
        if outer.endswith(".zip"):
            path.write_bytes(_zip({inner: data, "good.txt": TEXT}))
        else:
            with tarfile.open(path, "w") as archive:
                for name, text in ((inner, data), ("good.txt", TEXT)):
                    info = tarfile.TarInfo(name)
                    info.size = len(text)
                    archive.addfile(info, io.BytesIO(text))
        found = DocumentReader.create(path)
        assert isinstance(found, (TarReader, ZipReader))
        with caplog.at_level(logging.WARNING):
            chunks = list(found.get_raw_chunks())
        assert [Path(chunk["input_path"]).name for chunk in chunks] == ["good.txt"]
        assert "1 read, 0 empty, 1 skipped (1 error)" in found.coverage.summary()
        assert f"{reader}: {inner!r} is damaged" in caplog.text

    @pytest.mark.parametrize("workers", [1, 4])
    @pytest.mark.parametrize(
        ("name", "data"),
        [("cut.tar", _tar()[: 2 * BLOCK]), ("bad.zip", _lose(_zip(), "b.txt"))],
    )
    def test_the_builder_goes_on_and_names_the_archive(
        self, tmp_path, workers, name, data
    ):
        for number in range(5):
            (tmp_path / f"good{number}.txt").write_bytes(TEXT)
        (tmp_path / name).write_bytes(data)
        with CorpusBuilder(BuilderConfig(max_workers=workers)) as builder:
            result = builder.build(tmp_path)
        read = {Path(document.input_path).name for document in result.documents}
        assert read == {f"good{number}.txt" for number in range(5)}
        assert [Path(error.source_id).name for error in result.errors] == [name]
        assert f"{name!r} is damaged" in result.errors[0].message
