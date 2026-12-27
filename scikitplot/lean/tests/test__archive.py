# lean/tests/test__archive.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
The index of an archive is the index of the folder it unpacks to
================================================================

``from_archive`` and ``add_archive`` read a zip or tar without writing a
file. The index saves to the bytes ``from_folder`` gives and quotes the
same text. A member that is not a file of the project is listed with its
reason; an archive that is damaged, locked or made to fill the memory is
refused whole. Every archive is built in the test.
"""

from __future__ import annotations

import ast
import gzip
import io
import stat
import tarfile
import zipfile
from pathlib import Path

import pytest

from .. import _archive
from .._archive import Held, size_limit
from .._index import LeanIndex

#: A project with what reading can get wrong: a learned command, a hidden
#: folder, a byte-order mark, each line ending, and bytes that are no UTF-8.
FILES = {
    "proj/P.lean": b"import P.A\nimport P.Use\n",
    "proj/P/A.lean": b"\xef\xbb\xbfdef Good (n : Nat) : Prop := n = n\r\ntheorem base : 1 = 1 := rfl\r\n",
    "proj/P/Cmd.lean": b'syntax "audit_now" : command\nmacro_rules | `(audit_now) => `(#eval 1)\n',
    "proj/P/Use.lean": (
        b"import P.A\nimport P.Cmd\ntheorem uses (a b : Nat) (h : Good a) : a + b = b + a := sorry\n"
        b"audit_now\ntheorem uses' (a b c : Nat) (h : Good a) : a + b = b + a := uses a b h\n"
    ),
    "proj/P/Old.lean": b"theorem caf\xe9 : 1 = 1 := rfl\rtheorem after : 2 = 2 := rfl\r",
    "proj/.lake/packages/dep/D.lean": b"theorem dep : 1 = 1 := rfl\n",
    "proj/README.md": b"# A project\n",
}

FORMATS = ("zip", "tar", "tar.gz", "tar.bz2", "tar.xz")


def _folder(root, files=FILES):
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def _member(name, data=b"", **fields):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    for field, value in fields.items():
        setattr(info, field, value)
    return info, io.BytesIO(data)


def _tar(path, members, mode="w", **options):
    with tarfile.open(path, mode, **options) as archive:
        for info, data in members:
            archive.addfile(info, data if info.isreg() else None)
    return path


def _zip(path, members, compression=zipfile.ZIP_DEFLATED):
    """Write (name or ZipInfo, bytes) in this order, a name as often as it is given."""
    with zipfile.ZipFile(path, "w", compression) as archive:
        for name, data in members:
            archive.writestr(name, data, compress_type=compression)
    return path


def _pack(path, files=FILES, kind="zip"):
    """Write *files* as an archive of *kind*, its folders listed too, in reverse order."""
    folders = ["proj/P/"] if files is FILES else []
    stored = reversed(list(files.items()))
    if kind == "zip":
        return _zip(path, [*((name, b"") for name in folders), *stored])
    if kind != "tar":
        pytest.importorskip({"gz": "zlib", "bz2": "bz2", "xz": "lzma"}[kind[4:]])
    members = [_member(name, type=tarfile.DIRTYPE) for name in folders]
    members += [_member(name, data) for name, data in stored]
    return _tar(path, members, "w" + kind[3:].replace(".", ":"))


def _saved(index, tmp_path):
    return index.save(tmp_path / "saved.leanidx").read_bytes()


def _skipped(index):
    return [(i["file"], i["reason"]) for i in index.summary()["skipped_files"]]


# -- the same index ---------------------------------------------------------


@pytest.mark.parametrize("kind", FORMATS)
@pytest.mark.parametrize("hidden", [False, True])
def test_an_archive_gives_the_index_of_its_folder(tmp_path, kind, hidden):
    folder = LeanIndex.from_folder(_folder(tmp_path / "out"), include_hidden=hidden)
    path = _pack(tmp_path / f"p.{kind}", kind=kind)
    index = LeanIndex.from_archive(path, include_hidden=hidden)
    assert ("proj/.lake/packages/dep/D.lean" in index._labels) is hidden
    assert index.commands() == frozenset({"audit_now"})
    assert _saved(index, tmp_path) == _saved(folder, tmp_path)
    assert None not in index._digests


def test_its_reports_quote_the_source_as_those_of_the_folder(tmp_path):
    folder = LeanIndex.from_folder(_folder(tmp_path / "out"))
    index = LeanIndex.from_archive(_pack(tmp_path / "p.zip"))
    assert index.summary() == folder.summary()
    report = index.dossier("uses'")
    assert report == folder.dossier("uses'")
    assert "(h : Good a)" in report["target"]["statement"]
    assert index.discover() == folder.discover()
    near = index.near_duplicates(threshold=0.5)
    assert near == folder.near_duplicates(threshold=0.5)
    assert near["pairs"]["count"] > 0 and near["files_not_read"]["count"] == 0


def test_workers_and_options_reach_the_index(tmp_path):
    path = _pack(tmp_path / "p.zip")
    one = LeanIndex.from_archive(path, keep_shapes=True, learn_commands=False)
    two = LeanIndex.from_archive(
        path, keep_shapes=True, learn_commands=False, workers=2
    )
    assert one.commands() == frozenset() and one._keep_shapes
    assert _saved(one, tmp_path) == _saved(two, tmp_path)
    with pytest.raises(ValueError, match="visibility"):
        LeanIndex.from_archive(path, visibility="some")


def test_the_first_bytes_decide_the_format_not_the_name(tmp_path):
    want = _saved(LeanIndex.from_archive(_pack(tmp_path / "p.zip")), tmp_path)
    for kind in ("zip", "tar", "tar.gz"):
        odd = _pack(tmp_path / f"{kind}.data", kind=kind)
        assert _saved(LeanIndex.from_archive(str(odd)), tmp_path) == want
    # A plain tar whose last member is a zip still is a tar.
    inner = (tmp_path / "p.zip").read_bytes()
    both = _pack(tmp_path / "both", {"x.zip": inner, **FILES}, "tar")
    assert "proj/P/A.lean" in LeanIndex.from_archive(both)._labels


def test_an_archive_without_lean_files_gives_an_empty_index(tmp_path):
    for path in (
        _zip(tmp_path / "none.zip", []),
        _zip(tmp_path / "text.zip", [("a.txt", b"x")]),
        _tar(tmp_path / "none.tar", []),
    ):
        assert LeanIndex.from_archive(path).summary()["files"] == 0


# -- layers and refresh -----------------------------------------------------

BASE = {"B/Base.lean": b"theorem base_fact : 1 = 1 := sorry\n"}


def test_an_archive_layer_is_the_layer_of_its_folder(tmp_path):
    out = _folder(tmp_path / "out")
    base = _folder(tmp_path / "base", BASE)
    path = _pack(tmp_path / "p.tar.gz", kind="tar.gz")
    a, b = LeanIndex.from_folder(base), LeanIndex.from_folder(base)
    a.add_archive(path, name="p", source_root="proj")
    b.add_folder(out, name="p", source_root="proj")
    assert a.commands("p") == frozenset({"audit_now"}) and a.commands() == frozenset()
    assert _saved(a, tmp_path) == _saved(b, tmp_path)
    assert a.summary(layer="p") == b.summary(layer="p")


def test_a_skipped_member_of_a_layer_names_its_layer(tmp_path):
    index = LeanIndex.from_folder(_folder(tmp_path / "base", BASE))
    path = _pack(
        tmp_path / "p.zip", {"A.lean": b"theorem t : 1 = 1 := rfl\n", "../up.lean": b""}
    )
    index.add_archive(path, name="p")
    assert index._labels == ["B/Base.lean", "p:A.lean"]
    assert [i["file"] for i in index.summary(layer="p")["skipped_files"]] == [
        "p:../up.lean"
    ]
    assert index.summary(layer="")["skipped_files"] == []


def test_a_refused_layer_leaves_the_index_as_it_was(tmp_path):
    index = LeanIndex.from_folder(_folder(tmp_path / "base", BASE))
    before = _saved(index, tmp_path)
    good = _pack(tmp_path / "p.zip")
    (tmp_path / "bad.zip").write_bytes(good.read_bytes()[:-30])
    with pytest.raises(ValueError, match=r"LeanIndex\.add_archive: .*bad\.zip"):
        index.add_archive(tmp_path / "bad.zip", name="p")
    with pytest.raises(ValueError, match=r"LeanIndex\.add_archive: name must be"):
        index.add_archive(good, name="p:q")
    with pytest.raises(ValueError, match="max_files must be an int > 0"):
        index.add_archive(good, name="p", max_files=0)
    assert _saved(index, tmp_path) == before
    index.add_archive(good, name="p")
    with pytest.raises(ValueError, match=r"add_archive: a layer is already named 'p'"):
        index.add_archive(good, name="p")


def test_refresh_against_the_unpacked_folder_reads_only_what_changed(tmp_path):
    index = LeanIndex.from_archive(_pack(tmp_path / "p.zip"))
    with pytest.raises(ValueError, match="no known folder"):
        index.refresh()
    out = _folder(tmp_path / "out")
    assert index.refresh(folder=out)["files_read"] == 0
    (out / "proj/P/A.lean").write_bytes(b"def Good (n : Nat) : Prop := n = 2\n")
    report = index.refresh()  # the folder is known now
    assert report["changed"]["items"] == ["proj/P/A.lean"] and report["files_read"] == 1
    assert _saved(index, tmp_path) == _saved(LeanIndex.from_folder(out), tmp_path)


def test_an_archive_layer_is_read_again_when_a_command_below_changes(tmp_path):
    base = _folder(tmp_path / "base", BASE)
    index = LeanIndex.from_folder(base)
    index.add_archive(_pack(tmp_path / "p.zip"), name="p")
    (base / "B/Base.lean").write_bytes(b'syntax "new_one" : command\n')
    report = index.refresh()
    assert report["layers_read_again"] == ["", "p"]
    fresh = LeanIndex.from_folder(base)
    fresh.add_folder(_folder(tmp_path / "out"), name="p")
    assert _saved(index, tmp_path) == _saved(fresh, tmp_path)


# -- members that are not read ----------------------------------------------

OUTSIDE = "not a path inside the archive"
T = b"theorem t : 1 = 1 := rfl\n"


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_a_path_that_leaves_the_archive_is_listed_not_read(tmp_path, kind):
    bad = [
        "../up.lean",
        "P/../../up.lean",
        "/etc/abs.lean",
        "C:/drive.lean",
        "../n.zip",
    ]
    files = {**dict.fromkeys(bad, T), "./P//x/../In.lean": T}
    index = LeanIndex.from_archive(_pack(tmp_path / "p", files, kind))
    assert index._labels == ["P/In.lean"]
    assert _skipped(index) == [(name, OUTSIDE) for name in sorted(bad)]


def test_a_backslash_in_a_zip_is_a_folder_on_every_system(tmp_path):
    # ZipInfo() turns the separator of Windows into "/": set it afterwards.
    members = []
    for name in ("P\\A.lean", "..\\up.lean", "P\\"):
        info = zipfile.ZipInfo("x")
        info.filename = info.orig_filename = name
        members.append((info, T if name.endswith("lean") else b""))
    index = LeanIndex.from_archive(_zip(tmp_path / "p.zip", members))
    assert index._labels == ["P/A.lean"]
    assert _skipped(index) == [("../up.lean", OUTSIDE)]


def test_links_and_devices_are_listed_not_followed(tmp_path):
    tar = _tar(
        tmp_path / "p.tar",
        [
            _member("A.lean", T),
            _member("hard.lean", type=tarfile.LNKTYPE, linkname="A.lean"),
            _member("soft.lean", type=tarfile.SYMTYPE, linkname="/etc/passwd"),
            _member("pipe.lean", type=tarfile.FIFOTYPE),
            _member("Folder.lean", type=tarfile.DIRTYPE),
        ],
    )
    link = "a link; links in an archive are not followed"
    index = LeanIndex.from_archive(tar)
    assert index._labels == ["A.lean"]
    assert _skipped(index) == [
        ("hard.lean", link),
        ("pipe.lean", "not a regular file"),
        ("soft.lean", link),
    ]
    members = [("A.lean", T)]
    for name, kind in (("pipe.lean", stat.S_IFIFO), ("soft.lean", stat.S_IFLNK)):
        info = zipfile.ZipInfo(name)
        info.create_system = 3
        info.external_attr = (kind | 0o644) << 16
        members.append((info, b"/etc/passwd"))
    index = LeanIndex.from_archive(_zip(tmp_path / "p.zip", members))
    assert index._labels == ["A.lean"]
    assert _skipped(index) == [("pipe.lean", "not a regular file"), ("soft.lean", link)]


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_the_last_member_of_a_path_counts_as_when_unpacked(tmp_path, kind):
    first, last = b"theorem first : 1 = 1 := rfl\n", b"theorem last : 1 = 1 := rfl\n"
    if kind == "zip":
        with pytest.warns(UserWarning, match="Duplicate name"):
            path = _zip(tmp_path / "p", [("A.lean", first), ("A.lean", last)])
    else:
        path = _tar(
            tmp_path / "p", [_member("A.lean", first), _member("./A.lean", last)]
        )
    index = LeanIndex.from_archive(path)
    assert index.find("last") and not index.find("first")
    assert _skipped(index) == [
        ("A.lean", "a later member of the archive has the same path")
    ]


def test_a_link_that_replaces_a_file_removes_it(tmp_path):
    link = _member("A.lean", type=tarfile.SYMTYPE, linkname="B.lean")
    index = LeanIndex.from_archive(_tar(tmp_path / "p", [_member("A.lean", T), link]))
    assert index._labels == [] and len(_skipped(index)) == 2


def test_an_archive_inside_the_archive_is_listed_not_opened(tmp_path):
    inner = _pack(tmp_path / "in.zip").read_bytes()
    names = ["d/a.zip", "d/b.TAR.GZ", "d/c.tar", "d/d.txz"]
    files = {"A.lean": T, ".git/e.zip": inner, **dict.fromkeys(names, inner)}
    index = LeanIndex.from_archive(_pack(tmp_path / "p.zip", files))
    assert index._labels == ["A.lean"]
    assert _skipped(index) == [
        (name, "an archive inside the archive is not opened") for name in names
    ]


def test_what_macos_adds_to_a_zip_is_not_lean(tmp_path):
    files = {"P/A.lean": T, "__MACOSX/P/._A.lean": b"\x00\x05\x16\x07"}
    path = _pack(tmp_path / "p.zip", files)
    index = LeanIndex.from_archive(path)
    assert index._labels == ["P/A.lean"] and _skipped(index) == []
    assert len(LeanIndex.from_archive(path, include_hidden=True)._labels) == 2


@pytest.mark.parametrize("kind", ["zip", "tar.gz"])
def test_a_file_past_max_file_bytes_is_skipped_unread_as_from_a_folder(tmp_path, kind):
    files = {"A.lean": T, "Big.lean": T * 100}
    path = _pack(tmp_path / "p", files, kind)
    index = LeanIndex.from_archive(path, max_file_bytes=len(T))
    folder = LeanIndex.from_folder(
        _folder(tmp_path / "o", files), max_file_bytes=len(T)
    )
    assert _skipped(index) == [("Big.lean", f"larger than max_file_bytes={len(T)}")]
    assert _saved(index, tmp_path) == _saved(folder, tmp_path)
    assert index._paths[1].data() == b""  # never decompressed


# -- archives that are refused ----------------------------------------------


def _refused(path, match, **options):
    with pytest.raises(ValueError, match=match) as caught:
        LeanIndex.from_archive(path, **options)
    assert str(caught.value).startswith(f"LeanIndex.from_archive: {path!s} ")


def test_what_is_no_archive_is_refused_by_name(tmp_path):
    (tmp_path / "text.zip").write_bytes(b"theorem t : 1 = 1 := rfl\n" * 40)
    (tmp_path / "empty.zip").write_bytes(b"")
    (tmp_path / "A.lean.gz").write_bytes(gzip.compress(T * 100))
    for name in ("text.zip", "empty.zip", "A.lean.gz"):
        _refused(tmp_path / name, "is not a zip or tar archive")
    for path in (tmp_path, tmp_path / "missing.zip"):
        _refused(path, "is not a file")


@pytest.mark.parametrize("kind", FORMATS)
def test_an_archive_cut_short_is_refused(tmp_path, kind):
    files = {
        f"P/A{i}.lean": bytes(f"theorem t{i} : {i} = {i} := rfl\n", "ascii") * 40
        for i in range(40)
    }
    data = _pack(tmp_path / "whole", files, kind).read_bytes()
    for size in (len(data) // 3, len(data) // 2, len(data) * 3 // 4):
        path = tmp_path / f"cut{size}"
        path.write_bytes(data[:size])
        _refused(path, "is damaged")


def test_a_tar_cut_right_after_a_member_is_refused(tmp_path):
    path = _pack(tmp_path / "p.tar", {"A.lean": T, "B.lean": T}, "tar")
    path.write_bytes(path.read_bytes()[: 2 * tarfile.BLOCKSIZE])
    with tarfile.open(path) as archive:
        assert archive.getnames() == ["B.lean"]  # tarfile sees nothing wrong
    _refused(path, "stops before its end")


def test_a_broken_header_in_the_middle_is_refused_not_the_end(tmp_path):
    files = {"A.lean": T, "B.lean": T, "C.lean": T}
    path = _pack(tmp_path / "p.tar", files, "tar")
    data = bytearray(path.read_bytes())
    at = data.index(b"B.lean")
    data[at : at + 6] = b"X.lean"  # its checksum is wrong now
    path.write_bytes(data)
    _refused(path, "stops before its end")


@pytest.mark.parametrize("kind", ["zip", "tar.gz"])
def test_a_wrong_checksum_is_refused(tmp_path, kind):
    path = _pack(tmp_path / "p", {"A.lean": T}, kind)
    data = bytearray(path.read_bytes())
    at = data.index(b"PK\x01\x02") + 16 if kind == "zip" else len(data) - 8
    data[at] ^= 0xFF
    path.write_bytes(data)
    _refused(path, "is damaged")


@pytest.mark.parametrize("comment", [b"", b"c" * 0xFFFF])
def test_a_zip_that_loses_members_from_its_list_is_refused(tmp_path, comment):
    path = _pack(tmp_path / "p.zip", {f"A{i}.lean": T for i in range(3)})
    with zipfile.ZipFile(path, "a") as archive:
        archive.comment = comment
    data = bytearray(path.read_bytes())
    data[data.index(b"PK\x01\x02") + 32] = 53  # a comment as long as the next entry
    path.write_bytes(data)
    with zipfile.ZipFile(path) as archive:
        assert len(archive.namelist()) == 2  # zipfile sees nothing wrong
    _refused(path, "is damaged: it lists 2 of its 3 members")


def test_a_zip_with_a_comment_or_very_many_members_is_whole(tmp_path):
    path = _zip(tmp_path / "p.zip", [("A.lean", T)])
    with zipfile.ZipFile(path, "a") as archive:
        archive.comment = b"c" * 0xFFFF
    assert LeanIndex.from_archive(path).find("t")
    files = {f"{i}": b"" for i in range(0xFFFF + 2)}  # its count is kept elsewhere
    many = _pack(tmp_path / "many.zip", {**files, "A.lean": T})
    assert LeanIndex.from_archive(many).find("t")


def test_a_locked_archive_is_refused(tmp_path):
    path = _pack(tmp_path / "p.zip", {"A.lean": T})
    data = bytearray(path.read_bytes())
    data[data.index(b"PK\x03\x04") + 6] |= 1
    data[data.index(b"PK\x01\x02") + 8] |= 1
    path.write_bytes(data)
    _refused(path, "locked with a password")


def test_an_unknown_compression_is_refused(tmp_path):
    path = _pack(tmp_path / "p.zip", {"A.lean": T})
    data = bytearray(path.read_bytes())
    data[data.index(b"PK\x03\x04") + 8] = 98
    data[data.index(b"PK\x01\x02") + 10] = 98
    path.write_bytes(data)
    _refused(path, "cannot be read")


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_more_files_than_allowed_are_refused(tmp_path, kind):
    files = {f"A{i}.lean": T for i in range(3)}
    files.update({f"{i}.md": b"" for i in range(9)})  # other files do not count
    path = _pack(tmp_path / "p", files, kind)
    assert len(LeanIndex.from_archive(path, max_files=3)._labels) == 3
    _refused(path, "more than 2 Lean files.*max_files=", max_files=2)
    for wrong in (0, True, 2.5, None):
        with pytest.raises(ValueError, match="max_files must be an int > 0"):
            LeanIndex.from_archive(path, max_files=wrong)


def _reads(monkeypatch):
    """Record the bytes every tar read asks for."""
    asked = []
    read = _archive._TarStream.read

    def recorded(self, size):
        asked.append(size)
        return read(self, size)

    monkeypatch.setattr(_archive._TarStream, "read", recorded)
    return asked


@pytest.mark.parametrize("kind", FORMATS)
def test_members_that_unpack_to_too_much_are_refused(tmp_path, kind):
    # 6 MB of zeros in a few KB: past the 4 MiB a small archive may give.
    files = {f"A{i}.lean": bytes(1_000_000) for i in range(6)}
    if kind == "tar":  # nothing to expand: a tar is as large as its members
        path = _pack(tmp_path / "p", files, kind)
        assert len(LeanIndex.from_archive(path)._labels) == 6
    else:
        path = _pack(tmp_path / "p", files, kind)
        assert path.stat().st_size < 50_000
        _refused(path, r"more than 4,194,304 bytes")


@pytest.mark.parametrize("kind", ["zip", "tar.gz"])
def test_an_archive_just_below_the_limit_is_read(tmp_path, kind):
    files = {f"A{i}.lean": bytes(1_000_000) for i in range(4)}
    path = _pack(tmp_path / "p", files, kind)  # 4,000,000 of 4,194,304
    assert len(LeanIndex.from_archive(path)._labels) == 4


def test_other_members_count_where_they_are_decompressed(tmp_path):
    files = {"A.lean": T, "video.bin": bytes(6_000_000)}
    _refused(_pack(tmp_path / "p", files, "tar.gz"), "more than 4,194,304 bytes")
    assert LeanIndex.from_archive(_pack(tmp_path / "q", files, "zip")).find("t")


def test_what_follows_the_end_of_a_compressed_tar_counts_too(tmp_path):
    whole = _pack(tmp_path / "p.tar", {"A.lean": T}, "tar").read_bytes()
    path = tmp_path / "p.tar.gz"
    path.write_bytes(gzip.compress(whole + bytes(1_000_000)))
    assert LeanIndex.from_archive(path).find("t")
    path.write_bytes(gzip.compress(whole + bytes(6_000_000)))
    _refused(path, "more than 4,194,304 bytes")


def test_a_sparse_member_counts_as_large_as_it_unpacks(tmp_path):
    members = []
    for i in range(6):  # 1 MB each, of which the archive holds nothing
        info, data = _member(f"A{i}.lean")
        info.pax_headers = {
            "GNU.sparse.major": "0",
            "GNU.sparse.minor": "1",
            "GNU.sparse.map": "1000000,0",
            "GNU.sparse.size": "1000000",
        }
        members.append((info, data))
    path = _tar(tmp_path / "p.tar", members, format=tarfile.PAX_FORMAT)
    assert path.stat().st_size < 50_000
    _refused(path, "more than 4,194,304 bytes")


def test_a_header_made_to_fill_the_memory_is_refused(tmp_path, monkeypatch):
    info, data = _member("A.lean", T)
    info.pax_headers = {"comment": "x" * 3_000_000}
    members = [_member("0.lean", T), (info, data)]
    path = _tar(tmp_path / "p.tar", members, format=tarfile.PAX_FORMAT)
    _refused(path, "a header of more than 1,048,576 bytes")
    # The next member's headers start at zero again.
    monkeypatch.setattr(_archive, "_MAX_HEADER", 1600)
    small = _tar(tmp_path / "s.tar", [_member(f"A{i}.lean", T) for i in range(9)])
    assert len(LeanIndex.from_archive(small)._labels) == 9


def test_a_large_member_is_read_in_blocks(tmp_path, monkeypatch):
    asked = _reads(monkeypatch)
    data = b"-- a comment line\n" * 200_000
    index = LeanIndex.from_archive(_pack(tmp_path / "p", {"A.lean": data}, "tar"))
    assert index._paths[0].data() == data
    assert max(asked) <= _archive._BLOCK < len(data)


@pytest.mark.parametrize("method", ["ZIP_STORED", "ZIP_BZIP2", "ZIP_LZMA"])
def test_a_zip_of_another_compression_is_read(tmp_path, method):
    pytest.importorskip({"ZIP_BZIP2": "bz2", "ZIP_LZMA": "lzma"}.get(method, "zlib"))
    data = T * 2000
    path = _zip(tmp_path / "p.zip", [("A.lean", data)], getattr(zipfile, method))
    assert LeanIndex.from_archive(path)._paths[0].data() == data


# -- the parts --------------------------------------------------------------


def test_nothing_is_written(tmp_path, monkeypatch):
    path = _pack(tmp_path / "p.tar.gz", kind="tar.gz")
    monkeypatch.chdir(tmp_path)
    LeanIndex.from_archive(path).dossier("uses")
    assert [p.name for p in tmp_path.iterdir()] == ["p.tar.gz"]


def test_the_archive_may_go_once_it_is_read(tmp_path):
    path = _pack(tmp_path / "p.zip")
    index = LeanIndex.from_archive(path)
    path.unlink()  # on Windows this also says that it is closed
    assert "(h : Good a)" in index.dossier("uses")["target"]["statement"]


def test_the_most_an_archive_may_give():
    mib = 1024 * 1024
    assert size_limit(0) == size_limit(20_971) == 4 * mib
    assert size_limit(mib) == 200 * mib
    assert size_limit(10**12) == 2 * 1024 * mib
    assert size_limit(24_670_775) > 106_700_000  # mathlib4.tar.gz, what it gives


def test_the_limits_are_those_of_the_corpus_archive_readers(tmp_path):
    # lean imports nothing from corpus, so it holds the numbers a second time.
    readers = pytest.importorskip("scikitplot.corpus._readers._zip")
    path = tmp_path / "p.zip"
    path.write_bytes(b"")
    reader = readers.ZipReader(input_path=path)
    for size in (0, 20_971, 20_972, 1_000_000, 10_737_418, 10_737_419, 10**12):
        assert size_limit(size) == reader._extract_limit(size)[0]


def test_a_held_file_is_its_bytes_and_its_size():
    assert (Held(T).data(), Held(T).size) == (T, len(T))
    assert (Held(b"", 7).data(), Held(b"", 7).size) == (b"", 7)


def test_importing_the_package_reads_no_archive_module():
    top = ast.parse(Path(_archive.__file__).read_text(encoding="utf-8")).body
    names = {a.name for n in top if isinstance(n, ast.Import) for a in n.names}
    assert names and not names & {"tarfile", "zipfile", "gzip", "bz2", "lzma"}
