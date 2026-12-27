---
title: "corpus: a damaged tar or zip loses files, and nobody is told"
status: open
kind: "reliability"
area: "scikitplot/corpus"
discovered_during: "PR 1528 (Lean files from an archive), tried again on main 6e4b161 (2026-12-27)"
release_note: "required"
towncrier_section: "scikitplot.corpus"
towncrier_type: "fix"
towncrier_fragment: ""
---

# corpus: a damaged tar or zip loses files, and nobody is told

## Summary

`TarReader`, `ZipReader` and `extract_archive` can read a part of a damaged archive and say that this is all of it. A tar of three files that stops after the first one gives one text, no error, and the report "1 read, 0 empty of 1 member(s)".

## Why it matters

The corpus lacks files that the user gave it, and the report that should show gaps says that there is none. A download or a copy that stopped half way is one cause for a tar. The same readers refuse other damage with "is damaged", so users expect to be told.

## Current evidence

Main commit `6e4b161`, Python 3.13:

```python
import io
import tarfile
import tempfile
import zipfile
from pathlib import Path

import scikitplot.corpus._readers  # registers the readers
from scikitplot.corpus import extract_archive
from scikitplot.corpus._base import DocumentReader

folder = Path(tempfile.mkdtemp())
text = b"some words of text here\n" * 5
tar, zipped = folder / "three.tar", folder / "three.zip"
with tarfile.open(tar, "w") as archive:
    for name in ("a.txt", "b.txt", "c.txt"):
        info = tarfile.TarInfo(name)
        info.size = len(text)
        archive.addfile(info, io.BytesIO(text))
with zipfile.ZipFile(zipped, "w") as archive:
    for name in ("a.txt", "b.txt", "c.txt"):
        archive.writestr(name, text)


def show(label, path, data):
    path.write_bytes(data)
    reader = DocumentReader.create(path)
    list(reader.get_raw_chunks())
    names = [p.name for p in extract_archive(path, folder / label)]
    print(f"{label}: {reader.coverage.summary()}; extract_archive: {names}")


whole = tar.read_bytes()
show("tar whole", tar, whole)
show("tar cut after the first file", tar, whole[:1024])
broken = bytearray(whole)
broken[1024] ^= 1  # one bit in the header of b.txt
show("tar with a broken header", tar, broken)
whole = zipped.read_bytes()
show("zip whole", zipped, whole)
broken = bytearray(whole)
broken[broken.index(b"PK\x01\x02") + 32] = 51  # one length in the list of files
show("zip with a wrong length", zipped, broken)
```

It prints:

```text
tar whole: 3 read, 0 empty of 3 member(s); extract_archive: ['a.txt', 'b.txt', 'c.txt']
tar cut after the first file: 1 read, 0 empty of 1 member(s); extract_archive: ['a.txt']
tar with a broken header: 1 read, 0 empty of 1 member(s); extract_archive: ['a.txt']
zip whole: 3 read, 0 empty of 3 member(s); extract_archive: ['a.txt', 'b.txt', 'c.txt']
zip with a wrong length: 2 read, 0 empty of 2 member(s); extract_archive: ['a.txt', 'c.txt']
```

Right is an error for the three damaged ones.

How often: the 78 text files of the public project pfr as a plain tar (1.2 MB), cut at 300 random places. `TarReader` refused 294 and read 6 without an error. The same files as `.zip`, `.tar.gz`, `.tar.bz2` and `.tar.xz`, cut at 60 random places each, were always refused: compressed data has an end of its own, and a zip has its list of files at the end.

## Root cause / current understanding

Verified. Python's `tarfile` ends its list without an error when the file stops at or inside a header, and at a header it cannot read, unless it is the first one. Python's `zipfile` walks through the list of files by the lengths in it, and never compares how many it found with the number that the end of the zip states. The readers and `extract_archive` take the list as it comes.

In a trial on a copy, two small checks made all three damaged archives an error in the two readers, and all 300 cuts too. The 413 tests of the archive readers still passed.

## Expected behavior

An archive whose list of members is not complete is refused as other damage is: a `ValueError` that names the reader and the file and says "is damaged".

## Affected paths and ownership

- `scikitplot/corpus/_readers/_tar.py` (the list in `TarReader`, `_BoundedStream`)
- `scikitplot/corpus/_readers/_zip.py` (the list in `ZipReader`)
- `scikitplot/corpus/_archive_handler.py` (`_extract_tar`, `_extract_zip`), used by `CorpusBuilder`
- Owner: `maintenances/corpus/`

## Constraints and non-goals

- The limits on size, number and depth stay as they are.
- `scikitplot.lean` ships alone, so its archive reader (PR 1528) has these checks itself. `corpus` may import from `lean`, never the reverse.
- No repair of damaged archives, and no reading of "what is left".

## Edge cases to cover

- A tar without any member, plain and compressed: whole, not damaged.
- A tar that ends right after a member, without its closing block of zeros. POSIX asks for that block. A program that leaves it out makes archives that would now be refused.
- A tar with more than one closing block, or with something behind it.
- A cut at the start of a header, inside it, and inside a file.
- A zip with a comment of up to 65,535 bytes, and one with 65,535 members or more (its number is then kept elsewhere).
- An archive inside an archive: the error names the inner one, as today.

## Proposed direction

- Tar: keep the last block that was read while members are listed. When the list ends, that block must be there and hold only zeros.
- Zip: compare the length of `infolist()` with the two-byte number at the end of the file.
- One helper for each format, used by the reader and by `extract_archive`, so that both ways into the corpus answer alike.

`scikitplot/lean/_archive.py` of PR 1528 shows both checks (`_take_tar`, `_stated_members`).

## Verification / acceptance criteria

- The script above ends with an error at each of the three damaged archives.
- 300 random cuts of a plain tar of a real project: each is refused.
- The tests of the archive readers pass on the oldest and the newest Python that `corpus` supports.
- Real archives from GitHub, as zip and as tar.gz, are read as before.

## Documentation impact

The docstrings of `TarReader`, `ZipReader` and `extract_archive` (Raises).

## Release-note promotion

Required: `scikitplot.corpus`, type `fix`.
