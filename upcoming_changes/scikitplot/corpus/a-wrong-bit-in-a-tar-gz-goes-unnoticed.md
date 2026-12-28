---
title: "corpus: one wrong bit in a .tar.gz gives a wrong text, and nobody is told"
status: open
kind: "reliability"
area: "scikitplot/corpus"
decision: ""
discovered_during: "PR 1562 (a damaged tar or zip is refused), on main b4e36005"
release_note: "required"
towncrier_section: "scikitplot.corpus"
towncrier_type: "fix"
towncrier_fragment: ""
---

# corpus: one wrong bit in a .tar.gz gives a wrong text, and nobody is told

## Summary

`TarReader` and `extract_archive` read a `.tar.gz` whose content does not fit its checksum, without an error. The text that comes out is not the text that was packed.

## Why it matters

A wrong text looks like a right one: nothing in the corpus shows the difference. Every other compressed file that `corpus` reads is refused in this case with "is damaged".

## Current evidence

Main commit `b4e36005`, Python 3.13, and the same with the change of PR 1562:

```python
import gzip, io, tarfile, tempfile
from pathlib import Path

import scikitplot.corpus._readers  # registers the readers
from scikitplot.corpus import extract_archive
from scikitplot.corpus._base import DocumentReader

folder = Path(tempfile.mkdtemp())
text = b"some words of text here\n" * 5
buffer = io.BytesIO()
with tarfile.open(fileobj=buffer, mode="w") as archive:
    info = tarfile.TarInfo("a.txt")
    info.size = len(text)
    archive.addfile(info, io.BytesIO(text))
data = bytearray(gzip.compress(buffer.getvalue(), 0))
data[data.index(b"some words")] ^= 1  # one wrong bit in the text

path = folder / "one.tar.gz"
path.write_bytes(data)
chunks = list(DocumentReader.create(path).get_raw_chunks())
print("TarReader:", chunks[0]["text"][:10])
print("extract_archive:", extract_archive(path, folder / "out")[0].read_bytes()[:10])
single = folder / "one.txt.gz"
data = bytearray(gzip.compress(text, 0))
data[data.index(b"some words")] ^= 1
single.write_bytes(data)
for name, read in (
    ("gzip", lambda: gzip.decompress(path.read_bytes())),
    (
        "TarReader, single file",
        lambda: list(DocumentReader.create(single).get_raw_chunks()),
    ),
):
    try:
        read()
    except Exception as error:
        print(f"{name}: {type(error).__name__}: {error}")
```

It prints:

```text
TarReader: rome words
extract_archive: b'rome words'
gzip: BadGzipFile: CRC check failed
TarReader, single file: ValueError: TarReader: 'one.txt.gz' is damaged: CRC check failed 0x5726a2fb != 0xc6284c3a
```

Right is an error in the first two lines too.

How often: the 95 text files of the public project flask as `.tar.gz`, with one wrong bit at 300 random places. `TarReader` (with PR 1562) refused 136 and read 164 without an error; Python's `gzip` refuses all 164. The same with `.tar.bz2`, `.tar.xz` and `.zip`: no wrong text came out.

## Root cause / current understanding

Verified. gzip has one checksum, at the end of the stream, and Python compares it when a program reads up to there. `tarfile` stops at the closing block of the tar. Nobody reads the rest, so nobody compares. bzip2 and xz have a checksum for each block, and zip one for each file: these are compared on the way.

## Expected behavior

A `.tar.gz` whose content does not fit its checksum is refused as other damage is: a `ValueError` that names the reader and the file and says "is damaged", before any text comes out.

## Affected paths and ownership

- `scikitplot/corpus/_readers/_tar.py` (`_from_tar`, `_BoundedStream`)
- `scikitplot/corpus/_archive_handler.py` (`_extract_tar`), used by `CorpusBuilder`
- Owner: `maintenances/corpus/`

## Constraints and non-goals

- What stands behind the closing block can be a bomb. The rest must be read in small pieces and count against the same limit as before; `_BoundedStream` has it for `TarReader`. `extract_archive` has no such limit while it lists.
- A plain `.tar` has no checksum of its content: nothing can be found there.
- A `.tar.gz` with bytes behind it that are no gzip: Python ignores zeros and refuses others. Decide whether such a file, which is read today, may be refused.

## Edge cases to cover

- A wrong bit in the text, in a header, in the checksum and in the length at the end.
- A file cut inside the last eight bytes.
- Several gzip streams one after the other, as `cat a.gz b.gz` makes them.
- Zeros and other bytes behind the stream.
- A large rest behind the closing block: it stops at the limit.

## Proposed direction

Read the stream to its end when the last member was taken, as `scikitplot/lean/_archive.py` does ("to the end, where the checksum is compared"), and turn what it raises into the "is damaged" error. One helper for `TarReader` and `extract_archive`.

## Verification / acceptance criteria

- The script above ends with an error for `TarReader` and for `extract_archive`.
- 300 random wrong bits in the `.tar.gz` of a real project: each is refused, or the text is the same.
- Real `.tar.gz` files from GitHub, PyPI and npm are read as before.
- A rest that unpacks to more than the limit is refused, and the memory does not grow with it.

## Documentation impact

The docstrings of `TarReader` and `extract_archive` (Raises).

## Release-note promotion

Required: `scikitplot.corpus`, type `fix`.
