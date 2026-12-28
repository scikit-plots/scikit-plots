---
title: "cleanprompt: a damaged zip or Excel file loses a part, and nobody is told"
status: open
kind: "reliability"
area: "scikitplot/cleanprompt"
decision: ""
discovered_during: "PR 1562 (the same cause in scikitplot/corpus), on main cc17c70f"
release_note: "required"
towncrier_section: "scikitplot.cleanprompt"
towncrier_type: "fix"
towncrier_fragment: ""
---

# cleanprompt: a damaged zip or Excel file loses a part, and nobody is told

## Summary

A zip whose list of files has one wrong length is cleaned without the file that this length hides. The report does not name the missing file, and the command ends with "status: ok" and exit code 0. In the same way `extract_office_text` leaves out a sheet of an Excel file.

## Why it matters

The user gets a cleaned copy that lacks a file, and believes that it is complete. After a model has answered, the way back (`decode_archive`) loses files in the same way.

Nothing private comes out by this: a file that is not seen is not written either. The `README.md` promises that "nothing is ever silently truncated".

## Current evidence

Main commit `cc17c70f`, Python 3.9 and 3.13, standard library only:

```python
import io, struct, tempfile, zipfile
from pathlib import Path

from scikitplot.cleanprompt import Cleaner
from scikitplot.cleanprompt._office import extract_office_text


def pack(parts):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in parts.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def lose_second(data):
    """One wrong length in the list of files hides the second file."""
    first, second, third = (
        i for i in range(len(data)) if data.startswith(b"PK\x01\x02", i)
    )
    damaged = bytearray(data)
    struct.pack_into("<H", damaged, first + 32, third - second)
    return bytes(damaged)


folder = Path(tempfile.mkdtemp())
data = pack({"a.txt": "one", "b.txt": "mail ada@example.com", "c.txt": "three"})
for label, content in (("whole", data), ("damaged", lose_second(data))):
    source, target = folder / f"{label}.zip", folder / f"{label}-clean.zip"
    source.write_bytes(content)
    with Cleaner() as cleaner:
        items = cleaner.encode_archive(source, target)
    found = [(item.status, item.relative) for item in items]
    print(f"{label} zip: {found}; written: {zipfile.ZipFile(target).namelist()}")

sheet = (
    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
    '<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>text {}</t></is></c></row>'
    "</sheetData></worksheet>"
)
book = pack({f"xl/worksheets/sheet{n}.xml": sheet.format(n) for n in (1, 2, 3)})
for label, content in (("whole", book), ("damaged", lose_second(book))):
    print(f"{label} xlsx: {extract_office_text(content, 'xlsx').split()}")
```

It prints:

```text
whole zip: [('encoded', 'a.txt'), ('encoded', 'b.txt'), ('encoded', 'c.txt')]; written: ['a.txt', 'b.txt', 'c.txt']
damaged zip: [('encoded', 'a.txt'), ('encoded', 'c.txt')]; written: ['a.txt', 'c.txt']
whole xlsx: ['##', 'sheet', '1', 'text', '1', '##', 'sheet', '2', 'text', '2', '##', 'sheet', '3', 'text', '3']
damaged xlsx: ['##', 'sheet', '1', 'text', '1', '##', 'sheet', '3', 'text', '3']
```

Right is an error for the two damaged files. The same was seen with:

- the command `python -m scikitplot.cleanprompt batch damaged.zip --out cleaned.zip`: "encoded: 2" of three files, exit code 0;
- `batch` with a folder that holds a damaged Excel file: "status: ok", one sheet is missing in the text;
- `Cleaner.decode_archive` with a damaged zip: one file is missing in the result.

## Root cause / current understanding

Verified. Python's `zipfile` walks through the list of files by the lengths in it. One wrong length hides what follows, and `zipfile` never compares how many files it found with the number that stands at the end of the zip. `cleanprompt` takes `infolist()` or `namelist()` as the whole list.

A zip that is only cut has no end record, and is refused already.

## Expected behavior

A zip whose list does not fit the number at its end is refused with a `CleanPromptError` that names the file and says that it is damaged. Nothing is written. In a folder or a zip with many files, a damaged Office file is reported as an unreadable one is today: "refused" with a reason, exit code 1, and the rest goes on.

## Affected paths and ownership

- `scikitplot/cleanprompt/_runtime.py`: `Cleaner._archive_pass` and `restore_archive`
- `scikitplot/cleanprompt/_office.py`: `extract_office_text`; `_corpus.py` calls it too
- Owner: `maintenances/cleanprompt/`

## Constraints and non-goals

- The base of `cleanprompt` uses only the standard library, and `scikit-plots-cleanprompt` is a package of its own. It cannot import the check that PR 1562 adds to `scikitplot/corpus/_archive_handler.py` (`zip_members`).
- `extract_office_text` gets bytes, not a path.
- The limits on size and number stay as they are.
- No repair of a damaged file, and no guess about what is missing.

## Edge cases to cover

- An empty zip, a zip with a comment (up to 65,535 bytes), and one with data before it: whole.
- 65,535 files and more: the number stands in another record (ZIP64). Some programs write this record for few files too. Programs without ZIP64 let the number begin again at 0.
- The first, a middle and the last file is the one that is hidden.
- A damaged Office file inside a whole zip: only this member is "refused".
- The learning pass reads the zip before the writing pass: the error comes in the first one, and no target file is left.

## Proposed direction

One small helper in `cleanprompt` that compares `len(archive.infolist())` with the number at the end of the file, used at the three places. `zip_members` and `_stated_members` of PR 1562 show one way, with tests for the cases above. Whether the packages should share such a helper is for the maintainer to decide.

## Verification / acceptance criteria

- The script above ends with an error at the damaged zip and at the damaged Excel file.
- `batch` with a damaged zip ends with an exit code that is not 0 and leaves no target file.
- Real zip and Office files give the same result as before.
- The tests run with only the standard library.

## Documentation impact

The docstrings of `encode_archive`, `restore_archive` and `extract_office_text` (Raises), and `docs/source/user_guide/cleanprompt/security_and_limits.rst`.

## Release-note promotion

Required: `scikitplot.cleanprompt`, type `fix`.
