---
title: "corpus: adding a folder again stores every piece twice"
status: open
kind: "bug"
area: "scikitplot/corpus"
discovered_during: "Preparation of the task incremental-corpus-builds on main 481a8c7 (2026-12-26)"
release_note: "required"
towncrier_section: "scikitplot.corpus"
towncrier_type: "fix"
towncrier_fragment: ""
---

# corpus: adding a folder again stores every piece twice

## Summary

`CorpusBuilder.add(folder)` stores every piece again that is already in the corpus. The two copies have the same `doc_id`.

## Why it matters

A folder grows, and the user adds it again to get the new files. From then on every old piece is there twice. A search gives the same text twice, an export writes it twice, and an identifier that should name one piece names two.

## Current evidence

Main commit `481a8c7`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import logging
import tempfile
from collections import Counter
from pathlib import Path

from scikitplot.corpus import BuilderConfig, CorpusBuilder

logging.disable(logging.INFO)
folder = Path(tempfile.mkdtemp())
for number in range(5):
    text = f"Report {number} says that the blue giraffe walks slowly over the field."
    (folder / f"report{number}.txt").write_text(text)
builder = CorpusBuilder(BuilderConfig())
print("build:", len(builder.build(str(folder)).documents), "pieces of 5 files")
text = "Report 5 says that the green giraffe sleeps under a tree."
(folder / "report5.txt").write_text(text)
documents = builder.add(str(folder)).documents
twice = sum(count > 1 for count in Counter(d.doc_id for d in documents).values())
print(
    "add the folder again:",
    len(documents),
    "pieces of 6 files,",
    twice,
    "of them twice",
)
```

It prints:

```text
build: 5 pieces of 5 files
add the folder again: 11 pieces of 6 files, 5 of them twice
```

Right is 6 pieces, none of them twice. With 300 pages of the documentation and one new page it was 9,399 pieces in place of 4,700.

## Root cause / current understanding

Verified. `add` reads the sources with `build` and puts the new list behind the old one. It never compares the `doc_id`, although that is the same for the same text of the same source.

In a trial, leaving out the old piece when the new list has the same `doc_id` gave 4,700 pieces, and the tests of `test__corpus_builder.py` still passed.

## Expected behavior

After `add` each `doc_id` is there once. The numbers of the result and the message in the log count what is there.

## Affected paths and ownership

- `scikitplot/corpus/_corpus_builder.py`
- `scikitplot/corpus/tests/test__corpus_builder.py`

## Constraints and non-goals

- All files are still read again. Reading only what changed belongs to `incremental-corpus-builds.md`, which changes the same file.
- The old text of a changed file stays in the corpus, because its `doc_id` is another one. That belongs to the same note.
- Two different files with the same text have two identifiers and both stay.

## Edge cases to cover

- The same file given twice in one call
- `rebuild_index=False`, and an index that is there already
- `n_sources`, `n_raw` and the other counts of the result
- The order of the pieces stays the same for the same input

## Proposed direction

Join the two lists by `doc_id` before the index is made.

## Verification / acceptance criteria

- A test adds the same folder twice and expects the same identifiers as one build
- The test fails before the change

## Documentation impact

The docstring of `add` says what happens with a source that is there already.

## Release-note promotion

Required: `scikitplot.corpus` / `fix`, one bullet, when the change lands.
