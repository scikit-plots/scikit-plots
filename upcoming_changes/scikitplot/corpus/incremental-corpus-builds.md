---
title: "corpus: a rebuild reads web addresses again, and add() keeps the old text of a changed file"
status: open
kind: "other"
area: "scikitplot/corpus"
discovered_during: "Capability review against current practice, gap probed on main cba9383 (2026-11-24)"
release_note: "required"
towncrier_section: "scikitplot.corpus"
towncrier_type: "feature"
towncrier_fragment: ""
---

# corpus: a rebuild reads web addresses again, and add() keeps the old text of a changed file

## Summary

Since pull request 1561, `CorpusBuilder.build` with `BuilderConfig(reuse_dir=...)` reads only new and changed local files. Open are: a web address is downloaded and read on every build; `CorpusBuilder.add()` of a folder leaves the old text of a changed file in the corpus, because the new text has another `doc_id`; the index is rebuilt from scratch on every `build` and `add`.

## Why it matters

A corpus with many web pages still costs the full download each time. After `add()`, a search finds a sentence that the file no longer has. `build` with the store does not have this fault, because it returns only what the folder holds now.

## Current evidence

- `grep -rEil 'etag|if-none-match|if-modified-since' scikitplot/corpus --include=*.py` (tests and vendored code excluded) finds nothing.
- Related code exists: `scikitplot/corpus/_corpus_builder.py`.

## Root cause / current understanding

The store knows a source by the hash of its content, and an address has none before the download. `add()` compares nothing with what is there: it appends.

## Expected behavior

An address that the server says is unchanged is taken from the store. `add()` replaces what an earlier version of the same source gave. A small change does not rebuild a large index. The result equals a full rebuild.

## Affected paths and ownership

- `scikitplot/corpus/_corpus_builder.py`
- `scikitplot/corpus/_reuse.py`

## Constraints and non-goals

Optional extra, imported lazily; no new base dependency; the same size, time and expansion limits as the existing readers and sources; no network access unless the caller asks for it; the licence of every library and model checked before it becomes a default; deterministic output for the same input and settings.

## Edge cases to cover

- A server without `ETag` and `Last-Modified`: download, and let the hash decide
- An address that is gone or refused for a while: its text is not dropped silently
- A very large file whose hash alone takes minutes: size and time may stand for the hash only when the user allows it
- Two sources with one name in two folders: `add()` replaces only the one that changed

## Proposed direction

Addresses first: keep `ETag` and `Last-Modified` in the book of `_reuse.py`. Then `add()`, after `adding-a-folder-again-stores-it-twice.md`: a document knows only its file name, so the book must say which pieces came from which path.

## Verification / acceptance criteria

- The second build of an unchanged address downloads nothing and gives the same documents
- After a file changed, `add()` of its folder leaves no sentence of the old version

## Documentation impact

User guide and API reference of the submodule; its usage skill.

## Release-note promotion

Required: `scikitplot.corpus` / `feature`, one bullet, when the change lands.
