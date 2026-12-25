---
title: "corpus: a malformed subtitle file gives warnings, not a clear error"
status: open
kind: "other"
area: "scikitplot/corpus"
decision: "Does a broken subtitle file end with an error, or only with a warning as today?"
discovered_during: "Capability review against current practice, gap probed on main cba9383 (2026-11-24)"
release_note: "required"
towncrier_section: "scikitplot.corpus"
towncrier_type: "feature"
towncrier_fragment: ""
---

# corpus: a malformed subtitle file gives warnings, not a clear error

## Summary

`SubtitleReader` reads `.srt`, `.vtt` and the other subtitle formats, one document per cue with its times, and the default filter keeps every short cue (#1251). A file with no parseable cue is still not an error: the reader logs two warnings and yields nothing.

## Why it matters

The acceptance asked for a clear error on a malformed file. A warning keeps one bad file from stopping a folder, but a caller who reads one file gets an empty result and may not see the log.

## Current evidence

- Related code exists: `scikitplot/corpus/_readers/_subtitle.py`.
- A file whose only block is `not a subtitle at all` logs `dropped 1 malformed block(s)` and `holds no timed cue`, and `get_documents()` yields `[]`.

## Root cause / current understanding

The reader was written to be lenient so a folder or archive of mixed files keeps going; whether a single-file read should raise is a contract decision not yet taken.

## Expected behavior

A decided contract: either a malformed file raises a clear `ValueError` naming the file (with folders and archives catching it per file), or the lenient warning is kept and documented as the contract, with the acceptance criterion updated.

## Affected paths and ownership

- `scikitplot/corpus/_readers/_subtitle.py`

## Constraints and non-goals

Optional extra, imported lazily; no new base dependency; the same size, time and expansion limits as the existing readers and sources; no network access unless the caller asks for it; the licence of every library and model checked before it becomes a default; deterministic output for the same input and settings.

## Edge cases to cover

- A file with some good and some malformed blocks (keep the good ones)
- A malformed file inside an archive
- An empty file

## Proposed direction

Decide the contract; then either raise from `get_raw_chunks` with the folder and archive readers recording it per file, or document the warning.

## Verification / acceptance criteria

- A malformed file either raises a clear error naming it, or the documented contract says it yields nothing with a warning, and a test pins whichever is chosen

## Documentation impact

User guide and API reference of the submodule; its usage skill.

## Release-note promotion

Required: `scikitplot.corpus` / `feature`, one bullet, when the change lands.
