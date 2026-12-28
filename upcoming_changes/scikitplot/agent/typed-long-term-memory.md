---
title: "agent: the long-term memory makes no summaries and finds only equal words"
status: open
kind: "other"
area: "scikitplot/agent"
discovered_during: "Capability review against current practice, gap probed on main cba9383 (2026-11-24)"
release_note: "required"
towncrier_section: "scikitplot.agent"
towncrier_type: "feature"
towncrier_fragment: ""
---

# agent: the long-term memory makes no summaries and finds only equal words

## Summary

`LongTermMemory` and `FileLongTermMemory` keep typed records with source, times, confidence and expiry, and really forget them. Three things are missing: many records about one thing are never made into one (consolidation), `recall` compares whole words only, and a record cannot say what it is about, so the newer of two facts that disagree is first only when both fit the question equally well.

## Why it matters

A memory that only grows answers with ten old notes in place of one good one. "answer" does not find "answers", and a language that writes no spaces has no words to compare. An old address can come before the new one, because its sentence has one more word of the question.

## Current evidence

- `python -c "from scikitplot.agent import LongTermMemory as M; print([n for n in vars(M) if not n.startswith('_')])"` prints `remember`, `recall`, `items` and `forget`: nothing that makes a summary.
- `_words` in `scikitplot/agent/_long_term.py` is the whole comparison.
- Two records "lives in Rome since she was born" (older) and "lives in Oslo" (newer): `recall("where does she live since when, lives in")` returns the older one first.

## Root cause / current understanding

Left out of the first part on purpose, to keep it small. The field `made_from` is there already: a summary names its sources, and is forgotten and expires together with any of them.

## Expected behavior

- A summary made by a function that the caller gives (a model or a rule), stored with `made_from`. When one source is forgotten, the summary goes; it can be made again from those that stay.
- `recall` by relevance through the corpus index, given by the caller: `scikitplot.agent` imports no other submodule (invariant I9).
- An optional field that says what a record is about (for example `address`), so that the newer record always wins and the older one stays, with its times. It changes the format of the file and what the id is made from: decide both together.

## Affected paths and ownership

- `scikitplot/agent/_long_term.py`
- `scikitplot/corpus` (retrieval for recall)

## Constraints and non-goals

Optional extra, imported lazily; no new base dependency; the same size, time and expansion limits as the existing readers and sources; no network access unless the caller asks for it; the licence of every library and model checked before it becomes a default; deterministic output for the same input and settings.

## Edge cases to cover

- A file of the first format is still read, or refused with its name
- A summary of a summary, when the first source is forgotten
- An index that still holds a text after `forget`

## Proposed direction

One pull request for each of the three. The field first, since the other two can use it.

## Verification / acceptance criteria

- After `forget`, neither the file, a summary nor the index holds the text
- The newer of two records about the same thing is first, whatever the question is

## Documentation impact

User guide (the part "Long-term memory") and API reference of the submodule; its usage skill.

## Release-note promotion

Required: `scikitplot.agent` / `feature`, one bullet, when the change lands.
