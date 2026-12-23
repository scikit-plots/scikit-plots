---
title: "_sphinx_ai_assistant: a shared link ends when the server restarts"
status: planned
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "review of storage for the whole docs stack (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a shared link ends when the server restarts

## Summary

A reader shares a conversation and gets a link with a date, "ends on 30 December, or earlier when the server
restarts". A free Space restarts with every deploy and sleeps when nobody uses it. The sentence is true, and
the link is of little use.

## Why it matters

- A link is sent to somebody who opens it tomorrow. Then it says "This Share is unavailable."
- The receipts of contributions live in the same way. After a restart a person can no longer take back what
  waits for a review.

## Current evidence

`main` at `81a6df44`:

- `_server.py`: `SHARE_STORE_BACKEND`, `CONTRIBUTION_LEDGER_BACKEND` and `FEEDBACK_REVIEW_LEDGER_BACKEND` are
  `memory` by default. `sqlite` writes to `/tmp`, which goes with the restart as well.
- The disk of a Space is lost when it restarts or stops
  ([storage](https://huggingface.co/docs/hub/en/spaces-storage)). The paid disk at `/data` that our README
  recommends is no longer offered
  ([answer of the staff](https://discuss.huggingface.co/t/spaces-persistent-storage-upgrade-not-accessible/171226/16)).
- Since 31 March 2026 a *Storage Bucket* can be attached to a Space as a folder
  ([changelog](https://huggingface.co/changelog/storage-buckets-for-spaces)).

## Expected behavior

1. With a folder that stays (`AI_STATE_DIR=/data`), links, receipts and limits outlive a restart. One setting for
   all three, and the status page says which kind of store it found.
2. Without one everything is as today, and the panel offers the ways that need no server first: a file, a link
   that holds the conversation itself.
3. "Delete link" removes the file at once. No copy is made of a link: a copy could outlive the deletion.

## Affected paths and ownership

`_hf_spaces_proxy/_space/_utils/_share_store.py`, `_contribution_ledger.py`, `_server.py`, the README, and
`_static/ai-assistant.js` (the words of the result).

## Constraints and non-goals

- Not in a Git repository, not even a private one: Git does not forget (`STORAGE.md`, rule 9).
- A bucket mounted as a folder is no disk: SQLite needs locks and writes into the middle of a file. One file
  for each link, written whole and renamed.

## Edge cases to cover

- the folder is there and cannot be written; it is full; two copies of the Space use it
- a link that ended while the server slept: gone at the next look, not at the next start
- a restart between "deleted" and the answer to the reader
- a file that somebody changed by hand

## Proposed direction

A store `folder` beside `memory`, `sqlite` and `redis`: `<digest of the identifier>.json`, the same calls, the
same tests. `AI_STATE_DIR` selects it for the three stores. Then one line in the guide of the Space's owner:
Settings, *Storage Buckets*, a private bucket at `/data`.

## Verification / acceptance criteria

- A link made before a restart of the test proxy opens after it, and "Delete link" works then as well.
- The three stores pass one set of tests.

## Release-note promotion

Required: readers see it.
