---
title: "_sphinx_ai_learn: studio errors name the wrong cause"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "page-by-page audit of the docs stack in a real browser (2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: studio errors name the wrong cause

## Summary

Priority 1. When a generation fails, the studio's message is generic or wrong, so
the reader repeats a paid request that cannot succeed.

## Current evidence

Observed in a real browser with a fake provider for each case:

| What happened | What the studio says |
|---|---|
| A document was cut by the length limit (`finish_reason: length`) | nothing: it is reported as "ready" |
| GitHub refuses the publication (403) | the button stays enabled and invites the same failure |
| No connection | "Unable to generate draft: Failed to fetch", while the head still says "Generation Ready" |
| The proxy cannot be reached | the head is right ("Unreachable", "No answer from the AI service …"), and **Generate Now** can still be pressed and says "Failed to fetch" |

The last two on 2026-12-25, main commit `05fd59ec`: no connection on learn and on template (`learn.offline-says-so`), no
proxy on template. The assistant has a sentence for each of them (`_requestFailureDisplayText`).

The text studios, sections and overviews read the reason since #1369. The proxy's
`_document_generation.py` does not return it.

## Root cause / current understanding

Since #1297 an error keeps the proxy's `code` and `status`
(`runtimeError` in `generation-ui.js`); refusals by a provider and the default model
are repaired there.

## Expected behavior

- Without a connection, or without an answer of the proxy, the studio says that in the words of the assistant, keeps the brief,
  and never shows a sentence of the browser.
- A cut document is said to be cut, is kept, and is not published before the reader
  completes it, as a section is.
- After `destination-refused`, *Propose for publication* gives way to *Download the
  request*, with the reason.

## Affected paths and ownership

`_static/generation-ui.js`, `record-generation.js`, `media-generation.js`,
`section-generation.js`, `endpoint-runtime.js`; the proxy's `_document_generation.py`
(return the finish reason).

## Edge cases to cover

Offline, timeout, a cancelled request, a reply in a code fence, valid JSON of the wrong
shape, an unknown code from a newer proxy, a server that is not this proxy.

## Verification / acceptance criteria

One real-browser case per table row, with the expected sentence and focus. For no connection it is there: remove `known`
from `learn.offline-says-so` in `docs_stack_ui_data/cases/learn.json`.

## Release-note promotion

A fix fragment.
