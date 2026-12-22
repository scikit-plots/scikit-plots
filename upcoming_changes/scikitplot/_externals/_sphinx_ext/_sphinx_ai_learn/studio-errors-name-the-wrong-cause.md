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
| No Topic chosen in a media studio, instructions written | "Choose context and provide document instructions." |
| The reply was cut by the length limit (`finish_reason: length`) | "The AI returned invalid draft JSON. Try again" |
| A reasoning model used its whole budget thinking | "The AI runtime returned no text." |
| GitHub refuses the publication (403) | the button stays enabled and invites the same failure |

`finish_reason` is read nowhere in `_static/*.js` or in the proxy's
`_document_generation.py`, so a cut document is also reported as "ready".

## Root cause / current understanding

Verified: the validators return one sentence for several conditions, and nothing reads
`finish_reason`. Since #1297 an error keeps the proxy's `code` and `status`
(`runtimeError` in `generation-ui.js`); refusals by a provider and the default model
are repaired there.

## Expected behavior

- Each condition has its own message with the next step, next to the field it is
  about, and the field gets the focus.
- A cut reply is said to be cut. The studio offers *Continue with a longer limit*
  once, keeps the partial text, and never marks it ready.
- After `destination-refused`, *Propose for publication* gives way to *Download the
  request*, with the reason.

## Affected paths and ownership

`_static/text-generation-ui.js`, `record-generation.js`, the four media scripts,
`section-generation.js`, `endpoint-runtime.js`; the proxy's `_document_generation.py`
(return the finish reason).

## Edge cases to cover

Offline, timeout, a cancelled request, a reply in a code fence, valid JSON of the wrong
shape, an unknown code from a newer proxy, a server that is not this proxy.

## Verification / acceptance criteria

One real-browser case per table row, with the expected sentence and focus.

## Release-note promotion

A fix fragment.
