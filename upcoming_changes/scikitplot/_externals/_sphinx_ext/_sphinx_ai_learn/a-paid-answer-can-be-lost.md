---
title: "_sphinx_ai_learn: an answer that was paid for can be lost"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "work on the one form for everything that a reader creates (2026-12-30)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: an answer that was paid for can be lost

## Summary

Priority 2. A text that the service has made, and that somebody has paid for, can be gone before the reader sees or keeps it. There are
two ways: 200 drafts are there already, and the page is left while the text is written.

## Why it matters

The reader pays twice for the same text, or gives up. The page knows both before or at the moment they happen.

## Current evidence

Each was run on 2026-12-30 with the code of this directory, in the test harness of the forms (`tests/test_record_generation_js.py`)
unless something else is said.

- **The 201st draft.** 200 drafts of a topic were made, then one more. The 201st request went out (201 requests), 200 drafts were kept,
  and the page said afterwards "It is not saved: this place holds 200 drafts." The answer is on the page until a reload.
- **Leaving while the text is written.** `media-generation.js` lets the browser ask before the page is left (`beforeunload`).
  `record-generation.js` and `text-generation-ui.js` do not, so a reload loses the answer of a topic, a source, an open problem, a skill,
  a topic prompt or a section without a question.

Repaired: an answer that was no clean JSON was thrown away. A form of an entry asks for a text now and keeps every answer
(`tests/test_entry_draft_js.py`).

## Root cause / current understanding

Verified:

1. `draft-store.js` looks at `MAX_ROWS` when it stores an entry. Nothing asks before the request.
2. Only one of the three scripts that send a request has the question of the browser.

## Expected behavior

1. A press says why nothing was sent when one more draft cannot be kept, and where drafts are deleted.
2. The browser asks before a page is left on which something is being written, with one function for all forms. Afterwards it does not ask.

## Affected paths and ownership

`_static/draft-store.js`, `_static/generation-ui.js`, `_static/media-generation.js`, `_static/record-generation.js`, `_static/text-generation-ui.js`.

## Constraints and non-goals

- No request changes: `docs_stack_ui_data/requests/learn-requests.json` holds them letter by letter.
- Never a second request by itself: whoever pays decides.

## Edge cases to cover

Two sections that are written at the same time, archived drafts (they count), a store that another tab fills meanwhile, a browser that
stores nothing, a page from the memory of the browser.

## Verification / acceptance criteria

- With 200 drafts a press sends nothing on each of the nine forms and below a section, and says why.
- A reload while a text is written asks on each form, and not after it is there, was refused or was cancelled.

## Documentation impact

The README of the extension, "The form for everything that a reader creates".

## Release-note promotion

A fix fragment.
