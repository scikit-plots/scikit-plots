---
title: "_sphinx_feedback: a typed comment is lost by a reload or a link"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_feedback"
discovered_during: "UI audit: feedback-widget (2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_feedback"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_feedback: a typed comment is lost by a reload or a link

## Summary

A comment that was typed but not sent is gone after a reload, after following a link and coming
back, or when the browser discards the tab.

## Why it matters

The form asks what is wrong with a page. Readers go and look at another page while they write, and
come back to an empty form.

## Current evidence

Seen twice, on the local builds of learn and of the main documentation, desktop, 2026-12-22:

1. Press *Detailed feedback options*, type into *Optional details* and *Public credit*.
2. Reload. The form is closed; opened again, both fields are empty.

Case: `feedback.typed-text-survives`.

## Root cause / current understanding

Verified: `_static/sphinx-feedback.js` keeps `draftComment` and `draftContributor` in memory. Only an answer whose delivery
is uncertain is written to `sessionStorage`.

## Expected behavior

Within the same tab the text, the credit and the chosen rating are there again, and the form is open.
After sending, or after *Don't send*, nothing is left.

## Affected paths and ownership

`scikitplot/_externals/_sphinx_ext/_sphinx_feedback/_static/sphinx-feedback.js`; its tests
`tests/test_static_runtime.py`; the case named below.

## Constraints and non-goals

The privacy promise of the README stays: `sessionStorage` only, bound to site, channel, page and
endpoint as the unconfirmed answer is; nothing that identifies a reader; nothing in `localStorage`.

## Edge cases to cover

Full or forbidden storage; two tabs; the page was rebuilt with another revision; an endpoint that
changed; a damaged entry; a text that holds a key (it must not be stored longer than the tab).

## Proposed direction

Extend the record that the unconfirmed answer already uses by a draft state, instead of adding a second one.

## Verification / acceptance criteria

`feedback.typed-text-survives` passes without `known`; the case for a damaged entry covers the draft too.

## Documentation impact

README, section *Privacy and authority defaults*.

## Release-note promotion

A fragment is required.
