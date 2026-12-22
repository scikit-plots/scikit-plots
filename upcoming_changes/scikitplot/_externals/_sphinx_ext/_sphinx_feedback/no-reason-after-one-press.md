---
title: "_sphinx_feedback: whoever presses Helpful or Not helpful can no longer say why"
status: open
kind: "api"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_feedback"
discovered_during: "UI audit: feedback-widget (2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_feedback"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_feedback: whoever presses Helpful or Not helpful can no longer say why

## Summary

One press on *Not helpful* sends the rating and locks the whole widget, *Detailed feedback options*
included. The reader cannot add what was wrong.

## Why it matters

"Not helpful" without a reason helps nobody to repair the page. The one who has a reason learns only
afterwards that they had to press another button first.

## Current evidence

Seen twice, on the local builds of learn and of the main documentation, desktop, 2026-12-22: press
*Not helpful (-1)*; the message is "Thank you. Your feedback was received."; *Detailed feedback
options* is disabled, still without a reason in its title, also after a reload.
Case: `feedback.say-why`.

## Root cause / current understanding

Verified: `_static/sphinx-feedback.js` `sync` disables `view.expand` when `this.accepted` is set. The service stores one event
for each feedback id, so a reason sent afterwards would be a second reader today.

## Expected behavior

After a quick rating the widget offers one line, *Tell us why (optional)*. The reason belongs to the same
rating: it is counted once.

## Affected paths and ownership

`scikitplot/_externals/_sphinx_ext/_sphinx_feedback/_static/sphinx-feedback.js`; its tests
`tests/test_static_runtime.py`; the case named below.

## Constraints and non-goals

One press must stay enough. No question may stand in the way. The count of readers must not change
(see `../_sphinx_ai_learn/section-feedback-can-count-one-reader-twice.md` for the same question there).

## Edge cases to cover

The reason comes minutes later, after a reload, or never; the rating is still being written to a pull
request; the service is down for the second request; the reader changes the rating as well.

## Proposed direction

Decision for the maintainer: (a) an *addendum* event that names the feedback id of the rating, which the
aggregation joins, or (b) hold the quick rating for a few seconds and send one event. (a) loses nothing
when the tab closes.

## Verification / acceptance criteria

`feedback.say-why` passes without `known`; an aggregation test shows one reader for rating and reason.

## Documentation impact

README and `maintenances/_externals/_sphinx_ext/_notes/SPHINX_FEEDBACK.md`.

## Release-note promotion

A fragment is required.
