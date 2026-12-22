---
title: "_sphinx_ai_learn: section feedback can count one reader twice"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "fixing the page feedback widget (#1284)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: section feedback can count one reader twice

## Summary

Priority 3. When the reply to a section rating is lost and the reader then chooses another
rating, the second one gets a new id. If the first did arrive, both become reviewed events.

## Current evidence

Read, not run: `_static/generation-feedback.js`, `send`. `pendingMatches` is false for a changed
rating, so a new `feedback_id` is made and the pending one is overwritten. The comment there calls
this intended for an *edited* answer; it does not consider a first answer that was stored.

## Root cause / current understanding

The id belongs to one text, not to one unconfirmed attempt.

## Expected behavior

As in `_sphinx_feedback`, README, "When delivery is uncertain": all answers given while the outcome
is unknown share one id, the service keeps at most one, and the reader is told which.

## Open question

`POST /v1/learn` starts a workflow and answers before the event exists, so it cannot answer 409.
Decide where the comparison happens: in the workflow, whose review branch is named after the id,
or in a status lookup (step 4c of `drafts-duplicate-subjects-and-publish-to-one-repo.md`).

## Verification / acceptance criteria

A lost reply followed by another rating gives one event.

## Release-note promotion

A fix fragment.
