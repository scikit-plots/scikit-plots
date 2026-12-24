---
title: "_sphinx_ai_assistant: The sheet for contributions does not say that they become public"
status: open
kind: "docs-contract"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: The sheet for contributions does not say that they become public

## Summary

The consent of a contribution says "submitted for review and possible training/evaluation use. Submissions enter quarantine first." It does not say that the review and the dataset can be read by everybody. The button under a rating says it.

## Why it matters

The reader agrees to something else than what happens. This cannot be taken back completely: the history of the repository keeps it.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn.

- **Dataset contribution**: the word "public" stands nowhere in the sheet.
- **Feedback**, the switch **Maintainer feedback review**: neither. It then sends every later rating, also after a reload.
- Below a rating: "They become public, and may be used to improve a model."
- `scikit-plots/ai-assistant-contributions` on Hugging Face opens without a login (2026-12-24).

## Root cause / current understanding

Three texts for the same thing, written at different times.

## Expected behavior

Every place that sends says, before the press and in one sentence: what goes, that it becomes public, where, and how it can be taken back.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildDatasetContributionSheet` (`consentText`, `intro`), `_feedbackReviewStatusText`, `_appendFeedbackSendOffer`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- a site whose storage is not public: the proxy should say it, the page should not guess
- the version of the consent, when its text changes: page and proxy together

## Proposed direction

One sentence, used three times. The change of a consent text needs a new `_CONTRIBUTION_CONSENT_VERSION` in the page and in the proxy at the same time. The maintainer decides on the words. Source: `UI_DESIGN.md`, rule 8 and *A rating*.

## Verification / acceptance criteria

Remove `known` from `contribute.says-public` in `docs_stack_ui_data/cases/assistant-contribute.json`. The same word at the switch.

## Documentation impact

the privacy sheet, if it names the dataset

## Release-note promotion

One fragment, type `fix`.
