---
title: "_sphinx_ai_assistant: Contributed answers get the name of the model that is chosen now"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Contributed answers get the name of the model that is chosen now

## Summary

**This Q&A** and **Rated answers** name the model that is chosen when the contribution is made, not the one that wrote the answer. **Whole conversation** names the right one for each answer.

## Why it matters

The dataset says that a model wrote what another one wrote, with its rating. Nobody can find that out later.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn.

1. Ask with `demo/writer` and rate the answer.
2. **Try a different model**, `demo/short`, and ask a second question.
3. **Contribute**. **Whole conversation**: `demo/writer`, `demo/short`. **Rated answers**: only `demo/short`.

## Root cause / current understanding

`_buildDatasetContributionPayload` puts `_buildModelInfo(cfg)` into the envelope for these two scopes. `_contributionQaAtIndex` has the right model, and `_contributionQaRecord` drops it. `_feedbackReviewPayload` says in a comment why one must not guess here.

## Expected behavior

Each record names the model of its answer, or none.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildDatasetContributionPayload`, `_contributionQaRecord`, `_contributionSavedJsonStructure`
- `_hf_spaces_proxy/_space/_server.py`: the check of a record, if it does not take a model for each record

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- rated answers of several models in one contribution
- an answer without a known model
- an earlier version of an answer
- the option **Model and provider** is off

## Proposed direction

A model for each record. If the contract of the proxy has only one for the envelope, set it when all records have the same and leave it out otherwise, until the contract has the field.

## Verification / acceptance criteria

Remove `known` from `contribute.model-of-each-answer` in `docs_stack_ui_data/cases/assistant-contribute.json`.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
