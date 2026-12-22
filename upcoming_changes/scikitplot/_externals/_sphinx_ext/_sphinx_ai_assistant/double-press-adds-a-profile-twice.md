---
title: "_sphinx_ai_assistant: pressing \"Add Profile\" twice adds two profiles"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: pressing \"Add Profile\" twice adds two profiles

## Summary

The form stays filled in for 1.8 seconds after the profile was added, and its button works.

## Why it matters

Two equal profiles, one more of the 20 places used, and no word about it.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

**Add Profile** pressed twice quickly: cards `custom_twice` and `custom_twice_2` with the same name and address.

## Root cause / current understanding

The submit handler empties the form in a `setTimeout` of 1800 ms and does not lock the button until then.

## Expected behavior

One press or two: one profile.

## Affected paths and ownership

- `_static/ai-assistant.js`: submit handler of the add form

## Edge cases to cover

- Enter in a field and a click
- a second, really different profile right after the first

## Proposed direction

Empty the form at once and show “Profile added” beside the button, or lock the button for that time.

## Verification / acceptance criteria

- UI case `endpoints.add-once` passes and loses its `known` entry.
