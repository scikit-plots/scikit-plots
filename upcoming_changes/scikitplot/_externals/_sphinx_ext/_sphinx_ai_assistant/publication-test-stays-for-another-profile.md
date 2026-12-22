---
title: "_sphinx_ai_assistant: the result of the publication test stays when another profile is chosen"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the result of the publication test stays when another profile is chosen

## Summary

“Test AI Learn publication” names the repository of the profile it asked. The answer stays when another profile becomes active.

## Why it matters

The answer of one server is shown as if it were that of another. An owner who compares two profiles draws the wrong conclusion.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

1. Press **Test AI Learn publication** with *Default Proxy*: the answer names the target repository.
2. Add or choose another profile: the answer still stands there.

## Root cause / current understanding

`publicationTestStatus` is written by the button only. `_refreshUrls`, which resets the connection test for a new profile, does not know it.

## Expected behavior

A new profile resets the line to its first text. An answer that arrives after a change is dropped.

## Affected paths and ownership

- `_static/ai-assistant.js`: `publicationTestBtn` handler, `_refreshUrls`

## Edge cases to cover

- the profile changes while the test runs
- choosing the first profile again

## Proposed direction

Remember the profile of the request, compare it when the answer arrives, and reset the line in `_refreshUrls`.

## Verification / acceptance criteria

- UI case `endpoints.publication-test-per-profile` passes and loses its `known` entry.
