---
title: "_sphinx_ai_assistant: the conf.py helper shows another form than it says"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the conf.py helper shows another form than it says

## Summary

With **Expanded** or **Advanced** chosen, choosing another profile shows the *Recommended* text under the old label. The copy button copies what the label says.

## Why it matters

What is seen is not what is copied into `conf.py`.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

1. Open **conf.py helper**, press **Expanded**.
2. Choose another profile: the label says *Expanded* and “resolves every feature to the exact absolute request URL”; the block has no feature at all. The line above still names the old profile.

## Root cause / current understanding

The `onChange` handler calls `_buildSnippet()` without the form and writes only the code. `_refreshSnippet()` does both.

## Expected behavior

Label, profile name, text and copy agree.

## Affected paths and ownership

- `_static/ai-assistant.js`: `onChange` handler of `_buildEndpointConfigSheet`

## Edge cases to cover

- the helper is closed while the profile changes

## Proposed direction

Call `_refreshSnippet()` there.

## Verification / acceptance criteria

- UI case `endpoints.conf-helper-agrees` passes and loses its `known` entry.
