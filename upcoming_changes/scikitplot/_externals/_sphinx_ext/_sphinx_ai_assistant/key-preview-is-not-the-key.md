---
title: "_sphinx_ai_assistant: the key shown while typing a profile name is not the key it gets"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the key shown while typing a profile name is not the key it gets

## Summary

The form shows “Auto-key” while the name is typed. For names in other scripts it says “(enter a name)”, and for a name used before it leaves out the number.

## Why it matters

The key is what the owner of a site writes into `conf.py`. A reader with a Cyrillic, Arabic or Chinese name is told to enter a name that is there.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

- Name `Мой прокси`: preview “(enter a name)”, key `custom_`; a second such name gets `custom__2`.
- Two profiles named *Alpha*: preview `custom_alpha`, key `custom_alpha_2`.

## Root cause / current understanding

The preview has a copy of the rule (40 characters, no number). `_keyFromLabel` (50 characters) and `addCustomProfile` (the number) make the real key.

## Expected behavior

The preview is the key. A name without Latin letters gets a readable one such as `custom_profile`.

## Affected paths and ownership

- `_static/ai-assistant.js`: `fNameInp` handler, `_keyFromLabel`, `addCustomProfile`

## Edge cases to cover

- a name of 100 characters
- a key typed by hand wins

## Proposed direction

One function in the registry returns the next free key for a name; the preview and `addCustomProfile` both call it.

## Verification / acceptance criteria

- UI case `endpoints.key-preview` passes and loses its `known` entry.
