---
title: "_sphinx_ai_assistant: a wrong address in \"Add custom profile\" gives an empty message"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a wrong address in \"Add custom profile\" gives an empty message

## Summary

Adding a profile with an address that is not allowed shows a red box without a word in it.

## Why it matters

The form refuses and does not say why. The reader cannot go on.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

- **Add custom profile**, name `A`, address `proxy.example.com` (or `javascript:alert(1)`), **Add Profile**: an empty red box under the form, and an empty message under the field.
- `http://169.254.169.254`: the small label beside the field says that the address is blocked; the box is empty too.

## Root cause / current understanding

`_EP.validateUrl` returns `{ok, url, error, code}`. The submit handler and `_wireUrlValidation` read `reason`, which does not exist. The advanced form reads `reason || error` and shows the sentence.

## Expected behavior

The message names the problem and the next step: "The address must start with https://".

## Affected paths and ownership

- `_static/ai-assistant.js`: `_wireUrlValidation`, the submit handler of the add form

## Edge cases to cover

- an address without a scheme, with `http:`, with a private host, with a name and password in it
- the message goes away when the address is right
- a screen reader hears it

## Proposed direction

Read `error` in both places. A test calls the validator with each kind of wrong address and looks for a sentence in the form.

## Verification / acceptance criteria

- UI case `endpoints.wrong-address` passes and loses its `known` entry.
