---
title: "_sphinx_ai_assistant: the list of shortcuts shows keys that do nothing here"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-info-sheets"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the list of shortcuts shows keys that do nothing here

## Summary

**Keyboard shortcuts** always lists three keys for the microphone, also in browsers that have no speech recognition. What Escape does is explained only in a tooltip.

## Why it matters

Confuses. In Firefox the reader holds Space and nothing happens; on a phone there are no keys at all, and no tooltip.

## Current evidence

Main commit `16d3711a`, local build with the test proxy, Chrome.

- Learn, computer, with `SpeechRecognition` removed as in Firefox: the panel shows no microphone, the list still has “Hold to speak”, “Release to stop and transcribe”, “Stop microphone capture”.
- The order in which Escape works (microphone, answer, filter, sheet, panel) is in the `title` of the row.
- Learn, phone: the same list of 20 keys.

## Root cause / current understanding

`_buildKeyboardShortcutsSheet` looks at two settings of the site and not at `_speechSupported()`. The keys of the menu come from `_MENU_ITEMS`, but the conditions for showing them are repeated by hand.

## Expected behavior

The list holds the keys that work now. The explanation of Escape is text.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildKeyboardShortcutsSheet`

## Edge cases to cover

- a browser that gets speech recognition later, or loses the permission
- a tablet with a keyboard: do not hide the list only because the screen can be touched
- macOS shows its own key names, as today

## Proposed direction

Ask the menu which entries it holds instead of repeating the conditions, and `_speechSupported()` for the microphone. Put the sentence about Escape below the row.

## Verification / acceptance criteria

- UI case `info.escape-is-explained` passes and loses its `known` entry.
- A test builds the list without `SpeechRecognition` and finds no key for the microphone.
