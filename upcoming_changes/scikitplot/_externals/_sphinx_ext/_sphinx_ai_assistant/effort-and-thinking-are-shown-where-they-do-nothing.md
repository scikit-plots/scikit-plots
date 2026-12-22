---
title: "_sphinx_ai_assistant: Effort, Thinking and \"Coming soon\" fill the model sheet and do nothing"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-models"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Effort, Thinking and "Coming soon" fill the model sheet and do nothing

## Summary

Below the list stand five effort buttons, a switch, two editors and four "Coming soon" lines. For every model of the test proxy they are inactive, and both sites have `ai_assistant_panel_reasoning = False`. Declaring support in the form is not enough to use Thinking.

## Why it matters

Confuses: most of the sheet below the list cannot be used, and the explanation is for the owner of the site.

## Current evidence

Main commit `ef74a93f`, local build with the test proxy, Chrome. Main on a computer and learn on a phone, each seen at least twice.

- Every offered model: the buttons are inactive, with "The active model has no safe declared mapping for these settings … configure a validated mapping below or in conf.py".
- An own model with **Thinking support: Supported**: the switch stays inactive and nothing says why. It works only after **Customize**, **Claude · Adaptive**, **Save** in another part of the sheet. The request then holds `thinking: true`.
- **Effort support: Supported** works at once, and the chosen level is in the request.
- "Coming soon": Temperature, Context window, Tool routing, System prompt. They lead nowhere.

## Root cause / current understanding

`_appendModelSheetSections` always draws all sections. `_reasoningSupport` has a default field for effort of an OpenAI-like provider but none for thinking, and the form does not say so.

## Expected behavior

A setting is shown when it has an effect. What does not exist is not in the interface.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_appendModelSheetSections`, `_reasoningSupport`, `_appendModelCustomSection`

## Edge cases to cover

- the model is changed while the sheet is open
- the proxy starts to report support in `/health`
- a saved effort that the new model does not support

## Proposed direction

1. Hide Effort and Thinking for a model without support, with one line at most. Source: [NN/g, progressive disclosure](https://www.nngroup.com/articles/progressive-disclosure/).
2. Remove "Coming soon". Source: the question "Leftover" of `.claude/ui-audit-prompt.md`.
3. In the form, **Thinking support** asks for the kind (Adaptive, Budget, Yes or no) instead of "Supported".

## Verification / acceptance criteria

Remove `known` from `models.thinking-supported-can-be-used` in `docs_stack_ui_data/cases/assistant-models.json`.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
