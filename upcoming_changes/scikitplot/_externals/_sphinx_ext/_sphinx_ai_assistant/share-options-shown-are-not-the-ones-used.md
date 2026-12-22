---
title: "_sphinx_ai_assistant: The privacy settings shown are not the ones used"
status: open
kind: "security"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: The privacy settings shown are not the ones used

## Summary

Choosing another destination changes what is shared, but the sheet keeps showing the old setting.

## Why it matters

Leaks data: the sheet says **Minimal**, nothing is ticked, and the published link has the page title. In the other direction a preview that says **Standard** holds times, model and ratings.

## Current evidence

Main commit `094ba252`, local build with the test proxy, Chrome. Seen on main and on learn, computer window, unless a line says otherwise.

1. Open the sheet, choose **Global link**, **Content & privacy**, **Minimal**.
2. Press **Local preview**, then **Global link** again. Badge, pressed button and boxes still say **Minimal**.
3. **Create global link**: the request has `"page_title":"Plotting a ROC curve — scikit-plots"`.

Without any press: the sheet opens with **Local preview** and says **Standard**, only **Page title** is ticked. The JSON of the preview has `ts`, `model_id`, `page_url` and `exported_at`.

## Root cause / current understanding

`_selectDestination` sets `contentPreset` and `contentOptions` itself instead of calling `_setPreset`, which draws them. It also overwrites a preset that the reader chose.

## Expected behavior

The sheet shows exactly what is used. A setting the reader chose stays when the destination changes.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_selectDestination`, `_setPreset` in `_buildConversationShareSheet`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- the reader chose **Complete** for a file and then **Global link**: ask or go back to the careful default, and show it
- **Customize** stays, as today
- a new chat resets to **Standard** while **Local preview** is chosen

## Proposed direction

One function sets preset, options and what is shown. The default of a destination applies only until the reader chooses. Source: `UI_DESIGN.md`, "true" comes first, and rule 8.

## Verification / acceptance criteria

Remove `known` from `share.shown-setting-is-used` in `docs_stack_ui_data/cases/assistant-share-export.json`.

## Documentation impact

none, except the texts of the sheet

## Release-note promotion

One fragment, type `fix`.
