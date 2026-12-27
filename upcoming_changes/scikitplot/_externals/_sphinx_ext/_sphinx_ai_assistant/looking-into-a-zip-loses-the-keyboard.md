---
title: "_sphinx_ai_assistant: after looking into a ZIP the keyboard is at the start of the page"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "repair of the broken ZIP that was added twice (#1540, 2026-12-27)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: after looking into a ZIP the keyboard is at the start of the page

## Summary

*Inspect contents* and *Edit selected files* on a ZIP in the question do not give the keyboard back. When their
window closes, or when the ZIP cannot be opened and no window comes, the keyboard is at the start of the page.

## Why it matters

Who uses only the keyboard has to go through the whole page again to get back to the question, and a screen reader
starts at the top. WCAG 2.2, 2.4.3 *Focus Order*. With a mouse nobody notices it.

## Current evidence

Main commit `4dc9b75`, small local copies of the main and the learn site without a proxy, Chrome, 1280 x 800. Each
line was seen twice on both sites; the first three also at 360 x 740.

Add a ZIP, go to its card with Tab, press Enter, go to the button, press Enter. Then:

| What | The keyboard is at | Presses of Tab back to the card: main / learn |
|---|---|---|
| *Inspect contents*, the ZIP cannot be opened | `body` | 55 / 45 |
| *Inspect contents*, close the list with Escape | `body` | 55 / 45 |
| *Inspect contents*, close the list with its button | `body` | 55 / 45 |
| *Inspect contents*, choose a file, *Add selected* | `body` | 55 / 45 |
| *Edit selected files*, close the window with Escape | `body` | 55 / 45 |
| For comparison: close the preview with Escape | the card | 0 / 0 |

## Root cause / current understanding

Verified, in `_static/ai-assistant.js`: the button *Inspect contents* calls `_closeAttachmentPreview(false)`, which
forgets the card that opened the preview. `_queueZipImport` then gives `null` as the trigger to
`_enqueueAttachmentImportJob`, which takes `document.activeElement` in its place. The button is hidden by then, so
that is `body`.

`_openZipEditWorkflow` gets a trigger, but it is the button inside the preview that it has just closed.

Tried in a scratch copy of `6e4b161`: remember the card, close with `true`, and hand the card on through `_queueZipImport`. The
first three lines of the table are then right on both sites. *Add selected* is not: `_renderComposerAttachments` draws
all cards anew, so the remembered button is gone.

Only read, not measured: the two ways to import a folder also give `null`.

## Expected behavior

The keyboard is back at the card of the ZIP, also when the cards were drawn anew. Is the card gone, it is in the
text field of the question. It never is at `body` while the panel is open.

## Affected paths and ownership

- `_static/ai-assistant.js`: the two buttons in the preview of an archive, `_queueZipImport`,
  `_attachmentImportAdvance`, `_openZipEditWorkflow`, `_closeZipEditLayer`

## Constraints and non-goals

- `test_zip_that_cannot_be_opened.mjs` calls `_queueZipImport` (#1540) and has to pass as before.
- Not the controls behind the open panel: that is `focus-moves-behind-the-open-panel.md`.

## Edge cases to cover

- a ZIP of an earlier question: its card is in the conversation, not in the question
- several lists that wait behind each other: only the last one gives the keyboard back
- the ZIP is removed from the question while its list is open
- *Edit selected files*: without a proxy its window opens and the keyboard stays at `body`, so Escape does nothing
  before the first Tab. With a proxy this was not looked at.

## Proposed direction

Remember the file and not the button, and look for its card when the window closes. One helper for both buttons.

## Verification / acceptance criteria

A new case in `docs_stack_ui_data/cases/assistant-files.json` goes through the table with the keyboard only and ends
with `focus-in` at the card. It fails before and passes after, on both sites, on a computer and on a phone.

## Documentation impact

None found: no page says where the keyboard goes.

## Release-note promotion

Required: readers notice it.
