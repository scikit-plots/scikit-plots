---
title: "_sphinx_ai_learn: a table, a check box or a bold word in a text is shown as signs"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "a checklist, an inventory, an animal and a building as topics of the template (2026-12-24)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a table, a check box or a bold word in a text is shown as signs

## Summary

A text of a record knows paragraphs and lists. Everything else that people and models write every day stays as the
signs that they typed.

## Why it matters

The template is for any subject (`DESIGN.md`, "What it is"). An inventory is a table and a checklist is made of check
boxes. Without them these two subjects cannot use it, although all the rest works.

## Current evidence

Made with `tools/learn_content.py new topic --section ...` in a copy of the template, seen in Chrome on 2026-12-24:

| Written | Shown |
|---|---|
| `- [ ] Tell the neighbours` | a list item with the text `[ ] Tell the neighbours` |
| three lines of `Drill / 2 / A1` between bars, with a row of `---` | one paragraph with all the bars |
| `Leave by the **nearest** exit.` | the two pairs of stars |

An answer to a question of *Continue Learning* already shows bold words and code (`inline` in `answer.js`), so one
sentence looks different as an answer and as a published text. On Learn, 1 of 595 files with text has bold words, none
has a table or a check box: nobody writes what is not shown.

## Root cause / current understanding

Verified: `text_blocks` in `_pages.py` and `textBlocks` in `_static/text-generation-ui.js` are one rule in two languages,
and it splits a text into paragraphs and lists only. `test_text_blocks_js.py` compares the two.

## Expected behavior

- A table with a head, a list of check boxes, bold and slanted words, and code are shown as what they are: in a published
  text, in a draft and in an answer, on a screen, on paper and in a PDF.
- A check box shows the state that the text has. It is not a switch: who may tick it, and where that is kept, is phase 2,
  "Typed fields", of `one-template-for-any-subject-domain.md`.
- What is not known stays a text, letter by letter.

## Affected paths and ownership

`_pages.py`, `_static/text-generation-ui.js`, `_static/answer.js`, `_static/topic.css`, and `plainText` for copies.

## Constraints and non-goals

- A text stays data (`DESIGN.md`, rule 8): no HTML, no reST role, no picture and no link from a text. The page is made
  of nodes, never of markup.
- No Markdown library: the site needs none today, and the two copies must stay equal.

## Edge cases to cover

A table with one column, with a missing or an extra cell, with a bar inside a cell, with 30 columns on a phone, with 1,000
rows; a row of `---` without a head; `2 * 3 * 4` and `snake_case_name` stay as they are; `**` without an end; a list with
and without check boxes; right to left; a text cut off by a model inside a table.

## Proposed direction

One pull request: the shared rule gives two more kinds of blocks, `table` and `checks`, and one function reads the words
inside a line for both places. A wide table scrolls in itself.

## Verification / acceptance criteria

- One list of texts with the expected blocks, read by the Python test and by the browser test.
- The pages of Learn do not change, except the one file with bold words.
- UI cases on desktop and phone.

## Documentation impact

The authoring guide of the template and the README of the extension name what a text can hold.

## Release-note promotion

An enhancement fragment.
