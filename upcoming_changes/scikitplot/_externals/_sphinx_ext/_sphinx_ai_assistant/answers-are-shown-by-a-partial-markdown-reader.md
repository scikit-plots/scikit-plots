---
title: "_sphinx_ai_assistant: answers lose tables, numbering and characters of code"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: answers lose tables, numbering and characters of code

## Summary

Models answer in Markdown. The panel reads it with a chain of regular expressions that covers a part of it, and changes the text of inline code.

## Why it matters

Confuses, and misleads: code that is shown wrong is copied by hand and fails. Steps lose their order. Tables, the usual form of a parameter list, are unreadable.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

| The model writes | The reader sees |
|---|---|
| `` `f(*args, **kwargs)` `` | f(args, kwargs), partly in italics |
| `` `x[i](http://a.b)` `` | a link inside the code |
| `2 * 3 * 4` | the first star is gone, "3" in italics |
| three steps with a code block after each | 1. 1. 1. |
| a table | lines with bars and dashes |
| a list inside a list | one flat list |
| `~~~` code, `> quote`, `- [x]`, `~~text~~` | the raw characters |

## Root cause / current understanding

`_mdToHtml` puts `<code>` into the text first and runs the rules for bold, italics and links over the same text afterwards. Lists are found line by line, without depth or the number they start with. Tables, quotes and tilde fences have no rule.

## Expected behavior

What the [GitHub Flavored Markdown specification](https://github.github.com/gfm/) says for these blocks. Inline code is shown letter by letter. The safety rule stays: text is escaped first, only known tags are written, only `http(s)` links.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_mdToHtml`, `_makeSectionsCollapsible`
- `_static/ai-assistant.css`: tables that scroll inside the bubble, quotes, task lists

## Constraints and non-goals

No library from another server: the file explains why (blocked networks, offline docs). HTML from a model is never let through.

## Edge cases to cover

- a table or a fence that is still being written
- a table wider than a phone
- `**` alone, `snake_case`, `a*b`, a backtick without a partner
- 5,000 lines: the reader must stay linear
- the hostile answers of the existing cases

## Proposed direction

1. Small and first: take inline code out of the text as fences and formulas already are, and put it back last.
2. Then replace the block rules by one pass over the lines (fence, heading, table, quote, list with depth and start number, paragraph) that calls the inline rules for text only.

## Verification / acceptance criteria

Remove `known` from `answer.inline-code`, `answer.table` and `answer.numbered-steps` in `docs_stack_ui_data/cases/assistant-answer.json`. The examples of the specification for the supported blocks become a table test. The hostile cases still pass.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
