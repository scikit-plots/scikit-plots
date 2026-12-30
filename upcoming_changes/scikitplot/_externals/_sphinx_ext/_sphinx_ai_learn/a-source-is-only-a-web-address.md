---
title: "_sphinx_ai_learn: a source without a web address cannot be added"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "work on how content is created (2026-12-30)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a source without a web address cannot be added

## Summary

Priority 4. The form for a source asks for a web address that begins with https, and refuses everything else: a printed book, a paper by its
number, a folder in an archive. The maintainer decided on 2026-12-30 that an address or words are enough.

## Why it matters

A source is anything that somebody can check (`DESIGN.md`). For many subjects the best ones are on paper. Today a contributor leaves
them out, or enters an address that does not say the same.

## Current evidence

The site `template` of `docs_stack_ui.py build`, on main `fff18934`. *Add a Source* marks *Web address* as required. Without one the form says "A source needs its address. Enter it."
On the command line `learn_content.py new source` says "a source needs --url". The number of a paper alone, `10.1000/xyz123`, is refused as an address.

## Root cause / current understanding

Verified: `public_url` in `_schema.py` is asked for every source, `_publication.py` requires `draft.url`, and `missing()` in
`record-generation.js` stops without it. `_join.py` knows a paper number only inside of an address.

## Expected behavior

One field, *Where is it?*, and the page recognizes what was entered: an address, the number of a paper, the number of a preprint, or words
such as "ISBN 978-0-00-000000-2, chapter 3". The table is in `CREATING.md`, "Sources".

- The sentence below the field says what was recognized, while the reader types.
- A number becomes a link. Words are shown as they are, after "Where to find it".
- Nothing was entered: "Nobody has said where to find this source." The text of the source is then still needed.
- A site can switch on a look-up of title and authors. It names the server and needs a press of its own.

## Affected paths and ownership

`_schema.py`, `_publication.py`, `_join.py`, `_pages.py`, `_materialize.py`, `_form.py`, `_static/record-generation.js`,
`_static/generation-context.js`, `_templates/learn/generation-context.html`, `tools/learn_content.py` of the template.

## Constraints and non-goals

- One function recognizes a source, in Python and in the browser, with one list of examples that both are tested with.
- No provider is needed, and none is the only one. Not every server answers a page of another site: try it before it is offered.
- A record with an address stays as it is, letter by letter.

## Edge cases to cover

A number with "doi:" or a space before it, an address without https, `javascript:`, an address with a password, words from right to
left, words of 5,000 letters, two sources with the same number, one with a number and one with its address.

## Verification / acceptance criteria

- A book can be added, published and cited, and its page has no link that leads nowhere.
- Two entries of one paper, by number and by address, are recognized as the same.

## Documentation impact

The README of the extension, "Sources"; the guide of the template for authors.

## Release-note promotion

An enhancement fragment.
