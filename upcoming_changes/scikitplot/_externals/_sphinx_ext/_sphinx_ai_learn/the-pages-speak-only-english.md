---
title: "_sphinx_ai_learn: the pages speak only English, also on a site in another language"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "a look at large encyclopedias in several languages, for the plan of a template for any subject (2026-12-31)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the pages speak only English, also on a site in another language

## Summary

Priority 2. A site sets `language = "de"` in `conf.py`. The search and the menus of the theme are German then, and everything of AI Learn
stays English: forms, buttons, messages, names of sections. The model is not told in which language it writes, either.

## Why it matters

The template is for any subject and for anybody: a school, a club, a family. Many of them do not read English. A screen reader reads the
page aloud as German, because the page says that it is, and nobody understands "What do you want?" that way (WCAG 3.1.2).

## Current evidence

Seen on 2026-12-31 with the code of this directory.

- A site was built with `language = "de"` and the page of a new topic. The page has `<html lang="de">` and "Suche" from the theme, and
  "What do you want?", "For whom", "Generate draft" and "Delete draft…" from AI Learn.
- The templates in `_templates/learn/` have about 280 pieces of English text with 1,260 words. More stands in the scripts, in `_form.py`
  and in `_registry.py`. One text of the whole extension can be translated: the title of a page in `_versions.py`.
- 20 of the 22 stored requests (`docs_stack_ui_data/requests/learn-requests.json`) name no language in which the answer is written. The
  two of a video say `"language": "en"`, because `media-generation.js` has it written down, whatever the site is.
- Dates and "5 minutes ago" are in the language of the page already (`topic.js`, `explore.js`).

## Root cause / current understanding

Verified: the words stand where they are used, and no step looks them up. Sphinx has catalogs of translations for its extensions
(`sphinx.locale`), and `_versions.py` uses them. A script gets no words from the build.

## Expected behavior

1. **The model writes, and a film speaks, in the language of the site**, unless the reader's own words are in another one. This is one sentence in each
   request, and works before anything else here.
2. **The words of the pages** come from one catalog for each language, for the templates and for the scripts. A word that is not translated
   yet stays English, and that part of the page says so with `lang="en"`.
3. **A site can change single words** without a whole translation: a "Topic" is a "Lesson" (`one-template-for-any-subject-domain.md`, the pack).
4. The names of kinds and sections in a record do not change: they are data. Only what a reader sees changes.

## Affected paths and ownership

`_templates/learn/`, `_static/*.js`, `_form.py`, `_registry.py`, `_sphinx.py`, `_static/entry-draft.js`, `section-generation.js` and
`media-generation.js` for the requests.

## Constraints and non-goals

- No second server and no translation by a model while a page is read.
- A page that is not translated costs nothing: no empty catalog is loaded.
- Texts of records are not translated here. One record in several languages is a question of the plan for any subject.

## Edge cases to cover

A language from right to left; words that need another form for one, two and five things; a language that Sphinx has no catalog for; a site
with one build for each language; a wish in another language than the site; a word that is longer than its button.

## Verification / acceptance criteria

- A German site shows no English word of AI Learn on the page of a new topic, once the German catalog is whole.
- With an incomplete catalog the page is built, and the test names the missing words.
- The request of a German site asks for a German text, and one with an English wish for an English one.
- An English site is built byte for byte as before.

## Documentation impact

The README of the extension and the guide of the template: how to set a language, and how to help with a translation.

## Release-note promotion

An enhancement fragment per pull request.
