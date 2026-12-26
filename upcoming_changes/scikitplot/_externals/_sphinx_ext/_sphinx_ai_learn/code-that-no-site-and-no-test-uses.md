---
title: "_sphinx_ai_learn: an older interface and two browser tests that nothing uses"
status: open
kind: "other"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
decision: "None of the three sites uses the old directive `ai-learn`, but it is public: may it go?"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "api"
towncrier_fragment: ""
---

# _sphinx_ai_learn: an older interface and two browser tests that nothing uses

## Summary

The extension still ships its first interface, two large browser test files that nothing runs, and names in its templates that no style or script reads.

## Why it matters

Whoever changes a list finds two implementations, and two sets of tests of which one never runs. It is about 120 KiB in every copy of the extension.

## Current evidence

Main commit `e4c01f92`; searched in `scikit-plots`, `learn` and `sphinx-ai-learn-template`.

| What | Size | Who uses it |
|---|---|---|
| directive `ai-learn`: `ai-learn.js`, `ai-learn.css`, `LearnDirective`, `LearnRoot`, `_resolve_routes`, `_page_assets` | 41 KiB of assets | no page of the three sites; only its own tests |
| `tests/_browser/topic-pages.cjs`, `learn-ui.cjs` | 79 KiB | no workflow, test, tool or text names them; unchanged since 2026-10-05, while `_static` changed 16 times |
| classes `next-steps-container`, `next-step-button`, `message-action-button-text` | three templates | no style, no script |
| `data-collection-home` | the page of the collections | no style, no script |

## Root cause / current understanding

The JSON-first pages of October replaced the directive. Its drafts, its editor and its own way to generate text were never taken out.

`migrate` and `migratePreference` (`topic.js`) look for marks under `learn-page:v1:<site>:<record>:<revision>:`. The revision changes with
every change of the content, so a published site has not found one since October 2026.

## Expected behavior

One interface. What the browser tests checked is a case in `docs_stack_ui_data/cases/` or a Node test beside the others.

## Constraints and non-goals

The directive is public, so taking it out is the maintainer's decision. The project removes before 1.0 without a deprecation.

## Edge cases to cover

`ai-learn-models` is another directive and stays. Drafts that a reader kept with the old interface (`skplt-learn-ai:v1:`): no published page could make one.

## Verification / acceptance criteria

The suites of `_sphinx_ext` and the UI cases pass; `git grep` finds none of the names.

## Release-note promotion

An `api` fragment for the directive.
