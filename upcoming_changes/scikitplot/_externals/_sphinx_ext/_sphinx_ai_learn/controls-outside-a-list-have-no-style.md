---
title: "_sphinx_ai_learn: buttons beside a list look like words"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: buttons beside a list look like words

## Summary

**Bookmarks** and **Collections** above each list are made as buttons and look like loose words. **Load 12 more** below the prompts is a grey button of the browser, too pale in dark mode.

## Why it matters

Confuses: nothing shows that these can be pressed.

## Current evidence

Main commit `add5799f`, Chrome, template and learn. Each seen twice.

- The two links have the class `learn-button`, whose border is `1px solid var(--learn-line)`. Computed: `border: 0px`.
- Topic Prompts in dark mode, **Load 12 more**: contrast 3.62 to 1, axe-core 4.14. WCAG 2.2, 1.4.3 asks for 4.5.

## Root cause / current understanding

`topic.css` defines `--learn-line`, `--learn-soft` and `--learn-accent` only inside `.learn-page`, `.learn-explorer` and `.learn-user-library`, and its rules for buttons name the same three. `.learn-index-explorer-masthead`, `.learn-prompt-library` and `.learn-skill-library` stand outside. A border with an unknown variable is no border.

## Expected behavior

The variables hold for every part of the extension, so a new container cannot forget them: define them on `:root`. The rules for buttons and menus follow a class, not a list of containers.

## Verification / acceptance criteria

A test that reads `topic.css`: each variable `--learn-…` that is used is defined on `:root`. The accessibility crawl of `docs-stack-audit-harness-not-in-repo.md` finds no contrast below 4.5 on these pages.

## Release-note promotion

Required: readers see it.
