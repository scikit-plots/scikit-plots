---
title: "_sphinx_ai_learn: every page loads all studios and asks the AI proxy"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "efficiency"
towncrier_fragment: ""
---

# _sphinx_ai_learn: every page loads all studios and asks the AI proxy

## Summary

Every page of a site with AI Learn loads all scripts of the extension, also the home page and pages that have nothing to do with it. On a site with an endpoint, opening any page asks the AI proxy. Each list holds a block of data that nothing reads.

## Why it matters

- Slow on a phone: 15 scripts, 286 KiB before compression. A list needs one of them, 44 KiB.
- The proxy hears of every page a reader opens, without a press. On the public template that is the shared Space: it is woken, and its limits are used up by people who only read.

## Current evidence

Main commit `e4c01f92`, Chrome, template and learn. Each seen twice.

- Template: `index.html`, `guide/index.html` and `learn-ai/topics/index.html` load the same 15 scripts and send `GET /` to the proxy (`discover` in `endpoint-runtime.js`).
- Learn: 14 of them on each page, `endpoint-runtime.js` is left out.
- `learn-section-registry`: 27 KiB of JSON in each list, 48 % of an empty one. No script, style or test names it.

## Root cause / current understanding

`setup_pages` (`_pages.py`) and `_configure` (`_sphinx.py`) add the scripts for the whole site. The comment there says that `html-page-context` is too late in some themes; `_page_assets` uses exactly that event for `ai-learn.js`, and `test_sphinx_build.py` proves that it works. `section_registry` is written by `ExplorerDirective.run` into three templates.

## Expected behavior

A page loads what its own content uses. A page without a studio asks no proxy.

## Constraints and non-goals

`endpoint-runtime.js` belongs to the work on the studios. This note only decides on which pages it stands.

## Proposed direction

In `html-page-context`, add the scripts by what the page holds: `topic.js` for lists and records, the studio scripts for pages with a studio. A site on the `assistant` runtime keeps the Assistant everywhere. Remove `section_registry`.

## Verification / acceptance criteria

Remove `known` from `catalogue.light-page`. A build test names the scripts of a list, a record, a studio and a page outside AI Learn, for `html` and `dirhtml`.

## Release-note promotion

Required: an efficiency fragment.
