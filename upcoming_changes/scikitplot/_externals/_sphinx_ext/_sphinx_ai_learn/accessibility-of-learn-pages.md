---
title: "_sphinx_ai_learn: contrast, targets and headings below WCAG 2.2 AA"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "page-by-page audit of the docs stack in a real browser (2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: contrast, targets and headings below WCAG 2.2 AA

## Summary

Priority 3. A crawl of all 119 pages of the template site at four sizes found no script
error and no broken link, and these accessibility defects.

## Current evidence

axe-core and layout checks, 2026-12-22:

| Finding | Where |
|---|---|
| Text contrast 2.52 (white on `#3fb1c5`) | the current item of the studio menu, dark mode, all nine studios |
| Text contrast 4.17 (`#0a7d91` on `#e4f1f3`) | the selected context tab, light mode |
| Text contrast 4.37 (`#0a7d91` on `#f3f4f5`) | tags on Topic pages |
| Heading levels skipped | Topic pages and their skills, prompts and evidence pages |
| Touch targets under 24 px | `summary` on "Continue Learning", buttons on the Open Problems list |
| Sideways scrolling at 390 px | `audios/new.html` and two others |
| Reason for a disabled button only in `title` | all nine studios, YouTube button |

UI audit `learn-catalogue`, 2026-12-23, axe-core 4.14, all lists in light and dark, computer and phone:

| Finding | Where |
|---|---|
| The spoken name is not the visible one (WCAG 2.5.3): "Display up to" is "Maximum items displayed", "↓ Desc" is "Descending order; activate to reverse" | the options of every list; prompts, skills and collections |
| The head of a column is spoken as "Sort by topic title", without `aria-sort` | Topics, Open Problems, Sources |
| "Added2026-10-01" is read as one word | rows of a list on a phone |

## Expected behavior

No axe violation (WCAG 2.2 A and AA, best practice) on any page in light or dark, and no
sideways scrolling from 320 px.

## Proposed direction

Fix the colour tokens once in `topic.css` instead of each use, and make heading levels a
parameter of the shared templates.

## Verification / acceptance criteria

The crawl runs in CI on the template site and reports zero.

## Release-note promotion

A fix fragment.
