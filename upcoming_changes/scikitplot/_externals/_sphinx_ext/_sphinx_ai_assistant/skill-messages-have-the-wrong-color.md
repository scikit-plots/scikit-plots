---
title: "_sphinx_ai_assistant: Skill Generator says that it failed in green, and that it worked in red"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "copy buttons said that they copied when nothing was copied (2026-12-24)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Skill Generator says that it failed in green, and that it worked in red

## Summary

The messages of the Skill Generator are the wrong way round. A draft without errors is shown as an error, and
"Skill generation failed" as a success.

## Why it matters

A screen reader interrupts for an error and waits with a success. A reader who sees red starts again.

## Current evidence

Read in the code of commit `a891819e`, not yet tried in a browser. "SKILL.md copied" had the same fault and is repaired.

## Root cause / current understanding

`showNotification(message, isError)` takes *is it an error*. `_buildSkillGeneratorSheet` in `_static/ai-assistant.js`
passes *did it work*: `validationResult.errors.length === 0` after a draft, and `false` after a failure.

## Edge cases to cover

- a draft with errors, and one with warnings only
- the other calls with `false` after something that did not work, such as "Skill Generator is disabled by this documentation site."

## Proposed direction

Pass whether it is an error. Look through all calls of `showNotification` with a second argument.

## Verification / acceptance criteria

A UI case: *Generate draft* on a page gives a message without the class `error`; a failure gives one with it.

## Release-note promotion

Required: readers see it.
