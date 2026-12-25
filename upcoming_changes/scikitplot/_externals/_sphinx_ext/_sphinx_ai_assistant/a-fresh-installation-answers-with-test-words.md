---
title: "_sphinx_ai_assistant: A fresh installation answers with test words, a wrong warning and a missing picture"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: a site with nothing set"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: A fresh installation answers with test words, a wrong warning and a missing picture

## Summary

Somebody adds the extension to a site, sets nothing, builds it and asks. The answer is meant for tests:

```text
Stub echo · browser-local fallback
- upstream called: false
- proxy endpoint: not configured
- user message chars: 6
- available local modes: echo, mirror, error, hostile, qa, slow
```

On every page the console says "[ai-assistant][effort-config] Configured effort levels were invalid", although nothing was configured, and the picture `animated_gif/dancer_anim.gif` is not found (404).

## Why it matters

It is the first thing that a new site owner sees. It does not say what to do, and the warning sends them to look for a mistake that they did not make.

## Current evidence

Main commit `05fd59ec`. A new Sphinx site with the theme *alabaster*, only `_sphinx_ai_assistant` and `_sphinx_feedback` in `extensions` and no setting of them. Chrome, from a server and from the disk.

## Root cause / current understanding

- Without settings the model in use is the test model *echo*, so `_panelLocalStubReply` answers. `_panelStubReply`, which says what to set in `conf.py`, is reached only with another model.
- `_cfg_effort_levels` gives `[]` for "not set". `_applyEffortLevelsOverride` takes only `undefined` and `null` for "not configured", and calls `[]` invalid.
- `_createDancer` asks for a file that is in `docs/source/_static/` of the main site and not in the extension. The 🕺 that takes its place comes only after the 404.

## Expected behavior

- One plain answer: no AI is connected yet, for a reader; and how to connect one, for the owner, with a link to the README.
- No warning for a value that nobody set. No request for a file that is not there.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_panelLocalStubReply`, `_panelStubReply`, `_applyEffortLevelsOverride`, `_createDancer`
- `__init__.py`: `_cfg_effort_levels`

## Constraints and non-goals

- The modes `mirror`, `error`, `hostile`, `qa` and `slow` stay for tests, when somebody chooses them.
- A panel without a model stays possible (level 1 in the README).

## Edge cases to cover

- the documentation is opened from the disk
- a site that has models but no proxy, or a proxy but no models
- a value for the levels that is really wrong: the warning stays

## Proposed direction

One function for "nothing is connected". `None` instead of `[]` for a value that is not set. The picture goes into the extension, or the site names it.

## Verification / acceptance criteria

A site without settings in the browser tool: the first answer has no word of the list above, the console is empty, and every request is answered. The tool has no such site yet; it belongs to the repair.

## Documentation impact

README, "Start here".

## Release-note promotion

One fragment, type `fix`.
