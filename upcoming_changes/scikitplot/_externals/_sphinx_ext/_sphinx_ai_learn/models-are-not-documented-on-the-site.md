---
title: "_sphinx_ai_learn: a site has no page that lists its models and generation backends"
status: open
kind: "docs-contract"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "Generation-endpoint review of _sphinx_ai_learn, _sphinx_ai_assistant and the AI Learn template, checked on main 92aeb732 (2026-12-18)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a site has no page that lists its models and generation backends

## Summary

Stub models are switched on only through `ai_assistant_panel_stub_models` and listed only inside the assistant's chat-panel picker. A reader of a Learn site (and of the template) cannot see which models or backends exist, which are test-only, or what each modality needs, without opening the panel.

## Why it matters

New users cannot discover what the studios can do on a given site, and maintainers cannot review a site's model setup from its documentation.

## Current evidence

- `ai_assistant_panel_stub_models` and `ai_assistant_panel_api_models` are assistant settings; `_sphinx_ai_learn` renders no model list.
- Related code exists: `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/__init__.py`, `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_example_conf.py`.

## Root cause / current understanding

Model configuration has no documentation renderer.

## Expected behavior

A directive renders a 'Models and endpoints' page from the configured profiles (build time) and, where a runtime is set, links the live `generation_catalog` for the current state.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/`
- the AI Learn template docs

## Constraints and non-goals

The build makes no network calls (Learn's existing rule): the page shows configuration at build time, and the live state only in the browser.

## Edge cases to cover

- No runtime configured
- Stub-only configuration
- A profile without a label

## Proposed direction

Add the directive; the endpoint runtime (`ai_learn_runtime = "endpoint"`) now gives Learn-only sites the same model list to show. Then use it in the template.

## Verification / acceptance criteria

- The template builds a Models page in strict mode
- The page lists test backends as test

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
