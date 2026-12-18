---
title: "_sphinx_ai_learn: a site without _sphinx_ai_assistant has no generation runtime"
status: open
kind: "other"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "Generation-endpoint review of _sphinx_ai_learn, _sphinx_ai_assistant and the AI Learn template, checked on main 92aeb732 (2026-12-18)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a site without _sphinx_ai_assistant has no generation runtime

## Summary

`ai_learn_runtime` accepts only `none` and `assistant`. `assistant` loads the whole `_sphinx_ai_assistant` extension (chat panel, model picker, endpoint profiles; about 13 MB vendored); `none` leaves the generation studios with no endpoint. A Learn-only site, such as the AI Learn template, cannot generate anything and has nowhere to configure a stub, an HF Space or another endpoint.

## Why it matters

The template and other Learn-only sites cannot show what the studios do, and users cannot add their own endpoint without adopting the full assistant.

## Current evidence

- `ai_learn_runtime` validation in `_sphinx.py` raises unless the value is `none` or `assistant`.
- The template's `site.toml` defaults to `runtime = "none"` and vendors only `_sphinx_ai_learn` and `_sphinx_collection`.
- Related code exists: `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_sphinx.py`.

## Root cause / current understanding

Endpoint profiles, stub models and the model picker were built inside `_sphinx_ai_assistant`; Learn reads them through `window.AI_ASSISTANT_MODEL_API` / `AI_ASSISTANT_CONFIG`.

## Expected behavior

`ai_learn_runtime = "endpoint"`: Learn ships a small endpoint picker (profiles: stub, an HF Space proxy, any proxy URL) using the same profile schema as the assistant, and reads availability from `generation_catalog`. When the assistant is also loaded, the assistant still owns the choice.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_sphinx.py`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_static/generation-ui.js`
- the AI Learn template (`site.toml`, docs)

## Constraints and non-goals

Credentials stay on the proxy (maintainer decision 2026-12-13: the browser never holds a provider key). The stub profile must work offline and say it is a test backend.

## Edge cases to cover

- Both runtimes configured on one site
- A profile URL that is not https or points at a private network
- A runtime whose catalog says `unavailable` for every modality

## Proposed direction

One shared profile schema (validated at build time) used by both extensions; a Learn-owned picker rendered only for `endpoint`; then the template exposes it from `site.toml`.

## Verification / acceptance criteria

- A Learn-only site with `runtime = "endpoint"` and the stub profile runs every studio end to end in test mode
- The same profile dict validates identically in both extensions

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
