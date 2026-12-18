---
title: "_sphinx_ai_assistant: Nebius Token Factory can serve text only as an anonymous custom backend"
status: open
kind: "other"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Generation-endpoint review of _sphinx_ai_learn, _sphinx_ai_assistant and the AI Learn template, checked on main 92aeb732 (2026-12-18)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Nebius Token Factory can serve text only as an anonymous custom backend

## Summary

Nebius Token Factory is OpenAI-compatible (`https://api.tokenfactory.nebius.com/v1`, `NEBIUS_API_KEY`). The proxy can reach it today only as Path 1 (`BACKEND_URL`, `BACKEND_AUTH_TOKEN`), where it appears as the `custom` adapter with no model catalog of its own. Nebius's deprecation notice states that its Text-to-Image API and UI were disabled on 2026-04-13, so Token Factory can back text and document generation only; its model catalog has also changed several times in 2026.

## Why it matters

Operators get no Nebius preset, the catalog cannot name the provider, and a hard-coded model list would go stale.

## Current evidence

- `BACKEND_RESOURCE_ADAPTER` accepts only the names in `provider_names()`; there is no `nebius` adapter.
- Nebius Token Factory documentation, 'Model deprecation info: Mar 2026': Text-to-Image models disabled in API and UI on Apr 13, 2026.
- Related code exists: `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/app.py`.

## Root cause / current understanding

Path 1 was designed for a generic custom backend.

## Expected behavior

A `nebius` text adapter (server-held key) whose model list is read live from `/v1/models` and bounded, shown in `generation_catalog` as provider `nebius` for text and document; no Nebius image backend is advertised.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/_providers/`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/app.py`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/README.md`

## Constraints and non-goals

Proxy-only credentials (maintainer decision 2026-12-18). Do not hard-code Nebius model ids; read them from the account's catalog.

## Edge cases to cover

- The live catalog request fails at startup
- A model retired between catalog read and request
- A key with no Serverless models

## Proposed direction

Add the adapter and a README recipe; cache the catalog with a TTL; reject models not in it with the existing `PROXY_MODEL_NOT_ALLOWED` code.

## Verification / acceptance criteria

- A mock-transport test reads a catalog, routes a chat request and maps a retired model to `PROXY_MODEL_NOT_ALLOWED`
- `generation_catalog` shows `nebius` text backends

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
