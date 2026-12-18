---
title: "_sphinx_ai_learn: each generation studio discovers the runtime's capabilities on its own"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "Generation-endpoint review of _sphinx_ai_learn, _sphinx_ai_assistant and the AI Learn template, checked on main 92aeb732 (2026-12-18)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: each generation studio discovers the runtime's capabilities on its own

## Summary

The whiteboard, audio, video and document studios each fetch the runtime's capability document and read a different section of it (`provider_artifact_output`, `audio_generation`, `video_generation`, `document_generation`), each with its own rules: the whiteboard studio, for example, picks the first non-diagnostic image generator itself. Since PR 1184 the proxy publishes `capabilities.generation_catalog`, one row per modality with state, preferred backend, dependency and reason, but no studio reads it yet.

## Why it matters

Four copies of availability logic can disagree about the same deployment, and every new modality or backend kind needs four edits.

## Current evidence

- `_static/whiteboard-generation.js`, `audio-generation.js` and `document-generation.js` each call `runtimeJson(base + '/')`; `video-generation.js` has its own discovery.
- The whiteboard studio filters `provider_artifact_output.generators` for `kind === 'image'` and prefers `diagnostic !== true` itself.
- Checked by hand: the four studio files named above.

## Root cause / current understanding

Each studio was added with its own discovery before a shared view existed.

## Expected behavior

One shared reader in `generation-ui.js` fetches the catalog once per runtime base and every studio asks it for its modality's row.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_static/*-generation.js`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_static/generation-ui.js`

## Constraints and non-goals

Keep the server as the authority: the browser only reads the catalog. A runtime that publishes no catalog (an older proxy) must still be read through the existing sections until it is upgraded.

## Edge cases to cover

- An older proxy without `generation_catalog`
- A modality in `test` state (diagnostic renderer only)
- Discovery timing out or returning malformed JSON

## Proposed direction

Add `generationCatalog(base)` to `generation-ui.js` (cached per base, bounded, falling back to the per-section reading when the catalog is absent), then switch the four studios to it, one per change or together with a shared test harness.

## Verification / acceptance criteria

- All four studios report the same state as `generation_catalog` for the same runtime
- A browser harness covers live, test, unavailable and catalog-absent runtimes

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
