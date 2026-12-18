---
title: "_sphinx_ai_assistant: image output has one real backend, pinned to OpenAI"
status: open
kind: "other"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Generation-endpoint review of _sphinx_ai_learn, _sphinx_ai_assistant and the AI Learn template, checked on main 92aeb732 (2026-12-18)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: image output has one real backend, pinned to OpenAI

## Summary

The proxy's image (and whiteboard) output registry has a stub executor and one real executor, OpenAI, pinned to `https://api.openai.com/v1/images/generations` with a fixed model. `PROVIDER_ARTIFACT_OUTPUT_ADAPTERS` rejects anything but `openai`. An operator cannot use Gemini, another hosted service, or their own endpoint (for example a model they deploy on a serverless GPU).

## Why it matters

Sites that cannot or will not pay for OpenAI images have only the test renderer; course-style self-hosted media endpoints cannot be connected.

## Current evidence

- `_providers/artifact_output.py` defines `_OPENAI_IMAGE_URL` and `_OPENAI_IMAGE_MODEL` as constants.
- `app.py` raises when `PROVIDER_ARTIFACT_OUTPUT_ADAPTERS` names anything other than `openai`.
- Related code exists: `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/_providers/artifact_output.py`.

## Root cause / current understanding

The registry was built around the first live backend.

## Expected behavior

Image executors are configured, not hard-coded: a family of adapters (OpenAI, Gemini, an operator-allowlisted OpenAI-images-compatible URL), each with server-held credentials, the existing size/time limits, and a catalog row.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/_providers/artifact_output.py`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/app.py`

## Constraints and non-goals

Server-held credentials only. A user endpoint URL must be https and operator-allowlisted (no private addresses), and its response is bounded exactly like today's.

## Edge cases to cover

- An endpoint that returns a URL instead of base64
- A slow serverless cold start beyond the time limit
- Two live image backends (which is preferred)

## Proposed direction

Generalize the OpenAI executor into an OpenAI-images-compatible executor parameterized by base URL, model and token env var; register it per configured adapter; keep `openai` as one preset.

## Verification / acceptance criteria

- An allowlisted compatible endpoint renders an image through `/v1/image` in a test with a mock transport
- `generation_catalog` lists each configured image backend

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
