---
title: "_sphinx_ai_assistant: the panel offers models that cannot answer, starting with its default"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "page-by-page audit of the docs stack in a real browser (2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the panel offers models that cannot answer, starting with its default

## Summary

Priority 1. The chat panel lists the models written in `conf.py`. The proxy knows
which models work now, and the panel does not ask it.

## Why it matters

On `scikit-plots.github.io/dev` the **default** model is retired at its provider, so every
new visitor's first question fails.

## Current evidence

- Live, 2026-12-22: the default `Qwen/Qwen2.5-Coder-7B-Instruct` answers 400 and
  `openai/gpt-oss-20b` 402 (Hugging Face account without credit).
- `docs/source/conf.py` offers three models whose own description starts with
  "(future)": `scikit-plots/gpt-oss-20b`, `scikit-plots/Qwen2.5-Coder-7B-Instruct`,
  `scikit-plots/Qwen2.5-Coder-32B-Instruct`. The learn site has the same list.
- Models of a provider added on the proxy (Nebius, #1280) cannot be chosen: they are not
  in the list.
- A refused model says "Add it to ALLOWED_MODELS / ALLOWED_MODEL_NAMESPACES on the
  proxy": instructions for the owner, shown to readers.

## Root cause / current understanding

Verified: `ai_assistant_panel_api_models` is the only source of the list. The panel reads
`/health` for file support and reasoning, not for `generation_catalog`.

## Expected behavior

- For a model whose endpoint is the site's proxy, the panel asks the proxy once per page
  load. A model it does not list is marked "not available now" with the reason and is never
  the default. Models it lists that `conf.py` does not are added after the configured ones,
  up to a limit, with the provider's name.
- The configured entries keep their label, description and order. `conf.py` can turn
  discovery off.
- The reader's own choice is kept while it works; when it stops working the panel says which
  model it moved to.
- No answer from the proxy: the configured list is used as it is.
- Messages address the reader first and the owner second.
- The two sites' lists drop the models that do not exist.

## Affected paths and ownership

`_static/ai-assistant.js`, `_example_conf.py`, `docs/source/conf.py`, and
`docs/source/conf.py` in scikit-plots/learn.

## Edge cases to cover

A model at another endpoint (left alone), several endpoint profiles, an old proxy without a
catalog, a list of hundreds, a saved choice that no longer exists, test models only, standby.

## Verification / acceptance criteria

Real browser: with the default model retired, the first question of a new visitor is answered.

## Release-note promotion

A fix fragment.
