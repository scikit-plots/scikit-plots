---
title: "_sphinx_ai_assistant: our two sites still share one dataset, and readers are not told where a record goes"
status: planned
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "review of storage for the whole docs stack (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: our two sites still share one dataset, and readers are not told where a record goes

## Summary

A site names the place of its records in its profile now, and copies are filled with Git (PR #1408). Three
things are left, two of them in the hands of the owner.

## Current evidence

- `_space/site_profiles.json`: `scikit-plots` and `scikit-plots-learn` both name
  `huggingface:scikit-plots/ai-assistant-contributions`, the dataset that exists. The rule of `STORAGE.md` gives
  `scikit-plots/scikit-plots-records` and `scikit-plots/learn-records`; neither exists yet.
- `scikit-plots/ai-assistant-records` on GitHub is their copy. No job fills it yet. The dataset holds no accepted
  record today (looked at on 2026-12-23), so nothing is missing.
- The panel shows a reader the text that is sent, but not where to. `GET /` answers with fields that never have a
  value (`training.dataset_repo`, `tokens.*`), kept for a part of the panel that shows links
  (`_fetchProxyDatasetInfo`, `_renderStorageTargets` in `ai-assistant.js`). The link comes from
  `ai_assistant_panel_dataset_repo` in `conf.py`, which can name another place than the profile.

## Expected behavior

1. **Owner:** make the two datasets, give the key access to them, then change each `records` to
   `["huggingface", "github"]`. One line for each site.
2. **Owner:** the job for the copy, with the variable `COPY_TO` and the secret `COPY_KEY`
   (`STORAGE.md`, "How a copy is filled").
3. **Panel:** before *Submit for review* and *Share with maintainers* the reader reads where the record goes, and
   whether everybody can read it there. A site can say no to that (`"records_shown": false`). The fields without a
   value and `ai_assistant_panel_dataset_repo` go.

## Affected paths and ownership

`_space/site_profiles.json`; `_server.py` (`root`); `ai-assistant.js` (`_fetchProxyDatasetInfo` and what it feeds);
`__init__.py`, `_example_conf.py`; `tests/_hf_spaces_proxy/discovery_contract.json`.

## Constraints and non-goals

- A private repository is not named to readers, only that it is private.
- Records that exist stay where they are.

## Edge cases to cover

- a site whose repository became private after its page was built
- a site that moved: the record of a reader is in the old place

## Proposed direction

The status answer for the asking site gets one field, `{"records": {"label", "web", "public"}}`, asked from the
platform at start, as the key is.

## Verification / acceptance criteria

- A record given on learn is proposed in the repository of learn and in no other.
- UI case on main and learn: the sheet names the place, and the link opens it.

## Release-note promotion

Required: readers see it.
