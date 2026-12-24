---
title: "_sphinx_ai_assistant: what readers of all sites send is kept in one place, and a failed copy stays missing"
status: planned
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "review of storage for the whole docs stack (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: what readers of all sites send is kept in one place, and a failed copy stays missing

## Summary

A rating of an answer, or a conversation that a reader gives, goes to one dataset for every site that uses the
proxy, and to one copy on GitHub. A second site cannot have its own place without a second proxy. When the copy
does not answer, the proxy tries for 42 seconds and then forgets it.

## Current evidence

`main` at `81a6df44`, `_hf_spaces_proxy/_space/_utils/`:

- `_shared_logic.py`, `DEFAULT_TARGET_REGISTRY`: `scikit-plots/ai-assistant-contributions` (Hugging Face, main)
  and `scikit-plots/ai-assistant-records` (GitHub, copy). `RECORD_STORAGE_TARGETS` replaces both, for all sites.
- `_storage.py`, `_schedule_mirror_retry`: tasks in memory, after 2, 10 and 30 seconds. A restart forgets them;
  after the third nobody looks again. The receipt says "degraded", and nothing reads the receipts.
- Nothing compares the two places. Publications already have a target for each site
  (`site_profiles.json`, `learn_publication`), records do not.

## Expected behavior

1. A site names its places in its profile, with the words of `STORAGE.md`: `"records": ["huggingface", "github"]`.
   The names follow from the site: `scikit-plots/learn-records`, `…-records-backup`.
2. A site that names none uses the places of the proxy, as today.
3. Done: `ci_feedback_backup.yml` compares main place and copy and fills what is missing. When records move to a
   place for each site, change its list `.github/ci/feedback_backup.json`, and take the retries of the proxy out.
   The maintainer asked on 2026-12-24 for the names `<site>-feedback` and `<site>-feedback-backup`.
4. What a reader takes back goes from every place. The job must not bring it back: what was withdrawn stays
   known by its checksum alone.

## Affected paths and ownership

`_storage.py`, `_shared_logic.py`, `_site_profiles.py`, `site_profiles.json`, `_server.py`;
`_sphinx_ai_learn/_stores.py` (names); a workflow in `deployments/docs-stack` or the dataset.

## Constraints and non-goals

- One coordinator for all sites; no second engine. The feedback service has the better one (`_forge.py`:
  a branch, a file, a review). Take that way for new platforms.
- Records that exist stay where they are.

## Edge cases to cover

- a site whose place refuses the key, while the places of the proxy work: say so on the status page, do not
  fall back to a place that the site did not choose
- the same record sent twice, from two sites
- a copy that has more than the main place
- a record that was withdrawn while a copy was away

## Verification / acceptance criteria

- Two profiles write to two places in one run of the proxy, and neither sees the other's records.
- A copy that was away for an hour is complete after the job, except for what was withdrawn.

## Release-note promotion

Required: owners of a site see it.
