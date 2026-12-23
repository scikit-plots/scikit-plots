---
title: "Page feedback is stored in one place for every site and docs version"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_feedback"
discovered_during: "review of page feedback on scikit-plots.github.io and scikit-plots-learn.readthedocs.io"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "fix"
towncrier_fragment: ""
---

# Page feedback is stored in one place for every site and docs version

## Summary

Feedback from every site that posts to the Scikit-Plots proxy is written to
one fixed target: repository `scikit-plots/learn`, branch `main`, folder
`docs/source/_feedback`. A rating given on `https://scikit-plots.github.io/dev/`
opens a pull request in the learn repository. No event records which docs
version it was given on, and the counters shown on the pages are hand-written
snapshots that no process ever regenerates from the stored events.

## Why it matters

- Reviewers of `scikit-plots/scikit-plots` never see the feedback on its docs.
- Once a release site gains the widget, `dev` and `stable` send the same
  `site_id` and page names, so feedback on two versions mixes for good.
- Every page shows "0 ratings" forever, even after feedback is merged.
- The learn site runs a hand-copied extension that has already drifted.

## Current evidence

- `_sphinx_ai_assistant/_hf_spaces_proxy/_space/_server.py`: the page-feedback
  environment defaults `FEEDBACK_GITHUB_REPOSITORY` to the AI Learn repository
  (`scikit-plots/learn`) and `FEEDBACK_GITHUB_PATH` to `docs/source/_feedback`
  for all site IDs; `_service/_config.py` keeps one flat `targets` list.
- Live `GET https://scikit-plots-ai.hf.space/health` (2026-12-19):
  `page_feedback.primary_provider` `github`, both site IDs allowed.
- `scikit-plots/learn` has branch `feedback/14962ce7...` and pull request 54
  holding an event with `site_id` `scikit-plots-learn`, `page_id` `index`,
  and no version field (`_contracts.build_feedback_event`).
- Counters: learn reads `_sphinx_feedback/_static/page-feedback-aggregate.json`
  and the library site reads `docs/source/_page_feedback/aggregate.json`;
  both are hand-written, `"pages": {}`, and live in this repository while the
  events land in the learn repository.
- learn's Read the Docs build installs `scikit-plots` 0.4.0.post11 from PyPI,
  whose wheel has no `_sphinx_feedback`; the site works through
  `sys.path.insert(0, ".")` and the copy in `learn/docs/source/scikitplot/`,
  which differs from `main` in `_service/_forge.py`, `meson.build` and
  `tests/test_forge_providers.py`.

## Root cause / current understanding

Verified: storage is configured per service, not per site and docs line, and
the event contract has no docs-line identity. The counter pipeline was never
closed: nothing reads stored events back into the snapshots.

## Expected behavior

- Each event carries `site_id` and `channel` (`dev`, `0.5`, ...).
- A public route table (`page.feedback-routes.v1`) maps `(site_id, channel)`
  to storage targets whose repository, branch, folder or URL may use
  `{site_id}` and `{channel}`; an unrouted pair is refused, never defaulted.
- The same table drives the service (where to write), the Sphinx build (which
  channel the site publishes) and the counter step (where to read).
- Counters are produced from the stored events at build time.
- The learn site runs a generated, hash-checked copy of the extension.

## Affected paths and ownership

`scikitplot/_externals/_sphinx_ext/_sphinx_feedback/`, its proxy mirror
`_sphinx_ai_assistant/_hf_spaces_proxy/_space/_page_feedback/`, the proxy's
page-feedback wiring in `_space/_server.py`, `docs/source/conf.py`, and
`scikit-plots/learn` `docs/source/conf.py` with its vendored copy.

## Constraints and non-goals

Pre-1.0: the v1 request/event contracts are replaced, not kept beside v2. No
credential ever enters the route table or the browser. The anonymous-event
and no-page-view-request guarantees stay as they are.

## Edge cases to cover

Unknown site or channel; channel spellings differing in case; a wildcard
route after a catch-all; a branch-per-channel template; a mirror target; a
partial event export never marked complete; a retried submission after the
route table changed.

## Proposed direction

Increments, one pull request each:

1. Done (PR 1218): channel identity and the route-table engine
   (`_contracts.normalize_channel`, `_routes.py`).
2. Done (PR 1220): request/event v2, aggregate v4 and page config v2 carry
   `channel`; Sphinx `feedback_channel` (blank: from `release`); browser
   controller and its session keys; SQLite schema version 2; Cloudflare
   receiver; CLI `aggregate --channel`. Storage paths are unchanged: a route
   template decides them in increment 3.
3. Done (PR 1223): the service resolves targets per event from
   `FEEDBACK_ROUTES_FILE` (unrouted pair: `422 route_not_found` before rate
   admission; a target a channel renders invalid: `503 route_target_invalid`);
   every route is rendered once at start; a static topology setting beside
   routes stops start; `custom` is not routable. The proxy ships
   `_space/page_feedback_routes.json` (each site to its own repository under
   `docs/source/_feedback/{channel}`), mirrors `_routes.py`, and `/health`
   reports `route_count` and `default_site_ids_routed`.
4. Done (PR 1224): the build counts the reviewed event files in
   `feedback_events_dir` (`_feedback/{channel}` for both sites, the folder
   their routes write), strictly (layout, location, size, duplicate ids,
   symbolic links); an incremental build rewrites the pages whose count
   changed. Removed: `feedback_aggregate_file`, `load_aggregate`, the v4
   snapshot contract, both snapshot files, `write_aggregate`,
   `SQLiteFeedbackStore.aggregate`; CLI `aggregate` became `export`.
5. Done (learn PR 57): learn vendors scikit-plots `dcdeb4f` (hash-checked by
   `vendor.lock.json` and its `vendor-check` workflow) and sets
   `feedback_events_dir = "_feedback/{channel}"`; a local build with the
   Read the Docs requirements exits 0, publishes channel `latest` with a
   known 0 / 0, and counts a provider-written event (1 / +1).
6. Done (PR 1225): area notes (`_notes/SPHINX_FEEDBACK.md`) describe routes
   and build-time counting. `docs/source/conf.py` and the READMEs were
   updated with increments 3 and 4.

7. Open: **names and defaults** (`maintenances/_externals/_sphinx_ext/_notes/STORAGE.md`). A target is ten
   lines of JSON today, for a service and for a route. With the rule of `_sphinx_ai_learn/_stores.py` one
   word is enough: `FEEDBACK_SITE=https://github.com/lab/course` and `FEEDBACK_STORAGE=github,huggingface`
   mean `lab/course-feedback` and its copy `lab/course-feedback-backup`; a folder in the repository of the
   site stays possible. The maintainer wants a repository of its own as an option, not as the only way.
8. Open: **a copy that failed stays missing.** `_service/_core.py` writes each mirror once, within
   `FEEDBACK_MIRROR_TIMEOUT_SECONDS`, and only logs "degraded". An event is a file with a name of its own, so a
   job can compare the lists of names and copy what is missing. Also seen in `_git.py`: when the server has
   `GIT_AUTHOR_NAME` set, its value and not `sphinx-feedback` becomes the author of every stored answer.

Remaining (operator, then the final check below): upload the HF Space
`_space/` from `main` (live `/health` on 2026-12-20 still has no
`route_count`, so the Space predates increment 3), give its feedback token
pull-request write access to `scikit-plots/scikit-plots`, close learn PR 54
(a v1 event in the retired layout). Then submit one rating on each site and
confirm the pull request in that site's repository under
`docs/source/_feedback/<channel>/`; after merging, the next build shows it.

Cutover after increment 2 (maintainer's decision: no v1 fallback): upload the
HF Space `_space/` and merge the learn resync the same day; until then a site
on v1 gets a safe refusal and its retry message.

Not in this series: further forge providers (Gitea/Forgejo/Codeberg, Azure
DevOps); each is its own provider and pull request on top of the routes.

## Verification / acceptance criteria

Each increment: its tests fail on the previous tree and pass on the new one,
a mutation of the new logic fails them, and the `_sphinx_feedback` suite
plus the proxy page-feedback tests pass under `-W error`. Final: a rating on
each site lands in that site's route target with its channel, and a rebuilt
page shows the merged count.

## Documentation impact

`_sphinx_feedback/README.md`, `_example_conf.py`, the proxy README and
`FEEDBACK_REVIEW_GUIDE.md`.

## Release-note promotion

Required once the behavior is reachable (increment 3 onward).
