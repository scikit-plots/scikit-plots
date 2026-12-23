# Sphinx feedback

## Scope

Primary package:

`scikitplot/_externals/_sphinx_ext/_sphinx_feedback/` (vendored into `scikit-plots/learn` at
`docs/source/scikitplot/_externals/_sphinx_ext/`, hash-checked by `vendor.lock.json`)

The extension provides privacy-minimal page feedback for Sphinx/static HTML. Its dependency-free request/event helpers can be imported without Sphinx; Sphinx integration is loaded lazily.

## Core modules

- `_contracts.py` — request/event contracts (v2, with `channel`), canonical event bytes, request hashes, `tally_pages`, `is_contained_relative_path`, conflict/validation errors.
- `_places.py` — words for places (`github`, `sqlite:…`) to storage targets.
- `_stores.py` — names of repositories and copies ([`STORAGE.md`](STORAGE.md)); AI Learn and the proxy carry equal copies.
- `_routes.py` — the route table (`page.feedback-routes.v1`): `(site_id, channel)` to storage targets.
- `_config.py` — Sphinx configuration, docs channel (`channel_for_release`), `resolve_events_dir`.
- `_aggregate.py` — counts the stored event files a build shows (`count_event_files`).
- `_sphinx.py` — Sphinx configuration, assets, page context, and rewriting pages whose count changed.
- `_service/` — standalone service core, per-event route resolution, and the SQLite, git, GitHub, GitLab, Bitbucket, webhook and custom providers.
- `_static/sphinx-feedback.js` / `.css` — reader UI.
- `_cli.py` — `init`, `check-provider`, `export` (a store into the event-file layout).

## Privacy model

A feedback event represents a **page reaction, never a person**.

Core expectations:

- no network request occurs merely because a page is viewed;
- submission happens only after a reader acts;
- do not build stable user identity from IP address, cookies, browser history, or unrelated Assistant state;
- contributor credit is explicit optional content, not inferred identity;
- transport/storage credentials remain server-side;
- browser-visible configuration is treated as public.

## Reader UI

The Sphinx adapter supports quick and detailed feedback surfaces, optional comments/contributor fields, and optional counters. A text after a quick rating is an event with `mode: "reason"` that names the rating in `about`; `tally_pages` does not count it. Placement can target sidebar/main content with fallback selectors.

Important configuration lives in `_sphinx.py`, including:

- `feedback_page_enabled`;
- `feedback_position` and fallback placement;
- quick/detailed/comment/contributor switches;
- `feedback_buttons_ratings` per-button quick-count placement;
- counter enable/source settings;
- `feedback_endpoint`;
- `feedback_site_id`;
- `feedback_channel` (blank: derived from `release`) and `feedback_page_revision`;
- `feedback_events_dir` (the folder of stored events the build counts);
- include/exclude and selector settings.


Quick-button reviewed counts are presentation-configurable without changing the
feedback event contract. `feedback_buttons_ratings` accepts the distinct keys
`left_button_rating` (thumbs-down) and `right_button_rating` (thumbs-up), each
with `"left"` or `"right"`. The site default is the balanced outer-edge layout
`[0 | 👎] [👍 | 0]`; selected labels stay attached to their thumb cluster.
Configuration is validated in `_config.py`, serialized by `_sphinx.py`, applied
by `sphinx-feedback.js`, and divided with logical-side CSS in
`sphinx-feedback.css`. Keep those four layers in sync when extending this UI.

Do not couple this generic page-feedback UI to AI Assistant answer ratings. They are separate product surfaces even when they share a backend deployment.

## Contract and idempotency

Requests are parsed and canonicalized before persistence. Hashes/ids are used to detect retries/conflicts so a repeated submission does not silently create an unrelated event.

Server code should distinguish:

- a valid retry of the same logical request;
- a conflicting mutation that reuses an identifier with different content;
- provider/storage failure;
- invalid/unbounded input.

## Where feedback is stored

Every request and event carries `site_id` and `channel` (`dev`, `0.5`, `latest`). A route
table says where each pair goes: the first route whose `site_id` matches and whose channel
pattern matches. `FEEDBACK_ROUTES_FILE` names one; `FEEDBACK_SITE` and `FEEDBACK_STORAGE`
make one with a single route for every site, so the service has one way from a request to its
place. Both beside each other stop the service at start. A place is a word (`_places.py`) or a
target that is written out. An unrouted pair is refused (`422 route_not_found`) before rate
admission and is never stored somewhere by default.

The service writes to the main place. A copy on a Git platform is filled by the main
repository ([`STORAGE.md`](STORAGE.md)); a mirror there is refused, because it would open a
second review for every answer.

The proxy ships `_space/page_feedback_routes.json`: `scikit-plots` to
`scikit-plots/scikit-plots`, `scikit-plots-learn` to `scikit-plots/learn`, each under
`docs/source/_feedback/{channel}` on `main`, as reviewed pull requests.

## Counters

A build counts the reviewed event files under `feedback_events_dir` (relative to
`conf.py`; both sites use `_feedback/{channel}`, the folder their routes write). The
folder is the complete reviewed set: a page without an event is a known zero, a channel
without a folder is all zeros, and blank `feedback_events_dir` hides counters (unknown).
An invalid, misfiled, duplicated or oversized event, or a symbolic link, stops the
build. There is no counter snapshot to regenerate; a repository of its own is cloned into the
folder before the build, and a database is exported into it with `export`.

## Service/provider boundary

The service layer is deliberately small and does not require a specific web framework. Provider implementations own provider-specific persistence/review behavior while the contract/core remains provider-neutral.

GitHub/provider tokens are server authority. Never serialize them into Sphinx config, static assets, feedback events, or the route table (`token_env` names an environment variable; secret-shaped fields are refused).

## Files to inspect first

- `__init__.py` — dependency-free public API and version.
- `_contracts.py` — canonical request/event semantics.
- `_routes.py` — route table.
- `_aggregate.py` — build-time counting.
- `_sphinx.py` — Sphinx configuration and rendering.
- `_service/_core.py` — service behavior.
- `_service/_sqlite.py` / `_github.py` — storage/provider adapters.
- `_static/sphinx-feedback.js` — browser behavior.
- `tests/test_contracts.py`, `test_service.py`, `test_service_routes.py`, `test__aggregate.py`, `test_feedback_site_builds.py`, `test_static.py` — required invariants.

## Safe editing rules

1. Keep page feedback independent from Assistant rating/contribution flows.
2. Preserve explicit reader action before transport.
3. Avoid stable personal tracking identifiers.
4. Treat unknown counters (no `feedback_events_dir`) differently from a verified zero.
5. Keep provider credentials out of static/browser data.
6. Preserve canonical hashing/retry semantics across transports.
7. Keep this file present-tense and focused on the active contract.
