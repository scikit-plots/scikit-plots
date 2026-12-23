---
title: "_sphinx_ai_assistant: the HF Space proxy lets every allowed site call every endpoint"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "multi-site HF Space proxy design review on main d3000196 (2026-12-21)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the HF Space proxy lets every allowed site call every endpoint

## Summary

One HF Space proxy serves several documentation sites. Each site must get its
own capability set (chat, Share, contribute, learn generation, learn
publication, page feedback) from one deployment, in any combination. Today the
proxy has one global origin list, so any allowed site can call every endpoint,
the feedback `site_id` is taken from the request body, and learn publication
has one target repository for every site.

## Why it matters

- A learn-only or feedback-only site can spend chat budget it was never given.
- A page on site A can post feedback stored as site B (body `site_id`).
- Every site publishes learn content to one repository.
- All sites share one rate-limit budget per scope, so one site can starve
  another.
- New routes are open by default: nothing forces a new endpoint into a policy.

## Current evidence

All paths are under `_hf_spaces_proxy/_space/` on main `d3000196`.

- `_server.py` `_origin_allowed`: one yes/no for every route. Empty Origin is
  accepted. An Origin equal to the request `Host` is accepted. `Origin: null`
  is accepted for Share reads under `SHARE_ALLOW_OPAQUE_ORIGIN`, and for
  writes under the additional `SHARE_ALLOW_OPAQUE_ORIGIN_WRITE`.
- `_server.py` `_DEFAULT_ALLOWED_ORIGINS`, `ALLOWED_ORIGINS`,
  `ALLOWED_ORIGINS_MODE` (additive or replace) and `LOCAL_DEV_ORIGINS` build
  the single list that also feeds `CORSMiddleware(allow_origins=...)`.
- `_page_feedback/_contracts.py` reads `site_id` from the payload;
  `_server.py` `_page_feedback_dispatch` never compares it with the Origin.
  `FEEDBACK_ALLOWED_SITE_IDS` is a second, separate site list.
- `_server.py` `AI_LEARN_PUBLICATION_MODE` and `AI_LEARN_GITHUB_*` define one
  publication target. `_utils/_shared_logic.py` `DEFAULT_TARGET_REGISTRY`
  already names storage targets by `id` and `authority` (`hf-primary`,
  `github-mirror` for records; `github-learn-ai` for learn publication), each
  with its own `token_env`, and the loader requires exactly one
  `learn-ai-publication` primary. One key may serve both authorities; see the
  maintainer decision of 2026-12-24 below.
- `_utils/_rate_limit.py` keys counters by `scope` and client identity only.
- `/v1/resource-capabilities` describes one model, not the calling site; no
  endpoint tells a page which features its site has, and only one front-end
  file (`_sphinx_ai_assistant/_static`) handles a 403 at all.
- Routes outside any feature group in earlier proposals: `POST /` (a chat
  alias), `/v1/share*` (11 routes), `/v1/contribute*` (5), and
  `/v1/feedback/review*` (4). The review routes are the assistant's opt-in
  review of its own answers (`ai-assistant.js` derives the URL from the
  contribute endpoint), not page feedback, so they belong to `contribute`.
- `GET`/`HEAD /openapi.json` is served (FastAPI's default) although
  `docs_url` and `redoc_url` are off; nothing in the repository reads it.
- Aliases with no caller in this repository's front end or config:
  `POST /`, `/v1/image-generations`, `/v1/audio-generations*`,
  `/v1/video-generations*`, `/v1/document-generations`,
  `/v1/learn-publication`. `GET /v1/share/{share_id}` is documented in its
  own docstring as a deprecated renderer for pre-generation Share objects.

## Root cause / current understanding

Verified: authorisation is a single origin allowlist evaluated once per
request, with no notion of which site is calling. Site identity, limits and
storage targets are spread over separate global settings that are not tied to
each other.

## Expected behavior

- One registry, `site_profiles.json` (contract `proxy.site-profiles.v1`),
  is the only source of origins, CORS, site identity, capabilities and
  limits. It references, never copies, the two registries that already
  exist: storage targets (`DEFAULT_TARGET_REGISTRY`, by target `id`) and
  feedback routes (`page_feedback_routes.json`, by route `id`). Credentials
  stay on the targets; a profile never names a token. `SITE_PROFILES_FILE`
  replaces the registry whole; there is no additive mode.
- Every request is resolved to exactly one principal before any handler runs:
  - Origin listed in the registry: that site profile.
  - Origin not listed: 403 `origin_not_allowed`.
  - Origin equal to the configured public base URL of the Space (not the
    `Host` header): the built-in `self` principal, Share read only.
  - `Origin: null`: Share read only, and only when
    `SHARE_ALLOW_OPAQUE_ORIGIN` is true. Opaque-origin writes are removed.
  - No Origin: the `anonymous` principal, which may call only `public`
    routes (`/health`, `GET` and `HEAD /`) and `owner` routes (`/admin/*`,
    which still require the bearer token).
- Every registered route is assigned exactly one capability class in one
  route table; startup fails if any route is unclassified.
- A route may name more than one capability class, in order; the first one
  the principal has decides, and is the one its limits count against.
  `POST /v1/chat/completions` is `chat`, then `learn_generation`: the AI
  Learn text studios generate through it, so a `learn`-only site
  (`sphinx-ai-learn-template`) needs it, on the `learn_generation` budget.
  A separate studio route was rejected: the studios must keep working
  against any OpenAI-compatible server, a local one included.
- A route with no class the principal has returns 403
  `capability_disabled`. Body fields (`site_id`) that disagree with the
  principal return 403 `site_mismatch`.
- `GET /v1/site` returns the calling site's capability booleans and public
  limits only. `/health` returns counts and booleans, never origins or
  repositories. `/admin/settings-report` (owner) shows the full registry.
- Rate-limit scopes become `<site_id>:<capability>`; global caps still apply
  on top; `PAID_REQUESTS_PER_DAY = 0` and `PAID_REQUESTS_REQUIRE_ORIGIN = true`
  stay.
- Front ends call `GET /v1/site` once per page load and hide disabled
  features; a 403 `capability_disabled` also hides the feature instead of
  showing an error.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/_space/`
  (`_server.py`, new `_utils/_site_profiles.py`, new `site_profiles.json`,
  `page_feedback_routes.json`, `_utils/_rate_limit.py`,
  `_utils/_learn_publication.py`, `_utils/_status_page.py`).
- Front ends: `_sphinx_ai_assistant/_static`, `_sphinx_ai_learn/_static`,
  `_sphinx_feedback/_static`.
- `_page_feedback/` is a byte-identical mirror of `_sphinx_feedback`
  (`_utils/sync_page_feedback_runtime.py`, checked in CI). Site binding is
  done in `_server.py`, so the mirror does not change.
- Downstream: `scikit-plots/learn` and `scikit-plots/sphinx-ai-learn-template`
  resync after the front-end change.

## Constraints and non-goals

- No backward compatibility (maintainer decision 2026-12-21): retired
  settings and routes are removed, not kept as fallbacks.
- Same-day cutover (maintainer decision 2026-12-21): proxy upload, learn
  resync and template resync happen together, as for feedback v2. Merging
  the increments to main does not deploy the Space, so they can merge on
  separate days before the upload.
- Origin is an abuse boundary, never authentication. A scripted caller can
  send any Origin; per-site budgets make such abuse count against one site's
  limits, they do not prevent it.
- One GitHub key may serve every repository of a Space (maintainer decision
  2026-12-24): `AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR` publishes AI Learn when
  `AI_LEARN_GITHUB_TOKEN` is unset. The Scikit-plots Space runs this way. Do
  not refuse it, and do not add variables to separate it; the log names the
  key in use.
- Provider keys stay on the proxy. A profile names a token environment
  variable; it never holds the value.
- `_sphinx_llm` is frozen and out of scope.

## Edge cases to cover

- Origin normalisation: case, default ports, trailing slash, IDN, userinfo,
  path or query in the header (rejected), `http` versus `https`.
- Two profiles claiming one origin; `*` in a profile; a loopback origin in a
  profile not marked for local development.
- Unknown, duplicate or empty `features`; a preset override naming a
  capability outside its features; a profile with neither `features` nor
  `capabilities`.
- Unknown capability key; a policy object with unknown fields; negative or
  zero limits; `true` on a capability with no default policy.
- A feedback reference to a route ID that does not exist, or to a route whose
  `site_id` differs from the profile.
- A publication reference to a target `id` that does not exist, or whose
  `authority` is not `learn-ai-publication`; a referenced target whose
  `token_env` is unset (log the variable name only).
- An empty registry; one profile; hundreds of profiles (lookup stays a
  single dictionary access).
- A preflight `OPTIONS` from an unknown origin; `HEAD` versus `GET` on
  public routes.
- A route added later without a capability class (startup must fail).

## Proposed direction

Feature presets. Sites choose from three features. Each feature is a fixed
group of capabilities, defined in one table in the loader:

| Feature | Capabilities |
|---|---|
| `assistant` | `chat`, `share`, `contribute` |
| `learn` | `learn_generation`, `learn_publication` |
| `feedback` | `feedback` |

A profile sets `"features"` to any non-empty set of these three names. The
loader generates the capability set from the table, so every combination is
supported and none is written out by hand:

| Kind | `features` |
|---|---|
| single (3) | `["feedback"]`, `["learn"]`, `["assistant"]` |
| pair (3) | `["assistant", "learn"]`, `["assistant", "feedback"]`, `["feedback", "learn"]` |
| triple (1) | `["assistant", "feedback", "learn"]` |
| custom | no `features`; an explicit `capabilities` object |

Rules, so every profile resolves one way only:

- `features` is a set: order does not matter, duplicates and unknown names
  are refused, and an empty set is refused (a site with nothing enabled is
  left out of the registry).
- A preset profile may also have a `capabilities` object, but only to set
  a capability that belongs to its features to `false` or to give it a
  policy object (for example `learn` with `"learn_publication": false`).
  Naming a capability outside its features is refused. To add one, add the
  feature, or write a custom profile.
- A custom profile lists every capability it enables. Capabilities it
  doesn't list are off.
- A capability that needs a reference (`learn_publication` needs a target
  `id`, `feedback` needs route `id`s) is refused at startup when that
  reference is missing, whichever way it was enabled.
- The validator prints the resolved capability set for each profile
  (`explain`) and the generated preset table (`presets`). Its output is
  stable, so CI can compare it against a stored copy.

Registry shape (illustrative):

```json
{
  "contract": "proxy.site-profiles.v1",
  "defaults": {
    "chat": {"hourly": 30, "daily": 200, "paid": false},
    "learn_generation": {"hourly": 10, "daily": 50, "paid": false}
  },
  "profiles": [
    {
      "site_id": "scikit-plots-learn",
      "origins": ["https://scikit-plots-learn.readthedocs.io"],
      "features": ["assistant", "feedback", "learn"],
      "capabilities": {
        "learn_publication": {"target": "github-learn-ai"},
        "feedback": {"routes": ["scikit-plots-learn-docs"]}
      }
    },
    {
      "site_id": "sphinx-ai-learn-template",
      "origins": ["https://sphinx-ai-learn-template.readthedocs.io"],
      "features": ["learn"],
      "capabilities": {"learn_publication": false}
    }
  ]
}
```

In `capabilities`, a value is `false`, `true` (use `defaults`), or an
object that overrides named default fields. `learn_publication` may also
set `repository` and `branch`, overriding the target's defaults while the
target keeps the credential and workflow. A `note` field holds free text
for people reading the file. The registry has a `fingerprint` (SHA-256 of
the resolved profiles), which `validate` prints and the proxy logs at
startup, so a same-day cutover can confirm which registry each deployment
runs.

Design rules that keep the contract safe to extend:

- The feature table is frozen for `v1`. A new capability is a new key
  that profiles opt into; changing what a feature grants needs `v2`, so a
  deployed file never gains a capability it did not ask for.
- No inert settings: a policy field (allowed models, body size) joins the
  contract in the increment that enforces it.
- The `site_id` rule is imported from the page-feedback contract, never
  copied.
- Where page feedback is stored stays with the feedback route (repository,
  branch, path per site and channel); a profile references route IDs only.
  Moving each site's feedback to its own repository
  (`scikit-plots/scikit-plots-feedback`, `scikit-plots/learn-feedback`,
  `scikit-plots/sphinx-ai-learn-template-feedback`) is a route change in
  its own pull request, made once those repositories exist and the
  feedback token can write to them; it narrows
  `_sphinx_feedback/feedback-stored-per-site-and-channel.md`. The loader is the single authority: it
returns an immutable registry (origin to profile dictionary, frozen
policies), and the same loader backs a command-line validator
(`validate`, and `explain <origin>` printing the resolved policy) for
operators and CI.

Capability classes in the route table: `public`, `owner`, `chat`, `share`,
`contribute`, `learn_generation`, `learn_publication`, `feedback` (submit
and review), `discovery` (`/v1/site`, `/v1/resource-capabilities`, open to
any registered site and filtered to it).

Shipped profiles:

- `scikit-plots` (`https://scikit-plots.github.io`): `assistant` and
  `feedback`; the API documentation has no AI Learn (#1270).
- `scikit-plots-learn` (`https://scikit-plots-learn.readthedocs.io`): all
  three features; publishes through `github-learn-ai`.
- `sphinx-ai-learn-template`
  (`https://sphinx-ai-learn-template.readthedocs.io`): feature `learn`;
  publishes draft pull requests to its own repository through
  `github-template-ai` (#1269). To turn feedback on,
  add `feedback` to its `features` and one feedback route. The README shows
  both. Template clones run their own Space with their
  own `SITE_PROFILES_FILE`.
- README examples, not shipped: one profile for each of the 7 feature
  combinations, a custom profile, and a local development profile.

Increments (one root cause each, each claimed first):

1. **Done (#1262).** Registry contract, loader, validator command and the
   route table with its "every route classified" check.
2. **Done (#1277).** Remove routes nothing calls:
   `POST /`, the `-generations` and `/v1/learn-publication` aliases with
   their `legacy_endpoint` fields, and the `/openapi.json` schema route.
3. Remove the opaque-origin Share writes
   (`SHARE_ALLOW_OPAQUE_ORIGIN_WRITE`) and the deprecated `GET`/`HEAD
   /v1/share/{share_id}` renderer. Apart from 2 because the Cloudflare
   worker has the same switch and must change with it.
4. Enforce: multi-class routes, principal resolution, capability gate, CORS
   from the registry, `GET /v1/site`, filtered
   `/v1/resource-capabilities` and `/health`; remove `ALLOWED_ORIGINS`,
   `ALLOWED_ORIGINS_MODE`, `LOCAL_DEV_ORIGINS`.
5. Bind feedback `site_id` to the principal; remove
   `FEEDBACK_ALLOWED_SITE_IDS`.
6. **Done (#1268, #1269, #1270).** Per-site learn publication. Its last part,
   refusing a shared key, was dropped by the maintainer (2026-12-24).
7. Per-site rate-limit scopes and per-site policy limits.
8. Front ends read `GET /v1/site` and handle `capability_disabled`; update
   runbooks and example configs; then the same-day cutover. The AI Learn
   studios already show the publication part live (#1276).

   Also left of the providers per site (below): `ALLOWED_MODELS` and the
   daily paid cap are shared by all sites.

Providers per site. Every site used one provider, chosen by one global
`BACKEND_URL`: setting it for the template's Nebius account took Hugging Face
away from learn and the main site.

- **Done (#1280): chat, text and document.** The registry declares model
  endpoints (address, key variable, model list) and each profile lists the ones
  it uses, in order. The template uses Nebius, then Hugging Face; learn and the
  main site use Hugging Face and may add Nebius. No failover after a provider
  error (it would bill a second account for one request). An endpoint without
  its key is skipped.
- **Done (#1281): refusals are named and remembered.** Observed live on
  2026-12-22: Hugging Face answered 402 (no credit) for `openai/gpt-oss-20b`
  and 400 for the retired `Qwen/Qwen2.5-Coder-7B-Instruct`, and GitHub 403 for
  the template's workflow; every reader saw one vague message.
- Left: **pictures per site.** Image, audio and video generators are still one
  set for the whole Space. Nebius Token Factory has served no images since
  2026-04-13, so the template's pictures need another provider in any case;
  Hugging Face Inference Providers has text-to-image. The generator list needs
  the same per-site order, and an adapter for Hugging Face's image route.

Where a page runs, and what the gate answers (increment 4's test matrix):

| Case | Principal | Result |
|---|---|---|
| Online: a registered site's page | its profile | its capabilities |
| Online: a site in no profile | none | 403 `origin_not_allowed` |
| Online: a pull-request preview on another host | none | 403; add a profile for previews to allow it |
| Local: a page on `localhost`, a proxy on the same machine | the `local_dev` profile | its capabilities; loopback origins are refused outside `local_dev` |
| Local: a page on `localhost`, the public Space | none | 403; run `dev_proxy.py` or a local model server instead |
| Local: a page against a plain model server (no proxy) | not applicable | generation works; publication and status show "Unknown" |
| Offline: a build with no endpoint | not applicable | nothing is sent; drafts and requests stay in the browser |
| Offline: a page opened from disk (`Origin: null`) | opaque | Share read only, when enabled |
| Scripts without an Origin | `anonymous` | `public` routes, and `owner` routes with the token |

## Verification / acceptance criteria

- One parametrised matrix test generated from the route table and the
  feature table: every route against all 7 feature combinations, a custom
  profile, an unknown origin, no Origin, `self` and `null`. Allowed is 2xx or the handler's own 4xx;
  disallowed is 403 with the stable code. New routes join the matrix
  automatically.
- Startup refuses each invalid registry listed under edge cases, logging the
  error code and, for tokens, only the variable name.
- A mutation spec in `tools/maint_tools/mutations/` per increment that
  changes authorisation (flip a capability check, drop the origin lookup,
  key rate limits without `site_id`) fails the matrix.
- Each pull request carries the Rule 177 table and the S1-S8 review.

## Documentation impact

The proxy README (registry reference, examples, retired settings), the
`_maintenance` runbooks that mention `ALLOWED_ORIGINS`, the assistant and
learn example `conf.py` files, and the `sphinx-ai-learn-template` README.

## Release-note promotion

Required at increment 3, when enforcement and the removed settings become
reachable.
