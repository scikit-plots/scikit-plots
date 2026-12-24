# `_sphinx_feedback`

Independent, theme-tolerant page feedback for Sphinx and reusable static HTML.

The core invariant is: **a feedback event represents a page reaction, never a person**.
The Sphinx adapter, browser controller, request/event contracts, storage coordinator,
and standalone ASGI transport are owned by this package. They do not import AI Learn
or AI Assistant. Applications may host this current page-feedback service at
`/v1/feedback`; that route accepts only `page.feedback-request.v2` and has no Assistant
rating-telemetry or older-contract fallback.

## Privacy and authority defaults

- No network request occurs on page view.
- The browser creates no cookies, visitor IDs, fingerprints, or `localStorage` IDs.
- Browser URL/query/fragment, referrer, user agent, device, account, locale, timezone,
  screen dimensions, and network identity are not request or durable-event fields.
- `page_id` comes from the canonical Sphinx `pagename`, not `window.location`.
- Feedback IDs are independent 192-bit CSPRNG event nonces (`feedback-` + 48 lowercase
  hex characters), never participant identifiers.
- An unconfirmed answer exists only in `sessionStorage` and is bound to site, docs channel,
  page, revision, and configured endpoint authority. A changed endpoint cannot silently
  receive an old answer. *Don't send* deletes its text and keeps only the random id. See
  [When delivery is uncertain](#when-delivery-is-uncertain).
- A text that was typed and not sent is a draft: it stays in `sessionStorage` of this tab,
  bound to site, docs channel, page and endpoint, so that a reload does not lose it. It is
  never sent from there, and it is removed when an answer is received, with *Don't send*,
  or when the reader empties the form.
- Unknown fields, duplicate JSON object keys, non-finite JSON numbers, malformed page
  IDs, control-character credit, and oversized requests fail closed.
- Request receipts are accepted by the browser only when the feedback ID, status, and
  SHA-256 commitment match the locally canonicalized request. Storage/provider adapters
  independently invert the durable event back to its unique normalized request and verify
  the same commitment before accepting authority.
- Provider credentials are server-only. `conf.py` contains public transport/config
  data, never GitHub/Hugging Face/GitLab/Bitbucket tokens.
- Abuse control identity is separate from feedback identity. The bundled ASGI adapter
  stores only a process-secret HMAC pseudonym in its local rate limiter, not a raw IP.
  Hosting providers and reverse proxies may independently keep access logs; this
  extension cannot govern infrastructure logs outside its process.

## Sphinx configuration

```python
extensions += ["_sphinx_ext._sphinx_feedback"]

feedback_page_enabled = True
feedback_site_id = "my-docs"
feedback_channel = ""  # blank: from release (0.5.dev0 -> "dev", 0.5.1 -> "0.5")
feedback_position = "sidebar"  # auto | sidebar | main-bottom | floating | none
feedback_page_main = True  # synchronized second view, not a second controller
feedback_position_fallback = "main-bottom"
feedback_detailed_enabled = True
feedback_buttons_ratings = {
    "left_button_rating": "left",
    "right_button_rating": "right",
}
feedback_counter_enabled = True
feedback_counter_source = "embedded"
feedback_events_dir = (
    "_feedback/{channel}"  # where your storage writes; "" = no counters
)
feedback_endpoint = "https://feedback.example.org/v1/feedback"
```

`_example_conf.py` in this directory assigns every `feedback_*` value with its
default, allowed values and purpose, and shows the AI-assistant, two-site and
service variants; the test suite builds a site from it.

### Docs channels

Every request and event names its docs **channel**: the line of
documentation a page belongs to, such as `dev` or the release series `0.5`. One site
(`feedback_site_id`) usually publishes several channels at once (`/dev/` and
`/stable/`), and a rating given on one must never be counted on another.

- `feedback_channel` set: used as written. A channel is 1-64 lower-case ASCII letters,
  digits, `.`, `_` or `-`, starting and ending with a letter or digit; there is one
  spelling, so `Dev` is an error, not a variant.
- `feedback_channel` blank (the default): derived from Sphinx `release` with one exact
  rule. A development release (`0.5.dev0`, `0.5.dev0+git.20261212.a49dcf8`) is `dev`;
  any other canonical PEP 440 release is its series (`0.5.1`, `0.5.0rc1` -> `0.5`).
  A `release` that is not canonical PEP 440 (`""`, `v0.5`) stops the build: set
  `feedback_channel` instead of letting a channel be guessed.

Name a channel after a line that keeps its meaning (`0.5`), not after an alias that
moves (`stable`), so feedback on 0.5 stays with 0.5 after 0.6 becomes stable. An
unversioned site sets a fixed channel, for example `feedback_channel = "latest"`.

### Counters

The counters on a page are the reviewed events the build counts, at build time,
from the folder `feedback_events_dir` names: relative to `conf.py`, it may use
`{site_id}` and `{channel}`, and it may not leave the documentation source
directory (POSIX and Windows rules, symbolic links refused). The git and GitHub
providers write one file per merged review at
`<paths.feedback>/pages/<page digest>/<feedback id>.json`, so a route whose folder is
in the docs repository (`docs/source/_feedback/{channel}` with `conf.py` in
`docs/source`: `feedback_events_dir = "_feedback/{channel}"`) gives the build every
reviewed event of its channel, and there is nothing to regenerate.

- The folder is the complete reviewed set: a page without an event shows `0`, and a
  channel without a folder yet (a new release line) shows `0` everywhere.
- Every file must be a valid `page.feedback-event.v2` event at the path its own site,
  page and id give; an invalid, misfiled, duplicated or oversized file (64 KiB) stops
  the build, so a count is never silently partial. Events of other sites, channels or
  (with `feedback_page_revision`) revisions are skipped.
- Blank means no counters (hidden, unknown).
- An incremental build rewrites the pages whose count changed, even when their source
  did not.
- Answers in a repository of their own are cloned into that folder before the build,
  for example `git clone --depth 1 https://github.com/lab/course-feedback docs/_feedback`
  as a `post_checkout` job of Read the Docs. A database or a webhook is exported into it
  with `export` (below).

Automatic placement uses semantic/theme-compatible candidates and falls back to the
main content/body rather than disappearing on an unknown theme. `.. feedback::` is an
explicit mount escape hatch. If both sidebar and main-bottom mounts exist, they observe
one controller: one busy state, one nonce, one request, one accepted/retry state.

`feedback_endpoint` is explicit and independent from AI Assistant endpoint profiles.
This prevents a chat/share-only profile from silently becoming reviewed-feedback authority.
Deployments that colocate services may point both systems at the same public base, while
others can use a dedicated feedback service. AI Learn pages can be excluded to avoid
duplicating their section/generation feedback.

Counters are counted from reviewed events only, with the exact sign counts
(`positive_count`, `negative_count`, `neutral_count`) kept beside `count` and `score`:
a `-5..+5` score plus a total cannot be turned back into per-button counts. There is
no live page-view counter fetch.


### Quick-button counter placement

The compact thumbs controls expose the reviewed per-sign count as an independently
configurable presentation detail. The public Sphinx setting is
`feedback_buttons_ratings`; use the distinct `left_button_rating` key for the
thumbs-down button and `right_button_rating` for the thumbs-up button. Each value is
`"left"` or `"right"`. A partial dictionary inherits the default for the omitted
button, while unknown keys or values fail the build instead of silently drifting.

The balanced default keeps the counts on the outside edges:

```python
feedback_buttons_ratings = {
    "left_button_rating": "left",
    "right_button_rating": "right",
}
```

```text
[0 | 👎]   [👍 | 0]   [⌄]
[0 | 👎 Not helpful]   [👍 | 0]   [⌄]
[0 | 👎]   [👍 Helpful | 0]   [⌄]
```

Both counts can instead follow their icons:

```python
feedback_buttons_ratings = {
    "left_button_rating": "right",
    "right_button_rating": "right",
}
```

```text
[👎 | 0]   [👍 | 0]   [⌄]
```

Or both can precede their icons:

```python
feedback_buttons_ratings = {
    "left_button_rating": "left",
    "right_button_rating": "left",
}
```

```text
[0 | 👎]   [0 | 👍]   [⌄]
```

The placement changes only visual ordering. Accessible button names, rating values,
selected state, transport payloads, counters, retry/idempotency semantics, and storage
contracts are unchanged. Logical CSS borders (`inline-start`/`inline-end`) preserve the
divider correctly in both LTR and RTL layouts. Because Python dictionaries cannot hold
two copies of the same key, do not repeat `left_button_rating`; use the distinct
left/right keys shown above.

## Standalone service

The package includes a dependency-free ASGI adapter:

```bash
uvicorn _sphinx_ext._sphinx_feedback._service.app:app
```

Feedback is off until a place is named. One word is enough for a usual site; the names of
the repositories follow from the address of the site:

```bash
FEEDBACK_SITE=https://github.com/lab/course     # answers go to lab/course-feedback
FEEDBACK_GITHUB_TOKEN=...                       # may open pull requests there, nothing else
FEEDBACK_ALLOWED_SITE_IDS=course
```

`FEEDBACK_STORAGE` names another place, and copies after a comma. The first place is the main
one: an answer is accepted when it is there.

| Place | Answers are kept in | What happens |
| --- | --- | --- |
| `github`, `gitlab`, `bitbucket` | `<owner>/<site>-feedback`, a folder for each channel | a pull request for each answer |
| `github:lab`, `github:lab/answers`, `gitlab:https://git.example.org/lab/answers` | the same name of another owner; this repository; one on your own server | the same |
| `site@main:docs/_feedback/{channel}` | a folder in the repository of the site | the same |
| `sqlite`, `sqlite:/srv/feedback.sqlite3` | a database file | no network at all |
| `/srv/feedback` | a folder on this server, under Git | a commit for each answer, no network |
| `https://ingest.example.org/v1/events` | another service | a signed request for each answer |
| `off` | nowhere | every answer is refused, whatever else is set |

Every repository can have a branch and a folder, `github:lab/answers@main:all/{site_id}/{channel}`.
What comes after the first place depends on what it is:

- **A Git platform is a copy that the main repository fills by itself**, with one small job
  ([how](../../../../maintenances/_externals/_sphinx_ext/_notes/STORAGE.md#how-a-copy-is-filled)).
  `FEEDBACK_STORAGE=github, gitlab` means `lab/course-feedback` and
  `lab/course-feedback-backup`. The service has no key for the copy and does not write to it:
  every answer is a proposal that a person merges, and nobody wants to merge it twice.
- **A database, a folder or another service gets each answer along with the main place**,
  within `FEEDBACK_MIRROR_TIMEOUT_SECONDS` or not at all.

Look at it before you switch it on. This writes nothing:

```bash
python -m _sphinx_ext._sphinx_feedback check-provider
```

`FEEDBACK_ALLOWED_SITE_IDS` is an optional exact server-side allowlist. It prevents a
direct client from changing the browser-supplied `site_id` to pollute another logical
site; any other `site_id` is answered with `422 site_not_allowed`. Blank accepts any
site; with routes (below) it defaults to the routed sites.

## Routing by site and channel

One service can take the answers of many sites. `FEEDBACK_ROUTES_FILE` names a route table
(contract `page.feedback-routes.v1`) that decides, per event, where the answers of one site
and one docs channel are kept. It replaces `FEEDBACK_STORAGE` and `FEEDBACK_SITE`: one of them
beside it stops the service at start, so no setting is silently ignored.

```json
{
  "contract": "page.feedback-routes.v1",
  "routes": [
    {"id": "course", "site_id": "course", "channels": ["*"],
     "site": "https://github.com/lab/course"},
    {"id": "docs-dev", "site_id": "my-docs", "channels": ["dev"],
     "site": "https://github.com/org/my-docs",
     "storage": "site@main:docs/_feedback/{channel}"},
    {"id": "docs-releases", "site_id": "my-docs", "channels": ["*"],
     "site": "https://github.com/org/my-docs", "storage": ["github", "gitlab"]}
  ]
}
```

- Routes are tried in file order; the first whose `site_id` matches and whose channel
  pattern matches wins. `*` matches one or more channel characters. A pattern that an
  earlier route always wins is refused.
- `site` and `storage` are the two settings above, for one route. One of them is needed.
- The folder of a word may use `{site_id}` and `{channel}`. So may `repo`, `branch`,
  `database`, `repository_path`, `url` and `paths.feedback` of a target that is
  [written out](#storage-providers).
- A site or channel with no route is answered with `422 route_not_found` before the
  request uses rate-limit budget; it is never stored somewhere by default.
- Each route is rendered for one sample channel at start and must pass every target rule.
  A channel that still renders an invalid target (a name too long,
  say) is answered with `503`, code `route_target_invalid`, and nothing is stored.
- The table is public data: credentials are named by `token_env`, never written in it.

The Scikit-Plots proxy ships `page_feedback_routes.json`: feedback on
`scikit-plots.github.io` (`scikit-plots`) opens a pull request in
`scikit-plots/scikit-plots`, feedback on `scikit-plots-learn.readthedocs.io`
(`scikit-plots-learn`) one in `scikit-plots/learn`, each under
`docs/source/_feedback/<channel>`. A Space that sets one of the three settings uses that
instead.

## Supporting any site

A site works when three values agree, with or without the AI assistant (this package
imports neither the AI assistant nor AI Learn, and a build may list both extensions):

| Site (`conf.py`) | Service (environment) | Failure when they disagree |
| --- | --- | --- |
| `feedback_site_id` | listed in `FEEDBACK_ALLOWED_SITE_IDS` (when set) | `422 site_not_allowed` on submit |
| site origin, e.g. `https://user.github.io` (no path) | listed in the CORS allowlist | browser blocks the response |
| `feedback_events_dir` | the folder the storage route writes, seen from `conf.py` | every page shows `0` |

The Scikit-Plots sites are configured this way:

| Site | `feedback_site_id` | `feedback_events_dir` |
| --- | --- | --- |
| `https://scikit-plots-learn.readthedocs.io/en/latest/` | `scikit-plots-learn` | `_feedback/{channel}` (scikit-plots/learn) |
| `https://scikit-plots.github.io/dev/` | `scikit-plots` | `_feedback/{channel}` (scikit-plots/scikit-plots) |

Whether the deployed proxy accepts each site is visible without a submission:
`GET https://scikit-plots-ai.hf.space/health` returns `page_feedback.default_site_ids_allowed`
(`{"scikit-plots-learn": true, "scikit-plots": true}` once the Space runs this release or
sets `FEEDBACK_ALLOWED_SITE_IDS=scikit-plots-learn,scikit-plots`). Other site IDs a
deployment adds are counted (`allowed_site_id_count`), never listed.

For high-assurance deployments, an optional local authority manifest can also bind
accepted pages (and optionally exact revisions) without adding browser secrets or page-view
network calls:

```bash
FEEDBACK_PAGE_AUTHORITY_FILE=/srv/feedback/page-authority.json
```

```json
{
  "contract": "page.feedback-authority.v1",
  "sites": {
    "my-docs": {
      "index": "",
      "guide/install": "rev-42"
    }
  }
}
```

An empty revision means “page existence is authoritative, revision is not pinned.” A
non-empty revision must match exactly. An explicitly configured empty manifest authorizes
zero pages; it never falls back to unrestricted mode. The manifest is server-side policy,
not participant identity.

SQLite uses WAL, full
synchronization, a bounded busy timeout, lock-aware first-open initialization, and an
idempotent primary key on the event nonce. Readback cross-checks the stored feedback ID,
site/channel/page index metadata, request commitment, and canonical event JSON before
aggregation. The database records its schema version (`PRAGMA user_version`, now 2);
a file written by an older store is refused with that reason rather than half-read, so
name a new file after upgrading.
No participant, network-identity, or timestamp column is stored by this provider.

GitHub pull-request review is implemented as the external reviewed provider. Its
credential fallback is target-scoped and server-only:

```text
FEEDBACK_GITHUB_TOKEN
→ GITHUB_TOKEN
→ AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR
```

GitLab (gitlab.com and self-managed) and Bitbucket (Cloud, and Data Center through
`api_url`) run the same reviewed-change engine as GitHub (`_service/_forge.py`): one
branch, one immutable event file, one review, the branch-scope proof, and reconciliation
after a broken connection at every step. The service never pretends that an unsupported
provider is safe or available.

Hugging Face is understood by the target schema and refused at start, with this reason:
the Hub numbers pull requests itself (`refs/pr/<n>`), and its API documents listing them by
author, type and status only (its `search` and `sort` parameters have no documented
behaviour), so a retried submission cannot find the review it opened and could open a
second one; nor is there a documented diff format that would show a pull request adds only
the event file. Those are the reviewed-change guarantees, so there is no native adapter.
Deliver feedback to the Hub through `webhook` (a receiver that writes there, with its own
review policy) or `custom`.

Exactly one place is the main one. Mirrors (a database, a folder or another service after it)
fan out concurrently and are bounded by `FEEDBACK_MIRROR_TIMEOUT_SECONDS` (8 seconds by
default); a primary success plus mirror failure/timeout is accepted with a degraded mirror
receipt. If the parent request is cancelled after primary acceptance, unfinished mirror tasks
are cancelled and joined rather than left detached. A primary failure is never converted into
success by a mirror. Provider paths derive from a digest of `site_id + page_id`, not a
browser-controlled repository path. A word keeps review links private; a target that is
written out can show them with `expose_links`.

For cross-origin static sites, configure an exact `FEEDBACK_ALLOWED_ORIGINS` allowlist.
`FEEDBACK_ORIGIN_POLICY` (same values as `feedback_endpoint_policy`, default `strict`)
decides which origins may be listed: `strict` accepts HTTPS on port 443 and loopback
HTTP(S); `private-network` adds intranet HTTP and HTTPS on any port. Credentialed CORS is
not enabled. Blank means no CORS headers; a same-origin endpoint needs none.

The standalone ASGI adapter uses the direct peer address for abuse control by default.
Behind a reverse proxy, opt in to forwarded-address processing only by declaring the
proxy networks you actually control:

```bash
FEEDBACK_TRUSTED_PROXY_CIDRS=10.0.0.0/8,2001:db8:1234::/48
```

`X-Forwarded-For` is ignored unless the immediate ASGI peer belongs to one of those
networks. The chain is then walked right-to-left until the first untrusted hop. Malformed
forwarding metadata falls back to the direct peer, so it may over-limit but cannot create
attacker-controlled rate identities. Literal or collectively equivalent whole-address-family
trust (for example two complementary `/1` networks) is rejected. Only declare proxies that
you control and configure them to overwrite or safely append forwarding metadata; trusting a
proxy that simply relays attacker-supplied `X-Forwarded-For` defeats any downstream parser.
This setting does not make the process-local limiter global across workers.

## Endpoints and network policy

`feedback_endpoint` takes three forms, checked at build time by `feedback_endpoint_policy`
(the service applies the same rule to `FEEDBACK_ALLOWED_ORIGINS` through
`FEEDBACK_ORIGIN_POLICY`):

| Form | Example | `strict` (default) | `private-network` | `any` |
| --- | --- | --- | --- | --- |
| same-origin path | `/v1/feedback` | yes | yes | yes |
| HTTPS, port 443 | `https://feedback.example.org/v1/feedback` | yes | yes | yes |
| loopback HTTP(S), any port | `http://localhost:8000/v1/feedback` | yes | yes | yes |
| HTTPS, other port | `https://feedback.corp:8443/v1/feedback` | no | yes | yes |
| HTTP, private host | `http://feedback.internal:8080/v1/feedback` | no | yes | yes |
| HTTP, public host | `http://feedback.example.org/v1/feedback` | no | no | yes |

A private host is decided lexically, with no DNS lookup: RFC 1918, CGNAT (`100.64/10`),
link-local and unique-local IP literals; single-label names (`feedback`); names under
`.internal`, `.local`, `.localhost`, `.home.arpa`; and names under the suffixes listed in
`feedback_private_host_suffixes` (service: `FEEDBACK_PRIVATE_HOST_SUFFIXES`), for example
`[".corp.example"]`. Credentials, queries and fragments are refused under every policy.

Pick by deployment:

- **Public site, hosted service**: `strict`, HTTPS endpoint, origin in the allowlist.
- **Docs and service behind one server** (reverse proxy, intranet portal, offline
  laptop): `strict` with the same-origin path `/v1/feedback`; no CORS at all.
- **Intranet, internal CA or plain HTTP**: `private-network`.
- **Anything else**: `any`, knowing comments then cross networks unencrypted.

Browsers block an `http://` endpoint on an `https://` page (mixed content) whatever the
policy says.

## Storage providers

[Words](#standalone-service) say what a usual site needs. For the rest, `FEEDBACK_STORAGE` and
the `storage` of a route also take a list of targets that are written out: exactly one
`primary` and up to four `mirror`s.

| Provider | Where events go | Network | In one word |
| --- | --- | --- | --- |
| `github` | branch + reviewed pull request on github.com or GitHub Enterprise | HTTPS | `github`, `github:https://ghe.example/lab/answers` |
| `gitlab` | branch + merge request on gitlab.com or self-managed GitLab | HTTPS | `gitlab`, `gitlab:https://git.example.org/lab/answers` |
| `bitbucket` | branch + pull request on Bitbucket Cloud, or on Bitbucket Data Center (`api_url`) | HTTPS | `bitbucket` (Cloud) |
| `sqlite` | one SQLite file | none | `sqlite:/srv/feedback.sqlite3` |
| `git` | one commit per event in a local working tree | none | `/srv/feedback` |
| `webhook` | HMAC-signed POST to any receiver | HTTP(S) | `https://ingest.example.org/v1/events` |
| `custom` | your own Python adapter (`factory: "pkg.mod:make"`) | yours | – |
| `huggingface` | a copy only (reason above) | | `github, huggingface` |

A mirror on `github`, `gitlab` or `bitbucket` is refused: it would open a second review for
every answer. Write the platform as a second word instead. Each target accepts only its own
keys, so a key meant for another provider fails at start instead of being ignored:

```json
[
  {"id": "review", "provider": "github", "role": "primary", "repo": "org/docs-feedback",
   "api_url": "https://ghe.example/api/v3", "paths": {"feedback": "feedback"}},
  {"id": "archive", "provider": "webhook", "role": "mirror",
   "url": "https://feedback-ingest.example.workers.dev/v1/events"},
  {"id": "warehouse", "provider": "custom", "role": "mirror",
   "factory": "acme_feedback.store:make", "options": {"table": "page_feedback"},
   "token_env": "FEEDBACK_WAREHOUSE_TOKEN"}
]
```

Defaults: `api_url` `https://api.github.com` (github), `https://gitlab.com/api/v4`
(gitlab), `https://api.bitbucket.org/2.0` (bitbucket: Bitbucket Cloud; a Bitbucket Data
Center REST root `https://<host>[/<context>]/rest/api/1.0` selects Data Center, and any
other value is refused); token
aliases `FEEDBACK_GITHUB_TOKEN` → `GITHUB_TOKEN` → `AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR`,
`FEEDBACK_GITLAB_TOKEN` → `GITLAB_TOKEN` (sent as `PRIVATE-TOKEN`),
`FEEDBACK_BITBUCKET_TOKEN` → `BITBUCKET_TOKEN` (an access token, sent as
`Authorization: Bearer`; on Data Center an HTTP access token, personal, project or
repository, with write permission); `webhook` secret `FEEDBACK_WEBHOOK_TOKEN`; `paths.feedback`
`feedback`; base `branch` `main` (never `feedback`). GitLab `repo` may name nested groups
(`group/subgroup/project`); a Bitbucket Data Center `repo` is `<project key>/<repository
slug>` (personal `~user` repositories are not supported). An intranet server whose
certificate comes from a private CA is trusted by setting `SSL_CERT_FILE` (or
`SSL_CERT_DIR`) for the service process, which `httpx` reads by default. It replaces the
default CA bundle, so it must also hold the CAs of every other host the service reaches
(a GitHub or webhook target, say); certificate verification is never disabled. Review
URLs must be on the forge's own host and under the configured repository. `git` needs an absolute `repository_path` that is the top of a
working tree; settings can be written on Windows for a Linux server and the other way
round, and the service refuses at start a path that is not absolute on its own system; commits use the identity `sphinx-feedback <sphinx-feedback@localhost>`,
whatever the server's own Git settings say, and leave pushing to you. `custom` options are short non-secret scalars; secrets come from
`token_env`. The adapter contract is in `_service/_custom.py`.

## Webhook delivery and Cloudflare

The `webhook` provider POSTs `page.feedback-delivery.v1`, canonical JSON
`{"contract", "event", "feedback_id", "request_hash"}`, with
`X-Feedback-Signature-256: sha256=<HMAC-SHA256(secret, body)>` and
`X-Feedback-Delivery: <feedback_id>`. The receiver answers 2xx
`{"status": "accepted"|"replay", "feedback_id", "request_hash"}`, or 409 for a feedback ID
stored with different content. It must be idempotent: the browser retries with the same
feedback ID. Redirects are not followed. Python receivers can use `_service._webhook.verify`.

Cloudflare, by role:

- **Receiver/storage**: `_service/receivers/cloudflare_worker.js` is a reference Worker
  that verifies the signature and stores each event once in D1 (primary key on
  `feedback_id`; KV is eventually consistent and is not used for authority). Deployment
  steps are in its header. Browsers never call it; only the service does.
- **In front of the service** (proxy or Cloudflare Tunnel for an intranet service): set
  `FEEDBACK_TRUSTED_PROXY_CIDRS` to the networks that actually connect to the service, so
  rate limiting sees the client address and not the edge's.
- **Static hosting** (Pages): any of the endpoint forms above; a Pages site with a
  separate service needs its origin in `FEEDBACK_ALLOWED_ORIGINS`.

The Scikit-Plots chat Worker has no `/v1/feedback` route on purpose: a chat/share edge
must not become feedback authority.

## Logging

Service records go to the `sphinx_feedback.service` logger. Every record carries a
structured `record.feedback` dict for JSON formatters, with an `event` field:

| `event` | Level | Fields |
| --- | --- | --- |
| `service_ready` | INFO | `mode`, `targets` (id, provider, role) |
| `stored` | INFO | `site_id`, `page_id`, `feedback_id`, `status`, `provider`, `degraded_mirrors` |
| `rejected` | WARNING | `site_id`, `page_id`, `feedback_id`, `code` |
| `conflict` | WARNING | `site_id`, `page_id`, `feedback_id` |
| `unavailable` | ERROR | `site_id`, `page_id`, `feedback_id`, `code` |

The provider exception behind `unavailable` is logged only at DEBUG. Never logged, at any
level: comment text, contributor credit, client addresses, request headers, credentials.
`feedback_id` is the per-event nonce, not a person.

```python
import logging

logging.getLogger("sphinx_feedback.service").setLevel(logging.INFO)
```

```bash
uvicorn scikitplot._externals._sphinx_ext._sphinx_feedback._service.app:app --log-config logging.yaml
```

The Sphinx adapter prints one line per build with `sphinx-build -v`: site ID, endpoint,
counter source, events folder, and the files read, counted and skipped.

## Generators (CLI)

```bash
python -m scikitplot._externals._sphinx_ext._sphinx_feedback init \
    --site-id my-docs --endpoint /v1/feedback --site https://github.com/lab/course
python -m scikitplot._externals._sphinx_ext._sphinx_feedback export \
    --site-id my-docs --channel dev --events review-repo/feedback \
    --sqlite feedback.sqlite3 --out docs/source/_feedback/dev
```

```bash
python -m scikitplot._externals._sphinx_ext._sphinx_feedback check-provider
```

`check-provider` reads the same environment as the service and, for every forge target,
resolves the credential and the base branch and looks up a branch that cannot exist,
which exercises the calls a submission makes without writing anything; it also checks
`git` working trees and `sqlite` directories, and skips `webhook`/`custom` (any call would
deliver). For Bitbucket Data Center it also reads the changes of the base head and checks
that they have the shape the adapter relies on (`path.components`, a change `type`); the
adapter's call shapes come from Atlassian's REST reference and are tested against a mock
server only, so this is how they are confirmed on yours. Run it once against a real
repository before enabling a forge.

`init` prints a `conf.py` block and the service environment, validated with the same
rules as the build and the service (`--channel` writes a fixed `feedback_channel` for an
unversioned site). `export` reads the provider event layout
(`pages/<digest>/feedback-<nonce>.json`) and SQLite stores, keeps one site and one
channel, and writes their events into `--out` in the same layout, for
`feedback_events_dir`. Re-running it is safe; an event already exported with other
content stops it. Its report line gives the events written, unchanged and skipped.

## Idempotency and broken-pipe recovery

The canonical request commitment is SHA-256 over normalized, key-sorted UTF-8 JSON.
Semantics are:

```text
same feedback_id + identical request  -> replay success
same feedback_id + different request  -> conflict
new feedback_id                        -> independent event
```

### Why a page was not helpful

One press on a thumb stays enough. After it the widget offers one line, *Say what was wrong…*
or *Say what helped…*. The text is an event of its own with `mode: "reason"`; its `about` holds
the feedback ID of the rating. It is reviewed like every other event, and the counters skip it:
a reader who rates and then writes is one reader. It can come later in the same tab, once, and
only when `feedback_detailed_enabled` and `feedback_comment_enabled` are on.

Update the **service before the pages**. An older service refuses `mode: "reason"`; the rating
is stored all the same, and the text stays in the form.

### When delivery is uncertain

A failed request does not say whether the answer was stored: the reply may have been lost. The
widget never locks and never guesses. Until one answer is confirmed, every answer the reader
gives is sent under the **same** id, and the service stores at most one per id:

| The reader | First answer never arrived | First answer did arrive |
|---|---|---|
| presses *Try again* | stored (202) | confirmed (202, `replay`) |
| chooses another answer | the new one is stored (202) | 409; the first is kept, and the widget says which |
| presses *Don't send*, votes later | the new one is stored (202) | 409; the earlier one is kept |

After a 409 the widget finds the stored answer by repeating the earlier ones. That cannot store
anything, because the id is taken. A receiver must therefore answer 409, and nothing else, for an
id stored with different content. Nothing is sent when a page loads.

A final refusal (400, 403, 413, 415, 422) and a page without `https`, where the browser offers
no SHA-256, are reported as such and offer no retry.

The GitHub adapter uses deterministic event paths/branches and reconciles ambiguous
failures after branch creation, event commit, and pull-request creation. Repository event
files are deterministic, key-sorted, two-space-indented UTF-8 JSON with a final newline so
maintainers can review them comfortably. Formatting is deliberately not event identity:
the adapter strictly decodes existing repository JSON (rejecting duplicate keys and
non-finite numbers), validates the event contract, compares canonical event semantics, and
then verifies the exact one-file review-branch diff before treating a retry/race as success.
This preserves idempotent replay for older compact one-line event files while different
durable content still conflicts. Redirects, over-fragmented responses, and oversized
provider responses are rejected. The branch scope is rechecked after pull-request
creation/reconciliation so a mid-flight branch mutation cannot produce a success receipt.
The deterministic review branch is also forbidden from colliding with the configured base
branch, preventing a maliciously chosen event nonce from turning reviewed publication into
a direct base write. The GitHub base branch name `feedback` is rejected at startup as well,
because Git ref namespace rules make it incompatible with every deterministic
`feedback/<nonce>` branch.

## Current boundary

The browser core is intentionally usable without Sphinx-specific markup, but non-Sphinx
hosts must provide their own explicit `site_id`, `page_id`, endpoint, and mount config.
The Sphinx package remains the adapter that supplies those values automatically.

Without `FEEDBACK_PAGE_AUTHORITY_FILE`, the server validates canonical page identifiers
but does not prove that every submitted page currently exists. `FEEDBACK_ALLOWED_SITE_IDS`
closes cross-site authority, while the optional manifest closes page/revision authority.
Neither mechanism authenticates a person; both constrain what anonymous page reaction the
service is willing to accept.


### Abuse-control deployment note

The bundled standalone limiter and the proxy retry accelerator are intentionally in-memory,
process-local controls. They never become feedback identity. Multi-worker/public deployments
that need a globally authoritative new-event quota should enforce that quota at a shared
edge/Redis layer; the Scikit-Plots proxy already keeps Redis authoritative when configured.

## Quick-action icon rendering

The compact quick controls use namespaced inline SVG geometry for thumbs-down, thumbs-up,
and the details chevron so their primary appearance is stable across operating systems and
emoji fonts. The SVGs are created with the DOM namespace API (not `innerHTML`), are marked
`aria-hidden`, and never replace the buttons' accessible names.

Unicode `👎`, `👍`, and `⌄` remain a fail-safe fallback if SVG DOM creation is unavailable or
throws. The detailed `-5…+5` scale intentionally keeps its expressive emoji faces. No icon
font, CDN, image request, AI Learn stylesheet, or other cross-extension asset dependency is
introduced.
