---
title: sphinx-ai-assistant proxy
emoji: 🔁
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
hf_oauth: true
hf_oauth_scopes:
  - inference-api
license: bsd-3-clause
short_description: Thin OpenAI-compatible proxy for sphinx-ai-assistant
---

# sphinx-ai-assistant proxy

Server-authoritative proxy for the **sphinx-ai-assistant** Sphinx
extension.  Runs as a free CPU Docker Space on HuggingFace.  Accepts
unauthenticated requests from the browser widget, resolves the upstream model
backend, injects the required auth header server-side, and returns the
response — keeping all tokens out of the browser.

---

> **Security contract:** browser requests use `scikitplot-chat-v1`; the proxy constructs the authoritative system role and rejects client `system`/`developer`/tool authority.

### First-class resource transport

`scikitplot-chat-v1` now has two wire forms. Text-only requests remain bounded `application/json`. Requests containing raw files use `multipart/form-data` with exactly one UTF-8 JSON field named `request` plus one `resource:<id>` file part for every descriptor in `request.resources`. Resource bytes are streamed through bounded multipart parsing, spooled by Starlette, re-measured, SHA-256 hashed, and classified from a bounded signature prefix before any provider adapter receives them. Client filenames, MIME types, sizes, modalities, and intents are untrusted declarations; routing uses proxy-verified facts.

The transport recognizes modality classes rather than hard-coding provider promises: `text`, `image`, `animated_image`, `vector_image`, `audio`, `video`, `document`, `archive`, `data`, and `binary`, with intents `auto`, `raw`, `extract`, or `context`. `/health` advertises deployment byte/count ceilings plus a bounded initial capability map, and `/v1/resource-capabilities?model=...` resolves an allowed model on demand so large model catalogs do not inflate the health document. Provider identity follows the actual upstream path, not the model namespace: a model named `openai/...` still uses the Hugging Face adapter when the request is routed through HF Inference Providers.

Run 127 separates **route planning** from **credential-bearing execution**. The global resource transport is enabled, while each real-provider model row stays `plan-only` until an executor is explicitly enabled for its actual upstream path; the panel detects that state before multipart construction so a large file is not uploaded merely to receive an executor-pending response. Run 130 enables the exact official OpenAI Path-1 executor; Run 131 adds the exact official Anthropic Messages Path-1 executor; Run 133 enables native Gemini Files + Interactions on the exact official Google Interactions Path-1 route; and Run 135 enables task-aware Hugging Face Chat/VLM execution only on the exact official Path-3 router with `HF_TOKEN`. `stub/mirror` remains an enabled all-modality diagnostic route. Explicit intent is authoritative: `raw` may use only native/tool routes, `extract` only extract, and `context` only context—no silent fallback changes the user's requested handling.

### Tree-preserving ZIP edit workspace

Run 137 introduces `_space/_utils/_zip_workspace.py` as a provider-neutral server-side primitive
for the later "edit selected files and return the complete project ZIP" artifact flow.
The source ZIP, not a selected-file subset, owns the tree. Only exact existing regular
files may be replaced; additions, deletions, renames, directory replacement, symlinks,
and special filesystem entries fail closed. No archive entry is extracted to a project
directory and `extract()`/`extractall()` are not used.

The workspace bounds entry count, per-entry and aggregate uncompressed bytes, source bytes,
aggregate replacement bytes, compression ratio, and resulting output growth before commit.
It canonicalizes path aliases with NFC + case folding, rejects traversal/absolute/drive/
backslash/control/bidi/trailing-dot-space paths and structural file/descendant collisions,
and supports only STORED and DEFLATE entries at this boundary. Mutable source bytes are
SHA-256 checked before and after the rewrite and the returned receipt remains bounded and
provider-neutral.

Run 138 upgrades the rewrite engine from semantic preservation to a **surgical local-record
copier**. Every untouched entry keeps its original local header, compressed payload, and
optional data descriptor byte-for-byte; only authorized changed entries are recompressed.
The central directory is rebuilt in the original logical entry order with new local offsets,
portable metadata, and non-ZIP64 bounded sizes. Stale central ZIP64 transport extras are
removed. The final archive is then reopened and every unchanged payload is still
CRC/decompression-verified, so raw copying does not make corrupt source payloads acceptable.
This removes recompression cost for large untouched trees while keeping the Run 137
corruption gate intact.

Archive wrapper bytes are not promoted to project authority. A self-extracting preamble is
dropped from the returned ZIP, bytes trailing the EOCD are rejected, and directory entries
cannot carry hidden file payloads. Multi-disk, archive-level ZIP64, unsupported
general-purpose flags, malformed local extras, unsupported central-directory adjuncts, or
local/central flag inconsistencies fail closed. The source generation is copied to a bounded
server-owned archive spool after SHA-256 binding; inspection and raw-record copying use that
stable snapshot while the caller source is rehashed around the operation.

Run 139 adds the API/orchestration layer in `_space/_utils/_zip_artifact.py` and
`POST /v1/artifacts/zip-edit`. Its request contract has separate source, authorization, and
proposal blocks. `authorization.paths` is the only edit grant; `proposal.replacements` is
untrusted model/client data and can only reference that grant. The workspace re-checks the
authorization set against the exact source archive, including authorized paths that receive
no replacement, so authorization cannot predeclare nonexistent future paths.

Wire form:

```text
manifest                         UTF-8 JSON scikitplot-zip-edit-v1
archive                          complete source ZIP
replacement:<proposal-id>        raw replacement bytes (one per proposal row)
```

Every source/replacement part is independently measured and SHA-256 checked against the
manifest. Active multipart limits enforce 512 MiB source, 64 MiB per replacement, 256 MiB
aggregate replacements, at most 256 replacement parts, and a bounded manifest/request.
The rewrite runs off the async event loop and replacement file handles are copied into
bounded server-owned spools in chunks before compression. The response streams the complete
verified ZIP and exposes only a path-free `scikitplot-zip-edit-receipt-v1` header plus the
output SHA-256 and server-sanitized download filename.

The API cannot infer whether a browser gesture was genuinely human approval. Therefore the
client-side contract is equally important: only explicit user-selected paths may populate
`authorization.paths`; a model proposal may populate proposal rows/content, but never the
authorization block.

Run 140 closes that client/server handshake. `/health` now gives the browser the artifact
receipt contract plus the exact default `max_source_bytes`, `max_entry_bytes`, and
`max_replacement_total_bytes` enforced by `_zip_workspace.py`. These are additive capability
fields; absence, malformed values, a different contract/version, or a non-relative artifact
endpoint causes the browser edit lane to stay disabled.

The browser's model-facing contract is deliberately **not** the server manifest. The reader
selects exact archive paths locally, while the model receives ephemeral `fN` ids and may
return only complete UTF-8 replacement content for those ids. After local diff review the
browser resolves ids back to reader-owned paths, creates independent `rN` multipart ids,
then constructs `authorization.paths` from current UI state. Thus provider/model output
cannot be copied directly into either the server authorization block or archive structure.
The proxy continues to treat all manifest/replacement bytes as untrusted and independently
rebinds size/SHA-256 generations before Run 138 surgical rewriting.


Run 141 does **not** change the `scikitplot-zip-edit-v1` artifact endpoint. It adds typed
client input lanes above the existing contracts. Passive SVG is still a text replacement and
therefore reaches the artifact endpoint as ordinary replacement bytes after complete-diff
review. Raster/animated images, audio, and video are read-only `scikitplot-chat-v1` resource
inputs only when `/health` advertises an executable raw route for the exact model. Their
opaque `mN` ids and bytes travel through the existing bounded resource multipart parser,
which re-measures, hashes, signature-classifies, and routes actual bytes rather than trusting
the ZIP filename/MIME declaration. They are never copied into the ZIP-edit authorization or
replacement manifest.

This keeps resource **input capability** separate from artifact **mutation capability**.
Run 141 intentionally provides no base64 binary-output convention: a provider that can see a
PNG or MP4 is not assumed to be able to generate a trustworthy replacement file. Future
binary replacement must use a separately advertised output contract (or an explicit
reader-owned local replacement) and still terminate at the same Run 139 authorization and
Run 138 complete-tree verification boundaries.

Run 142 takes only the reader-owned branch of that future path. The browser may stage a
locally chosen replacement for a supported existing media path after signature, size,
dimension/duration, and local decode checks. The existing `scikitplot-zip-edit-v1` endpoint
needs no new mutation authority: the accepted reader-owned path is added to
`authorization.paths`, the raw local file is uploaded as the corresponding replacement part,
and the proxy independently re-measures and SHA-256-rebinds those bytes exactly as it does
for text/SVG replacements. Model `mN` resources remain outside the artifact manifest.

No provider-generated binary output contract is advertised by this proxy in Run 142. In
particular, input routes such as Gemini/OpenAI image or video understanding do not authorize
server-generated media writes, and chat/base64 output is never decoded into a ZIP
replacement. Adding that later requires a distinct capability/version, output byte limits,
provider-output provenance, independent media validation, and the same reader review plus
Run 139/138 authorization/tree checks.


Run 143 adds exactly that distinct output plane at `POST /v1/artifacts/provider-output` under
`scikitplot-provider-artifact-output-v1`. It has its own rate limiter
(`PROVIDER_ARTIFACT_RATE_LIMIT_PER_HOUR`, default 10), 64 KiB request ceiling, 12,000-character
prompt ceiling, 64 MiB global output ceiling, generator-specific output ceilings, strict JSON
schema, and bounded path-free receipt. The request schema contains no ZIP path or authorization
field. The public capability explicitly states that neither chat text nor resource input is
output authority.

Output executors live in a registry separate from both provider chat adapters and resource-input
executors. Stub PNG/WAV generators are deterministic diagnostic fixtures only. Production output
is disabled by default and requires the separate `PROVIDER_ARTIFACT_OUTPUT_ADAPTERS` operator
opt-in plus the dedicated server-only `PROVIDER_ARTIFACT_OPENAI_TOKEN`; it does not reuse
`BACKEND_AUTH_TOKEN` implicitly. The production adapter values are `openai` (the preset below)
and `compatible` (any OpenAI-images-compatible endpoint the operator names; see
[Image output from a compatible endpoint](#image-output-from-a-compatible-endpoint)).
With both output-plane gates, the official OpenAI dedicated GPT Image generator is exposed
for PNG/JPEG/WebP; credentials remain server-side and never appear in capabilities or receipts.
Configuring OpenAI chat/resource input alone does not register it. There is no production generator
for speech: OpenAI switches its speech interface off on 6 January 2027. If no production generator is registered, the UI has no
`Generate with AI…` action.

The proxy validates generated signatures before streaming and returns provider/model/generator,
prompt SHA-256, output SHA-256, size, MIME, and creation time in the bounded
`scikitplot-provider-artifact-output-receipt-v1` header. That receipt is provenance, not mutation
authority. The browser must independently re-hash and media-validate the exact bytes, show the
original/generated preview, collect explicit reader acceptance, and re-check the receipt hash
again before those bytes can enter the existing Run 139 ZIP authorization workflow. Run 138
remains the complete-tree rewrite authority.

### Provider resource execution lifecycle

Run 128 separates route planning from provider-resource ownership even further.  A
provider executor may hold opaque provider file/resource identifiers only inside a
request-scoped `ResourceExecutionSession`; route plans and public receipts never
contain those identifiers.  Preparation is sequential, each successful provider
resource is registered for cleanup immediately, and cleanup runs in reverse order
on success, partial failure, timeout, or task cancellation.  Cancellation is not a
reason to abandon remote cleanup.  Cleanup failures are reported only as sanitized
state (`cleanup_failed`) so provider IDs, tokens, URLs, and raw provider error text
do not cross the public contract.  Merely registering provider capabilities still
does not enable execution: `ProviderExecutorRegistry` is a separate authority and
remains `plan-only` until an executor is explicitly registered.
## How it works — which provider answers

A **model endpoint** is one place the proxy can send a chat request: an address, a key and the
models it accepts. Each site uses its own ordered list of them, so one Space can serve one site
from Nebius and another from Hugging Face.

```
Browser ──POST /v1/chat/completions──▶ this proxy
                                          │ Origin → site profile → its "endpoints", in order
                                          ▼
                 the first endpoint that has its key and serves the requested model
        ┌──────────────┬──────────────────┬───────────────────┬──────────────────────┐
     nebius       huggingface        model-space           backend            your own entry
 AI_MODEL_TOKEN_    HF_TOKEN     HF_SPACES_AUTH_TOKEN  BACKEND_AUTH_TOKEN     AI_MODEL_TOKEN_*
     NEBIUS       (Path 3)       (Path 2, optional)    (Path 1, if set)
```

| Site (`site_id`) | `endpoints` in the shipped profiles |
|---|---|
| `scikit-plots`, `scikit-plots-learn` | `huggingface`, then `nebius`, then `model-space` |
| `sphinx-ai-learn-template` | `nebius`, then `huggingface` |
| any other origin, or a profile without `endpoints` | the deployment default: `backend` when `BACKEND_URL` is set, otherwise `huggingface`, then `model-space` |

- The order decides, not the model's name: a model both providers serve is answered by Nebius
  for the template and by Hugging Face for learn.
- `/health`, `/` and `/v1/resource-capabilities` answer for the calling site, so its studios and
  chat list only models it can use.
- A key is only ever sent to its own endpoint.
- Readers may choose the provider as well: `openai/gpt-oss-20b@nebius` is answered by Nebius or
  by nobody. `/health` lists every provider of the site under `generation_catalog.text_choice`,
  also one that has no credit, with its reason.
- When a provider refuses without charging anything -- "no credit", "wrong key", "I do not serve
  this model" -- the **same** model is asked at the site's next provider, in the same request. The
  answer carries `X-AI-Answered-By`. After any other error nothing is sent twice, because the first
  provider may have done the work. Another model never answers in place of the requested one.
- A provider that refused is passed over for five minutes, or until it answers again.

See [Model endpoints](#model-endpoints) to add a provider or change a site.

Each path has its own independent read timeout so slow CPU inference
(Path 2, ~4–5 min) and fast GPU inference (Path 3, ~30–90 s) coexist
on the same proxy without interfering.

---

## Files in this Space

| File | Purpose |
|---|---|
| `app.py` | Deployment entrypoint (`uvicorn app:app`): exposes the server's `app`, nothing else |
| `_space/` | The server package the Space runs, copied into the image whole |
| `_space/_server.py` | FastAPI proxy application: routes, guards and settings |
| `_space/_providers/` | Upstream model adapters (OpenAI, Anthropic, Gemini, Hugging Face, ...) |
| `_space/_page_feedback/` | Byte-identical deployment mirror of the `_sphinx_feedback` backend |
| `_dataset/deduplicate.py` | Canonical dataset reader/deduplicator CLI (`python -m _dataset.deduplicate`) |
| `_space/_utils/` | Contracts, stores, rate limits, catalogs and telemetry used by the server and the deduplication CLI |
| `_space/_utils/_shared_logic.py` | Shared proxy/service routing, validation, and redaction helpers |
| `_space/_utils/_share_contract.py` | Global Share schema validation, rendering, and edit-capability helpers |
| `_space/_utils/_share_store.py` | Global Share lifecycle authority (`memory` / `sqlite` / `redis`) with capability-digest and bounded-store semantics |
| `_space/_utils/_redis_security.py` | One Redis URL/TLS policy shared by rate, Share, contribution, and provider-artifact lifecycle authorities; strict mode forces verified TLS |
| `_space/_utils/_contribution_ledger.py` | Capability-hashed contribution receipt lifecycle authority |
| `_space/_utils/_dataset_schema.py` | Canonical feedback/contribution schema and normalization |
| `_space/_utils/_storage.py` | Provider-neutral record storage coordinator |
| `Dockerfile` | Digest-pinned two-stage, non-root production container |
| `.dockerignore` | Deny-by-default Docker build-context allowlist |
| `requirements.txt` | Human-readable exact direct-dependency manifest |
| `requirements.lock` | Complete Linux/amd64 CPython 3.11 binary-wheel closure with SHA-256 hashes |
| *(release tooling)* | Not in this folder: the release gates (`security/`), the Redis chaos runner (`ci/`), the bootstrap `gate.py` and `docker-compose.hardened.reference.yml` live in `maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/`. They are maintainer tools; neither the library nor the Space image carries them. |
| `README.md` | This file — HF Space metadata + full documentation |
| `./_dataset/feedback-review.md` | Local ratings, generic page feedback, maintainer Q&A review, update/withdraw semantics, and reviewer operations |
| `./_dataset/contributions.md` | Reader + maintainer contribution lifecycle, native review, receipt management, and scenario guide |
| `./_dataset/storage.md` | Deep multi-store operations, provider topology, migration, deduplication, and training-data assembly |

> **Critical** — commit the complete `_space/` package with `app.py`. The Dockerfile
> copies it as one directory, so no runtime module can be omitted one by one, and every
> module in it imports its siblings relatively: the Space runs the same code, under one
> name, as the tests do. `_space/_page_feedback/` is a deterministic deployment mirror of
> the authoritative `_sphinx_feedback` backend and must remain byte-matched by tests. The
> only supported root-level Python entrypoint is `app.py`; the dataset tools run as
> `python -m _dataset.deduplicate` from the same folder.

---

## Endpoints

| Method | Path | Purpose | Notes |
|---|---|---|---|
| `GET`  | `/`                    | Status page — routing config, token states, `contribute_ready` flag | Always 200 while running |
| `GET`  | `/health`              | Minimal liveness probe for container orchestrators | Always `{"status":"ok"}` |
| `HEAD` | `/`                    | Health-monitor probe (no body) | Required by HF uptime monitor |
| `HEAD` | `/health`              | Health-monitor probe (no body) | Required by HF uptime monitor |
| `POST` | `/`                    | Backward-compat alias for `/v1/chat/completions` | Identical behaviour |
| `POST` | `/v1/chat/completions` | Primary proxy — routes to Path 1 / 2 / 3 | Negotiates SSE vs JSON; never relabels JSON as SSE |
| `POST` | `/v1/feedback`         | Submit generic documentation-page feedback (`page.feedback-request.v2`) through `_sphinx_feedback` | Separate page-feedback service; no Assistant telemetry fallback |
| `POST` | `/v1/feedback/review` | Open one explicit content-bearing feedback review for exactly one Q&A | Separate versioned review + training consent; provider-native PR/MR; merge makes the Q&A + quality signal eligible |
| `PUT` | `/v1/feedback/review/{receipt}` | Update the same open feedback review | Requires `X-Feedback-Review-Token`; identical content is a no-op |
| `GET` | `/v1/feedback/review/{receipt}` | Read content-free feedback review status | Requires `X-Feedback-Review-Token`; detects manual provider merge |
| `DELETE` | `/v1/feedback/review/{receipt}` | Withdraw pending or merged maintainer feedback | Requires `X-Feedback-Review-Token`; closes pending review or removes current canonical feedback view |
| `POST` | `/v1/share`            | Validate/store a structured snapshot; returns a fixed-path fragment URL and supports recoverable create-once semantics | Server owns representation/MIME; storage is `memory`, `sqlite`, or `redis` according to deployment policy |
| `GET`  | `/v1/share`            | Serve the fixed Share viewer shell | Public locator stays in `#share=...`; fragment is browser-local |
| `POST` | `/v1/share/read`       | Resolve/render a public read-only snapshot | Locator is JSON body data, never request-path data |
| `POST` | `/v1/share/download`   | Download the canonical shared artifact with a provenance filename | Locator stays in JSON body; supports JSON/HTML/TXT/YAML/TOML |
| `POST` | `/v1/share/status`     | Content-free lifecycle probe | Locator is JSON body data; `no-store` |
| `POST` | `/v1/share/update`     | Replace snapshot while preserving public fragment URL | Requires `X-Share-Edit-Token`; rate-limited |
| `POST` | `/v1/share/revoke`     | Revoke the share | Requires `X-Share-Edit-Token` |
| legacy | `/v1/share/{uuid}`     | Bounded pre-generation compatibility: `HEAD`/`GET` and authenticated `DELETE`; `PATCH` is retired with `410` | Only objects lacking generation-2 metadata are eligible; responses advertise `Deprecation`/`Sunset`/successor headers |
| `POST` | `/v1/contribute`       | Consent-gated contribution intake into the mutable receipt ledger | Rate-limited: 5/client/hour |
| `PUT` | `/v1/contribute/{receipt}` | Update the same pending review | Requires `X-Contribution-Delete-Token`; identical content is a no-op, changed content becomes a new revision on the same PR/MR |
| `GET` | `/v1/contribute/{receipt}` | Read content-free receipt lifecycle status | Requires `X-Contribution-Delete-Token` |
| `DELETE` | `/v1/contribute/{receipt}` | Delete still-pending intake or withdraw an already-promoted contribution from training use | Requires `X-Contribution-Delete-Token`; never claims repository-history erasure |
| `POST` | `/v1/contribute/{receipt}/promote` | Optional API-driven merge/promotion | Requires `CONTRIBUTION_REVIEW_TOKEN`; in `provider-pr` mode it merges the native PR/MR instead of creating a second direct commit |

> **Feedback operators:** start with [`./_dataset/feedback-review.md`](./_dataset/feedback-review.md)
> for local ratings, generic page feedback, one-Q&A maintainer review, revisions, and withdrawal.
> **Dataset operators:** continue with [`./_dataset/contributions.md`](./_dataset/contributions.md)
> for the contribution lifecycle. Use [`./_dataset/storage.md`](./_dataset/storage.md)
> for deep provider-storage, migration, deduplication, and multi-store operations.

### Global Share security contract

`POST /v1/share` accepts only a structured schema-v2 `snapshot`, an allowlisted
`format` (`html`, `json`, `txt`, `yaml`, or `toml`), and `ttlDays`. The client cannot select the
response MIME type, extension, or submit arbitrary rendered HTML for hosting.
The server canonicalizes the snapshot again before storage and renders the
response itself on fixed `POST /v1/share/read`. Canonical artifact downloads use
fixed `POST /v1/share/download`; the response filename is role-aware
(`ai-conversation-global-share-<format>.<ext>`) and never embeds the Share
capability. New public URLs use
`/v1/share#share=<locator>`; the fragment is consumed by the browser viewer and
current read/status/update/revoke requests place the locator in a bounded JSON
body on a fixed endpoint path. This keeps the public read capability out of
ordinary request-URL/access-log fields. Every new or fixed-path-updated object is
stamped with Share transport generation 2. Legacy capability-bearing path routes
serve only pre-generation objects; generation-2 objects return `404` on those
paths. Legacy `PATCH` is retired (`410`) so old path transport cannot extend its
own lifetime; `POST /v1/share/update` migrates an old object to generation 2.
Legacy `HEAD`/`GET`/authenticated `DELETE` remain only while a pre-generation
object is live and advertise `Deprecation`, object-expiry `Sunset`, and a fixed
viewer successor link. Expiry remains explicit: current fixed-path and eligible
legacy operations return `410 Gone` for confirmed expiry.

A successful legacy create returns two separate capabilities:

- `uuid` / `url` — public **read-only** capability;
- `editToken` — private mutation capability required in `X-Share-Edit-Token`
  for current fixed `/update` and `/revoke` operations (and bounded legacy
  `DELETE` during migration). The server stores only its SHA-256 digest.

Current browser clients use the stronger Run-18 recovery envelope. Before the
request, the browser generates the public locator and private management token,
then sends only the locator, an operation ID, and `SHA-256(managementToken)` in
bounded headers. The raw edit/revoke token stays in page memory and is never
part of the create request or create response. If the create response is lost,
the exact same operation can be retried; identical payload + operation +
management digest resolves the existing Share, while conflicting reuse returns
`409`. HTTP/network failure is therefore represented as **outcome unknown**, not
as proof that no public object exists.

Application logs intentionally omit both capabilities and conversation text.
The bundled Uvicorn command disables access logs because a path-based bearer
URL would otherwise appear in the request line. Operators must apply the same
rule to any upstream CDN/reverse-proxy access logs.

Resource defaults are independent from chat payload limits: 500 KiB per Share,
256 live entries, and 16 MiB aggregate storage. Set
`SHARE_MAX_BODY_BYTES`, `SHARE_MAX_ENTRIES`, and `SHARE_MAX_TOTAL_BYTES` lower
when appropriate. The default `SHARE_STORE_BACKEND=memory` is compatibility-only
and is truthfully reported as process-local/non-durable. Use `sqlite` for one
restart-durable local authority, or `redis` for one shared atomic authority
across replicas. `SHARE_REQUIRE_DURABLE=true` and `SHARE_REQUIRE_SHARED=true`
fail writes closed when the selected deployment cannot substantiate those
properties. Redis persistence is never inferred merely because Redis is shared;
set `SHARE_REDIS_DURABILITY_CONFIRMED=true` only after the operator has verified
the external Redis AOF/RDB/managed-service durability contract.

`SHARE_PUBLIC_BASE_URL` may be set to the externally visible
HTTPS base when reverse-proxy ASGI metadata is internal. On Hugging Face Spaces
the proxy automatically prefers the platform-provided `SPACE_HOST` and emits
`https://<SPACE_HOST>`, so the internal HTTP listener does not leak into public
Share URLs. An explicit `http://<same SPACE_HOST>` value is upgraded to HTTPS;
unrelated remote HTTP bases still fail closed. `TRUST_X_FORWARDED_FOR` defaults
to false; enable it only when the ingress proxy is known to overwrite
caller-supplied forwarding headers.


### Pending-review continuity

In `provider-pr` mode the first accepted submission binds the receipt to the
provider-native review ID. Subsequent updates authenticated by the same
participant management capability use `PUT /v1/contribute/{receipt}`.

- identical reviewed content -> `reviewUpdate="unchanged"`, no provider commit;
- changed reviewed content -> `reviewUpdate="updated"`, `reviewRevision += 1`;
- more changes than `REVIEW_MAX_REVISIONS` or the hourly number -> HTTP 429; the last accepted revision stays, and withdrawing still works;
- Hugging Face -> update `refs/pr/N`;
- GitHub/GitLab/Bitbucket -> update the existing source branch;
- merged/closed review -> HTTP 409; the proxy does not silently open a replacement;
- normal status/update/withdraw -> direct lookup by persisted provider review ID;
- bounded repository scanning -> legacy/recovery fallback only.

This makes the provider's ordinary PR/MR page the reviewer dashboard even at
large queue sizes: one receipt stays in the same review thread rather than
opening one new thread per click.

### Participant recovery and maintainer support references

The browser can persist participant management authority outside tab state as either a
private JSON receipt or a compact **private withdrawal code** using the `aicm2.…` format. Both carry the
management capability and must remain secret. They are accepted only against the
currently configured contribution endpoint; an imported receipt never redirects the
browser to an arbitrary endpoint from the file.

Provider-native responses/status also return bounded **non-secret** locator metadata:
`reviewProvider`, numeric `reviewId`, and the stable `reviewPath` such as
`contributions/YYYY/MM/DD/ct_<review-key>.jsonl`. Provider review URLs, repository
tokens, contribution content, and the management token are not included in that
support metadata. This gives participants a safe reference to send maintainers if an
old receipt can no longer be resolved.

A saved capability does not change `CONTRIBUTION_QUARANTINE_TTL_SECONDS` or ledger
durability. Use SQLite/Redis for durable receipt management; treat the non-secret
support reference as the fallback for an expired/lost pending lifecycle record.

### `POST /v1/contribute` — payload schema

The current browser sends **schema v4** with consent **2.0.0**. The endpoint
supports two explicit contribution record families. A whole conversation is one
ordered record:

```json
{
  "schemaVersion": 4,
  "consentFlag": true,
  "consentVersion": "2.0.0",
  "page": "https://your-docs-site/index.html",
  "model": null,
  "records": [
    {
      "recordType": "conversation",
      "messages": [
        {"role": "user", "content": "What is a confusion matrix?", "ts": 1781002584000},
        {
          "role": "assistant",
          "content": "A confusion matrix is...",
          "ts": 1781002584724,
          "model": {"id": "...", "provider": "...", "model": "..."},
          "feedback": {"ratingValue": 2, "ratingLabel": "helpful", "note": "optional"}
        }
      ],
      "message": "optional contribution-level reviewer note",
      "ts": 1781002585000
    }
  ]
}
```

The dedicated **Contribute to dataset** sheet also supports **This Q&A** and
**Rated answers** scopes. Those produce `recordType="qa"` records using the
historical `query` / `answer` shape. The current contribution envelope requires `schemaVersion=4` and `consentVersion="2.0.0"`. Older contribution schemas are rejected rather than migrated at intake.

`POST /v1/feedback` belongs to `_sphinx_feedback` and accepts only `page.feedback-request.v2`. Assistant ratings stay local; explicit content-bearing Assistant review uses `/v1/feedback/review`. Where each site's and docs channel's page feedback is stored comes from `_space/page_feedback_routes.json` (scikit-plots → `scikit-plots/scikit-plots`, scikit-plots-learn → `scikit-plots/learn`, under `docs/source/_feedback/<channel>`); a Space overrides it with `FEEDBACK_ROUTES_FILE`, or with `FEEDBACK_SITE` and `FEEDBACK_STORAGE` for one place ([every way to write one](https://github.com/scikit-plots/scikit-plots/blob/main/scikitplot/_externals/_sphinx_ext/_sphinx_feedback/README.md#standalone-service)); `FEEDBACK_STORAGE=off` takes no page feedback. `/health` reports `route_count` and `default_site_ids_routed`. The page-feedback token (`FEEDBACK_GITHUB_TOKEN`, then `GITHUB_TOKEN`, then `AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR`) needs *Contents* and *Pull requests: read and write* on both repositories ([one key for every repository](#one-github-key-for-every-repository)).

Each accepted contribution record receives a server receipt-scoped dedup key,
but raw accepted content is **not** written to provider repositories immediately.
It enters the mutable contribution receipt ledger first with
`trainingStatus="quarantined"` in the mutable receipt ledger. In the optional `provider-pr` workflow, the proxy also prepares the future `trainingStatus="eligible"` bytes on a provider-native review ref; the canonical branch remains unchanged until merge. Only an independently authorized promotion or native provider merge makes the record eligible.

In `provider-pr` mode reviewers use the repository UI they already know: Hugging Face Pull Requests, GitHub Pull Requests, GitLab Merge Requests, or Bitbucket Pull Requests. Closing/declining rejects the pending review; merging into the configured canonical branch (`main` by default) is the training-eligibility boundary. The browser never receives provider credentials or maintainer review authority.

The compatibility `ledger` mode keeps the historical behavior where only an independently authorized promotion writes
an `eligible` row beneath `contributions/YYYY/MM/DD/<record-id>.jsonl` in the
Primary/Mirrors. Whole-conversation mode contributes one ordered conversation
record; rated-answer mode contributes only explicitly rated Q&A records; the
single-Q&A shortcut contributes only the selected Q&A after the same inspect,
privacy-review, and consent flow.

The contribution inspector distinguishes **Request JSON** from **Cloud projection
JSONL** and includes the selected scope in local filenames (`single-pair`,
`rated-answers`, or `whole-conversation`). Model evidence sent with contributions is
limited to `id`, `provider`, and `model`; transport endpoint URLs, model-info URLs,
labels/descriptions, and default/custom UI metadata are stripped client-side and
again server-side. Page provenance is canonicalized to safe HTTP(S) origin + path.

For operator/developer analysis, keep each `ct_<record-id>.jsonl` file authoritative
and generate a non-authoritative deterministic merged view instead:

```bash
python -m _dataset.deduplicate --from-storage-config --contribution-cloud-merged
```

The generated `ai-contribution-cloud-merged-jsonl-<timestamp>.jsonl` has a manifest
sidecar binding its SHA-256 and Q&A/conversation counts. Derived merged files are
ignored as dataset source authority if copied back into a snapshot.

The receipt's delete capability remains meaningful after promotion. While
pending it removes the content from the active review ledger. After promotion
the same capability records a privacy-minimal `withdraw` tombstone keyed by the
server-owned contribution dedup key and attempts best-effort removal from each
provider's current branch/view. Dataset construction applies the withdrawal
through last-write-wins and excludes both the withdrawn eligible row and the
tombstone itself from training output. Versioned repository history, database
pages/WAL remnants, backups, CDN/provider logs, and infrastructure snapshots are
**not** claimed physically erased.

---

## Configuration

Configure the Space from **Settings → Variables and secrets**. Hugging Face exposes
Variables as non-sensitive deployment configuration and keeps Secrets private. See
[Managing Spaces variables and secrets](https://huggingface.co/docs/hub/spaces-overview#managing-secrets).

### Variables and secrets

Use one simple rule: **configuration goes in Variables; credentials and capabilities go in Secrets**.
Both surfaces become environment variables inside the container, so putting a non-secret value
in Secrets still works technically, but it makes maintenance harder and hides which settings are
actually sensitive.

#### Variables — public / non-sensitive

| Name | Required? | Typical value | Notes |
|---|---:|---|---|
| `RECORD_STORAGE_TARGETS` | Multi-store deployments | JSON array | Provider-neutral Primary + Mirrors topology. May contain repo IDs and `token_env` **names**, never token values. If repository topology itself is confidential, it is acceptable to store this JSON as a Secret instead. |
| `TRAINING_DATASET_REPO` | Legacy HF-only mode | `scikit-plots/ai-assistant-contributions` | Repository identifier, not a credential. If this is currently stored as a Secret, it can be moved to Variables unless you intentionally treat the repo identity as confidential. Ignored as the active topology when `RECORD_STORAGE_TARGETS` is set. |
| `ALLOWED_MODELS` | No | comma-separated model IDs | Exact Path-3 model allow-list. Do not use `*`; an explicit model list prevents the proxy from becoming a general-purpose inference relay. |
| `HF_SPACES_MODEL_NAMESPACES` | No | `scikit-plots` | Model owner prefixes routed through the configured Path-2 model Space. |
| `ALLOWED_ORIGINS` | Custom sites only | comma-separated origins | Exact browser origins such as `https://docs.example.org`. Origins contain only scheme + host (+ optional port): no path, query, fragment, or trailing page URL. |
| `ALLOWED_ORIGINS_MODE` | No | `additive` | `additive` keeps the bundled Scikit-plots origins and adds `ALLOWED_ORIGINS`; `replace` trusts only `ALLOWED_ORIGINS` and is the recommended mode for forks/downstream sites that want their own CORS boundary. |
| `LOCAL_DEV_ORIGINS` | Local browser development only | empty | Comma-separated **exact loopback origins** such as `http://127.0.0.1:8000` or `http://localhost:8000`. Non-loopback/public hosts are ignored. This is intentionally separate from `ALLOWED_ORIGINS` so local testing does not widen the public-site trust boundary. |
| `SITE_PROFILES_FILE` | No | bundled `_space/site_profiles.json` | Path to a site-profile registry (contract `proxy.site-profiles.v1`) that replaces the bundled one whole. Validated at startup; an invalid file stops the proxy. See [Site profiles](#site-profiles). |
| `CONTRIBUTION_REVIEW_MODE` | No | `provider-pr` or `ledger` | Native provider PR/MR review or historical ledger review. Defaults to `provider-pr`; an invalid explicit value fails closed to `ledger`. |
| `AI_LEARN_PUBLICATION_MODE` | No | `github`, `stub`, or `disabled` | Reviewed AI Learn publication transport. Defaults to `github`; a missing/unauthorized server credential keeps publication unready and fails closed. `stub` never writes GitHub. |
| `AI_LEARN_PUBLICATION_MAX_BODY_BYTES` | No | each target's (`49152`) | Overrides every publication target's request size limit (4096-60000, below the workflow input ceiling). |
| `AI_LEARN_PUBLICATION_RATE_LIMIT_PER_HOUR` | No | `6` | Publication requests per client per hour, shared by all sites. |

Where each site publishes is not an environment variable: the site profile names a
publication target ([Where AI Learn publications go](#where-ai-learn-publications-go)).
`AI_LEARN_GITHUB_REPOSITORY`, `AI_LEARN_GITHUB_DEFAULT_BRANCH`, `AI_LEARN_GITHUB_WORKFLOW`
and `AI_LEARN_CANONICAL_PREFIX` are removed; if one is still set the proxy refuses to start
with `[AI_LEARN_DESTINATION_ENV_REMOVED]`.

| `HF_TOKEN_TYPE` | Recommended | `fine-grained` / `read` / `write` | Non-secret classification label for `HF_TOKEN`; avoids `unknown` startup diagnostics. |
| `HF_DATASET_TOKEN_TYPE` | Legacy HF persistence | `fine-grained` | Non-secret classification label for the dataset-persistence token. |

The proxy has three built-in browser origins: the two Scikit-plots documentation sites and the
demo site of the Learn template (`scikit-plots/sphinx-ai-learn-template`):

```text
https://scikit-plots.github.io
https://scikit-plots-learn.readthedocs.io
https://sphinx-ai-learn-template.readthedocs.io
```

A clone of the template on its own domain is not covered: it runs its own proxy, or the
operator of a shared proxy adds its origin to `ALLOWED_ORIGINS`.

With the default `ALLOWED_ORIGINS_MODE=additive`, all three remain trusted and any
`ALLOWED_ORIGINS` entries are appended. A downstream/open-source deployment can take complete
control without editing `app.py`:

```text
# Custom/fork deployment: trust only these sites
ALLOWED_ORIGINS=https://docs.example.org,https://learn.example.org
ALLOWED_ORIGINS_MODE=replace
```

To add a site while retaining the two Scikit-plots defaults:

```text
ALLOWED_ORIGINS=https://preview.example.org
ALLOWED_ORIGINS_MODE=additive
```

For local documentation development against the deployed HF Space proxy, prefer the
loopback-only developer setting instead of widening the general site allow-list:

```text
# HF Space -> Settings -> Variables
LOCAL_DEV_ORIGINS=http://127.0.0.1:8000,http://localhost:8000

# Local docs server
python -m http.server 8000 --bind 127.0.0.1 --directory build/html
```

`127.0.0.1` and `localhost` are different browser origins, and the port is part of the origin.
List only the exact forms you actually use. `LOCAL_DEV_ORIGINS` accepts only `localhost` and
numeric loopback addresses (for example `127.0.0.1` or `[::1]`); public hosts, wildcard values,
paths, credentials, query strings, and fragments are ignored. The setting works with both
`ALLOWED_ORIGINS_MODE=additive` and `replace` because it is a separate explicit local-development
opt-in. Remove it when local browser testing is no longer needed.

Never use `ALLOWED_ORIGINS=*` in production. CORS is a browser abuse boundary, not authentication;
server-to-server clients without an `Origin` header still rely on their own token/capability controls.

#### Site profiles

One proxy serves several documentation sites, and each site gets its own capabilities.
`_space/site_profiles.json` (contract `proxy.site-profiles.v1`) maps each site's exact browser
origins to the capabilities it may use. `SITE_PROFILES_FILE` replaces it whole; there is no
merging. The proxy validates the registry at startup and refuses to start when it is invalid.

> Current state: the registry is loaded and checked, and every route has a capability class,
> but requests are not yet gated by it; `ALLOWED_ORIGINS` still decides CORS. Gating per site
> follows in a later change.

A profile picks **features**. Each feature switches on a fixed group of capabilities:

| Feature | Capabilities |
|---|---|
| `assistant` | `chat`, `share`, `contribute` (contributions and answer-feedback review) |
| `learn` | `learn_generation`, `learn_publication` |
| `feedback` | `feedback` (page feedback, `POST /v1/feedback`) |

Every non-empty combination is valid: 3 singles, 3 pairs and the triple. Order does not matter.

```json
{
  "contract": "proxy.site-profiles.v1",
  "defaults": {"chat": {"requests_per_hour": 30}},
  "profiles": [
    {
      "site_id": "docs-feedback-only",
      "origins": ["https://docs.example.org"],
      "features": ["feedback"],
      "capabilities": {"feedback": {"routes": ["docs-example"]}}
    },
    {
      "site_id": "learn-demo",
      "origins": ["https://learn.example.org"],
      "features": ["learn"],
      "note": "Template demo: generation only, nothing is published",
      "capabilities": {"learn_publication": false}
    },
    {
      "site_id": "learn-own-repo",
      "origins": ["https://my-learn.example.org"],
      "features": ["learn"],
      "capabilities": {
        "learn_publication": {
          "target": "github-template-ai",
          "repository": "my-org/my-learn",
          "branch": "main"
        }
      }
    },
    {
      "site_id": "chat-only",
      "origins": ["https://chat.example.org"],
      "capabilities": {"chat": {"requests_per_day": 200}}
    },
    {
      "site_id": "local-docs",
      "origins": ["http://127.0.0.1:8000", "http://localhost:8000"],
      "local_dev": true,
      "features": ["assistant"]
    }
  ]
}
```

Rules:

- `endpoints` (optional) names the site's model endpoints, in order; see
  [Model endpoints](#model-endpoints).
- A capability value is `false` (off), `true` (on, using `defaults`) or a policy object
  (`requests_per_hour`, `requests_per_day`). `learn_publication` needs
  `{"target": "<storage target id>"}` and `feedback` needs
  `{"routes": ["<feedback route id>", ...]}`; they never accept `true`.
- With `features`, `capabilities` may only turn off or tune capabilities of those features.
  Without `features` (a custom profile), exactly the listed capabilities are on.
- `learn_publication` may set `repository` (`owner/name`) and `branch` to publish somewhere
  other than the target's defaults. The target still supplies the workflow file, the
  `learn-ai` path and whether pull requests are drafts, so the repository must have the
  target's layout: a clone of the template uses `github-template-ai`, a clone of
  scikit-plots/learn `github-learn-ai`. The shared publication credential must be able to
  dispatch workflows in that repository; a profile never names a token.
- `note` is free text (1-200 printable ASCII characters) for people reading the file; no
  logic reads it.
- A profile with nothing enabled is refused; leave that site out instead.
- Origins are exact `https` origins (no `*`, path, query or user info; hosts in punycode).
  Loopback `http` origins are allowed only in a `"local_dev": true` profile, which may hold
  nothing else. One origin belongs to one site.
- Feedback route IDs must exist in the feedback route table and serve the same `site_id`;
  publication targets must be `learn-ai-publication` storage targets.
- `self`, `anonymous` and `opaque` are reserved site IDs.

### Model endpoints

Three endpoints are built in and set by environment variables: `backend` (`BACKEND_URL`),
`model-space` (`HF_SPACES_MODEL_URL`) and `huggingface` (`HF_TOKEN`). Declare others once in the
registry's `endpoints` list, then name them in the profiles that use them:

```json
{
  "contract": "proxy.site-profiles.v1",
  "endpoints": [
    {
      "id": "nebius",
      "provider": "nebius",
      "url": "https://api.tokenfactory.nebius.com/v1/chat/completions",
      "token_env": "AI_MODEL_TOKEN_NEBIUS",
      "catalog": "live"
    },
    {
      "id": "local",
      "provider": "self_hosted",
      "url": "http://127.0.0.1:11434/v1/chat/completions",
      "token_env": null,
      "catalog": "static",
      "models": ["qwen3:8b"]
    }
  ],
  "profiles": [
    {
      "site_id": "learn-demo",
      "origins": ["https://learn.example.org"],
      "features": ["learn"],
      "endpoints": ["nebius", "huggingface"],
      "models": {"default": "openai/gpt-oss-20b@nebius"},
      "capabilities": {"learn_publication": false}
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `id` | What profiles name. The built-in ids cannot be redefined |
| `provider` | One of the names listed for `BACKEND_RESOURCE_ADAPTER`; shown to readers |
| `url` | The exact chat route, ending in `/chat/completions`. `https`, or `http` for this machine |
| `token_env` | The secret that holds the key. The name must start with `AI_MODEL_TOKEN_`, so a registry can never send `HF_TOKEN` or the owner token elsewhere. `null` for a server without a key |
| `catalog` | `live`: accept what the provider's `/models` lists now. `static`: accept exactly `models` |
| `models` | Model ids; with `live`, an optional narrowing |
| `label` | Optional: the provider's name for readers |

A profile's own `models` says how the site chooses. All of it is optional:

| Field | Default | Meaning |
|---|---|---|
| `default` | the first model that can answer, in the order of `endpoints` | What a new reader gets: `model`, or `model@endpoint` |
| `fallback` | `true` | Ask the next provider of the same model after a refusal that cost nothing |
| `reader_chooses_provider` | `true` | Show the providers and accept `model@endpoint`. `false`: the order decides alone |

What to change:

| You want | Do this |
|---|---|
| Nebius on the template | Add the Space secret `AI_MODEL_TOKEN_NEBIUS`. Until it exists the log shows `[MODEL_ENDPOINT_NOT_READY]` and the template uses Hugging Face |
| Hugging Face only on learn or the main site | Remove `"nebius"` from that profile's `endpoints` |
| Only one provider for a site | List only that one |
| Both providers, but new readers start with Nebius | `"models": {"default": "openai/gpt-oss-20b@nebius"}` in that profile |
| Never pay a second provider | `"models": {"fallback": false}` |
| One provider for a Space of your own | `BACKEND_URL` is enough; no registry needed |

If a Space set `BACKEND_URL` to give one site another provider, remove `BACKEND_URL`,
`BACKEND_AUTH_TOKEN`, `BACKEND_RESOURCE_ADAPTER` and `BACKEND_MODEL_CATALOG` and use an endpoint:
they no longer affect sites whose profile has `endpoints`.

Endpoints answer chat, and so text, documents and the drafts of every studio. Pictures, audio and
video come from the generators configured for the whole Space (below). Uploaded files travel as
text context through declared endpoints; provider-native file handling stays with the built-in ones.

### Where AI Learn publications go

Each site publishes to its own target, chosen by the server:

| Site (`site_id`) | `learn_publication` | Repository | Pull requests |
|---|---|---|---|
| `scikit-plots` | none: the API documentation has the AI Assistant and feedback, no AI Learn | | |
| `scikit-plots-learn` | `github-learn-ai` | scikit-plots/learn | reviewed, then merged |
| `sphinx-ai-learn-template` | `github-template-ai` | scikit-plots/sphinx-ai-learn-template | drafts, never merged automatically |

- The request's `Origin` selects the site profile; its `learn_publication` names the target.
  One policy per site is built at startup, so a bad override stops startup
  (`[SITE_PROFILES_INVALID]`).
- `GET /v1/learn` answers for the calling site (`learn.publication-capability.v2`):
  `site_id`, `enabled`, `target`, `repository`, `draft_pull_requests`, or `enabled: false`
  with `reason` `site-publication-off` or `site-not-configured`, and no destination.
- `POST /v1/learn` from a site that does not publish, or with no site profile, is refused
  with 403 before the body is read; nothing is dispatched. Receipts name the site, target
  and repository.
- Origin chooses a destination; it is not authentication. A forged Origin can only pick
  among configured targets, and each turns the request into a reviewed pull request.

Check a file before deploying it, from the Space root (the folder holding `_space/`):

```bash
python -m _space._utils._site_profiles validate my_profiles.json
python -m _space._utils._site_profiles explain my_profiles.json https://docs.example.org
python -m _space._utils._site_profiles presets
```

`validate` and `explain` check the file itself; the references to feedback routes, storage
targets and providers are checked when the proxy starts. A relative `SITE_PROFILES_FILE` is read from the
proxy's working directory.

`validate` prints a `fingerprint` (`sha256:...`) of the resolved registry, and the proxy logs
the same value at startup (`[SITE_PROFILES_LOADED]`, counts only, no site names or origins).
Compare the two to confirm which registry a deployment runs. Two files that resolve to the same
policy have the same fingerprint, whatever their key order or origin spelling. Loading a
`local_dev` profile logs `[SITE_PROFILES_LOCAL_DEV]`.

**Feedback in its own repository.** Where page feedback is stored is set by the feedback
route, not the profile: each route in `page_feedback_routes.json` names its `repo` and
`branch`, and a profile only lists route IDs. To keep each site's feedback in a dedicated
repository (for example `scikit-plots/learn-feedback`), give that site's route that `repo`,
make sure the feedback token can write to it, and keep the profile's `routes` entry
unchanged.

**Adding a capability later.** The feature table is part of contract `v1`: a new capability
becomes a new key that profiles opt into, and changing what an existing feature grants needs a
new contract version, so a deployed file never gains a capability it did not ask for.

#### Secrets — private / server-only

| Name | Required? | Purpose |
|---|---:|---|
| `HF_TOKEN` | Path 3 inference | Hugging Face inference credential. Prefer least privilege; it should not also be your broad repository-write token. |
| `AI_RECORD_STORAGE_TOKEN_HF_PRIMARY` | When referenced by `RECORD_STORAGE_TARGETS` | Example HF Primary write credential. The exact name is configurable through each target's `token_env`. |
| `AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR` | When referenced by `RECORD_STORAGE_TARGETS` | Example GitHub Mirror write credential. It may be the one GitHub key of the Space: it also publishes AI Learn and stores page feedback when no key of their own is set. See [one key for every repository](#one-github-key-for-every-repository). |
| `AI_RECORD_STORAGE_TOKEN_*` | Per configured target | Provider-specific HF/GitHub/GitLab/Bitbucket write credential. Only names with this prefix are accepted by storage target configuration. |
| `HF_DATASET_TOKEN` | Legacy HF-only persistence | Preferred legacy dataset token; fine-grained to the target dataset repository. |
| `CONTRIBUTION_REVIEW_TOKEN` | Optional | API-driven review/promotion capability. Not required when maintainers review entirely through provider-native PR/MR UI. |
| `AI_LEARN_GITHUB_TOKEN` | Optional | A key of its own for AI Learn publication, for who wants to separate it. It has precedence over `AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR`, and needs only **Actions: read and write** on every publication repository (scikit-plots/learn and scikit-plots/sphinx-ai-learn-template). |
| `RATE_LIMIT_IDENTITY_SECRET` | Redis rate limiting | HMAC key used to pseudonymize shared rate-limit identities. |
| `CONTRIBUTION_LEDGER_KEY_SECRET` | Redis contribution ledger | HMAC key used to pseudonymize receipt identifiers. |
| `FEEDBACK_REVIEW_LEDGER_KEY_SECRET` | Redis feedback-review ledger | Optional dedicated HMAC key for feedback-review receipt identifiers; inherits the contribution ledger key secret when omitted. |
| Redis URLs containing credentials | When Redis is used | Keep `RATE_LIMIT_REDIS_URL`, `SHARE_STORE_REDIS_URL`, `CONTRIBUTION_LEDGER_REDIS_URL`, and `FEEDBACK_REVIEW_LEDGER_REDIS_URL` private when they contain usernames/passwords/tokens. |

##### One GitHub key for every repository

One fine-grained key in `AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR` can do all the work of
the Space on GitHub. The Scikit-plots Space runs this way. Select **each** repository
when you create the key. Same-organization membership is not sufficient.

| Repository | What the proxy does there | Permissions, read and write |
|---|---|---|
| `scikit-plots/ai-assistant-records` | keeps copies of records, opens reviews | Contents, Pull requests |
| `scikit-plots/learn` | starts the AI Learn publication; proposes page feedback | Actions, Contents, Pull requests |
| `scikit-plots/sphinx-ai-learn-template` | starts the AI Learn publication | Actions |
| `scikit-plots/scikit-plots` | proposes page feedback | Contents, Pull requests |

- GitHub gives a fine-grained key **one** set of permissions for all its repositories. One
  key for the table above therefore has all three permissions on all four repositories,
  and may write to branches of the library itself. Protect `main` there.
- To separate, set `AI_LEARN_GITHUB_TOKEN` (publication) or `FEEDBACK_GITHUB_TOKEN` (page
  feedback) as well. A key of its own is used before the shared one.
- When the shared key expires, all of this stops on the same day. The log names the
  variable: `[LEARN_PUBLICATION_KEY]` at the start says which key publishes and which
  repositories it must reach, `[LEARN_DISPATCH_REFUSED]` says what GitHub refused.

A practical Scikit-plots Space layout is therefore:

```text
# Variables
# RECORD_STORAGE_TARGETS=<provider-neutral records override>  # optional; bundled defaults exist
ALLOWED_MODELS=openai/gpt-oss-20b,Qwen/Qwen2.5-Coder-7B-Instruct,Qwen/Qwen2.5-Coder-32B-Instruct,scikit-plots/gpt-oss-20b,scikit-plots/Qwen2.5-Coder-7B-Instruct,scikit-plots/Qwen2.5-Coder-32B-Instruct
HF_SPACES_MODEL_NAMESPACES=scikit-plots
FEEDBACK_REVIEW_MODE=provider-pr
CONTRIBUTION_REVIEW_MODE=provider-pr
# AI_LEARN_PUBLICATION_MODE=github  # optional: this is already the default
ALLOWED_ORIGINS_MODE=additive
# ALLOWED_ORIGINS may remain empty because both current Scikit-plots sites are built in.

# Legacy-only variable (not needed as the active topology when RECORD_STORAGE_TARGETS is used)
TRAINING_DATASET_REPO=scikit-plots/ai-assistant-contributions

# Secrets
HF_TOKEN=<inference-token>
AI_RECORD_STORAGE_TOKEN_HF_PRIMARY=<repo-scoped-write-token>
AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR=<one key, with every repository of the table selected>
# Optional, for a key of its own:
# AI_LEARN_GITHUB_TOKEN=<learn-workflow-dispatch-token>
```

The proxy never reads provider token values from `RECORD_STORAGE_TARGETS`; it reads only
configured `token_env` name(s) and resolves them in order server-side. Keep token values out of
`conf.py`, generated Sphinx HTML, JavaScript, logs, repository URLs, and commit metadata.

Start with [./_dataset/feedback-review.md](./_dataset/feedback-review.md) for local ratings, generic page feedback, and maintainer feedback review. Continue with [./_dataset/contributions.md](./_dataset/contributions.md) for contribution review and lifecycle behavior. Then use [_dataset/storage.md](./_dataset/storage.md) for exact HF/GitHub/GitLab/Bitbucket storage, Primary+Mirror, migration, testing, and deduplication recipes.

### Tokens

| Variable | Required? | Scope | Description |
|---|---|---|---|
| `HF_TOKEN` | Yes (for Path 3) | Read / inference | Inference-only token forwarded to the HF model backend. Prefer a read-only or fine-grained token that has no dataset-write permission. |
| `HF_TOKEN_TYPE` | No | — | Declares `fine-grained` \| `read` \| `write`. A classic `write` inference token triggers a least-privilege warning. |
| `HF_DATASET_TOKEN` | No | Dataset persistence | **Preferred dataset token.** Use a fine-grained token scoped to write only the target dataset repo. A classic `write` token is also supported, but is broader than necessary. |
| `HF_DATASET_TOKEN_TYPE` | No | — | Declares `fine-grained` \| `read` \| `write`. `read` is rejected for persistence. Fine-grained access is checked against the target dataset when the installed `huggingface_hub` supports `auth_check(..., write=True)`; otherwise the first commit verifies capability. |
| `HF_WRITE_TOKEN` | No | Legacy alias | Backward-compatible alias for `HF_DATASET_TOKEN`. Despite its historical name, it may contain a repo-scoped fine-grained token; it does **not** have to be a classic `write` token. |
| `HF_WRITE_TOKEN_TYPE` | No | Legacy alias | Type declaration for legacy `HF_WRITE_TOKEN`. Prefer `HF_DATASET_TOKEN_TYPE` for new deployments. |

> **Why separate inference and dataset tokens?** Least privilege. `HF_TOKEN` can be
> forwarded to model backends, so it should not be able to modify repositories.
> `HF_DATASET_TOKEN` never leaves the proxy and should be fine-grained to the
> one dataset repo it needs to update.

Dataset-token precedence is:

```text
HF_DATASET_TOKEN        preferred
        ↓
HF_WRITE_TOKEN          legacy alias
        ↓
HF_TOKEN                backward-compatible single-token fallback
```

The `/` status page reports token **type/capability**, never token values:

```json
"tokens": {
  "hf_token_set":          true,
  "hf_token_type":         "fine-grained",
  "hf_dataset_token_set":  true,
  "hf_dataset_token_type": "fine-grained",
  "hf_write_token_set":    false,
  "hf_write_token_type":   "unknown",
  "least_privilege_mode":  true
},
"training": {
  "dataset_repo":     "scikit-plots/ai-assistant-contributions",
  "contribute_ready": true
}
```

The provider-neutral `storage.targets[].token.write_capability` field adds the
important distinction between a token label and what it can actually do:

- `fine-grained` + `verified` — preferred; repo-specific write access verified.
- `fine-grained` + `unverified` — verification unavailable/transient; first real commit proves capability.
- `read` + `denied-read-token` — blocked before any persistence attempt.
- `write` — supported, but shown as broad permission so operators can tighten it.
- `denied` — an explicit 401/403 permission check failed; persistence is not attempted.

`least_privilege_mode: false` means dataset writes are falling back to the
inference token. This remains backward compatible, but is not recommended for
production.

### Routing

| Variable | Required? | Default | Description |
|---|---|---|---|
| `BACKEND_URL` | No | `""` | **Path 1** — The `backend` endpoint: the only provider of every site whose profile has no `endpoints`.  Use for Docker Model Runner, Ollama, or any custom backend. |
| `BACKEND_RESOURCE_ADAPTER` | No | `custom` | Resource provider identity for **Path 1** only: `openai`, `anthropic`, `gemini`, `huggingface`, `nebius`, `self_hosted`, or `custom`. Required for provider-native resource execution and never inferred from the model id. Run 130 enables OpenAI only for the exact official Chat Completions URL with this value `openai`; Run 131 enables Anthropic only for the exact official Messages URL with this value `anthropic`; Run 133 enables Gemini only for the exact `https://generativelanguage.googleapis.com/v1beta/interactions` URL with this value `gemini`. |
| `BACKEND_MODEL_CATALOG` | No | `static` | Where Path 1's accepted models come from. `static`: `ALLOWED_MODELS`. `live`: the backend's own `GET .../v1/models` (derived from a `BACKEND_URL` ending in `/chat/completions`, read with `BACKEND_AUTH_TOKEN`), text models only, at most 256, refreshed every `BACKEND_MODEL_CATALOG_TTL`; an explicit `ALLOWED_MODELS` narrows it. A failed refresh keeps the last good list; before the first success no model is accepted. Any other `BACKEND_URL` refuses `live` at startup. |
| `BACKEND_MODEL_CATALOG_TTL` | No | `600` | Seconds between live model-list refreshes (60 to 86400). |
| `HF_SPACES_MODEL_URL` | No | — | **Path 2** — Custom ZeroGPU Space URL (e.g. `https://scikit-plots-ai-model.hf.space/v1/chat/completions`). Receives requests whose `model` matches `HF_SPACES_MODEL_NAMESPACES`. |
| `HF_SPACES_MODEL_NAMESPACES` | No | `scikit-plots` | Comma-separated model owner prefixes routed to Path 2 (e.g. `scikit-plots,my-org`). |
| `ALLOWED_MODELS` | No | `DEFAULT_MODEL` + bundled provider models | Exact model IDs of the deployment default: of `backend` when `BACKEND_URL` is set, otherwise of `huggingface` and `model-space`. The bundled defaults include the configured `DEFAULT_MODEL` plus `Qwen/Qwen2.5-Coder-7B-Instruct`, `Qwen/Qwen2.5-Coder-32B-Instruct`, and `openai/gpt-oss-20b`; Path-2 namespaces remain an additional explicit admission rule. |
| `HF_BASE` | No | `https://router.huggingface.co` | **Path 3** — HF Inference Providers router origin. Run 135 credential-bearing Chat/VLM execution requires this exact official origin; a custom/path-bearing value falls back to the legacy forwarding path and does not receive the HF resource executor. |
| `HF_RESOURCE_VLM_MODELS` | No | — | Comma-separated **exact** additional HF Chat Completion VLM model IDs allowed to receive raw JPEG/PNG/WebP resources through Run 135. This is an opt-in capability allowlist, not a namespace/pattern match. Provider-qualified reviewed built-ins are recognized from their reviewed base model. |
| `HF_RESOURCE_ASR_MODELS` | No | — | Comma-separated **exact** additional HF Inference ASR model IDs for Run 136. These models receive a separate raw-audio task route; they are not assumed to support Chat Completion. Do not include provider suffixes such as `:fastest` because this executor pins the `hf-inference` task endpoint. |
| `DEFAULT_MODEL` | No | `scikit-plots/Qwen2.5-Coder-7B-Instruct` | Default model of sites that do not list `endpoints` of their own. A site that does starts with its first provider that can answer, or with its `models.default`. |

### Reasoning capabilities

Reasoning controls are **opt-in**. Leave `REASONING_ENABLED=false` (the default)
unless the selected upstream is known to accept the advertised fields. A malformed
mode or budget bound falls back safely and logs only a fixed diagnostic code /
option name — never the supplied value, endpoint, model id, request body, or user
content.

| Variable | Required? | Default | Description |
|---|---|---|---|
| `REASONING_ENABLED` | No | `false` | Advertise optional Effort / Thinking capability through `/health`. When false, the panel leaves provider defaults untouched. |
| `REASONING_EFFORT_PARAM` | No | `reasoning_effort` | Top-level request field used for the Effort value. Set empty to advertise no Effort support. |
| `REASONING_THINKING_PARAM` | No | `""` | Top-level request field used for Thinking. Empty means Thinking is unsupported even when Effort is enabled. |
| `REASONING_THINKING_MODE` | No | `budget` | Payload adapter for the Thinking field: `boolean`, `adaptive`, or `budget`. Configure only a shape the upstream is verified to accept. |
| `REASONING_BUDGET_MIN` | No | `500` | Lower token-budget bound advertised for `budget` mode; clamped to the safe 500–16000 range. |
| `REASONING_BUDGET_MAX` | No | `16000` | Upper token-budget bound advertised for `budget` mode; clamped to the safe 500–16000 range and never below the minimum. |

`boolean` sends the configured Thinking field as `true`; `adaptive` sends
`{"type": "adaptive"}`; `budget` sends
`{"type": "enabled", "budget_tokens": N}`. These are adapter shapes, not
claims that every provider or every model supports them. If an optional reasoning
shape is rejected before output begins, the browser retries once without optional
Effort / Thinking fields and opens a per-model in-memory fallback circuit.

### Record / training data collection

| Variable | Put in | Required? | Description |
|---|---|---:|---|
| `RECORD_STORAGE_TARGETS` | Variable | Optional override | Provider-neutral **record** topology with exactly one Primary and optional Mirrors. When absent (and legacy `TRAINING_DATASET_REPO` is also absent), the records projection of the code-owned `DEFAULT_TARGET_REGISTRY` is used. Contains token environment-variable **names**, never token values. |
| `TRAINING_DATASET_REPO` | Variable | Legacy HF mode only | Backward-compatible HF Dataset repo ID. When `RECORD_STORAGE_TARGETS` is present, the explicit target topology is authoritative; this value may remain for rollback/older discovery consumers. |
| `FEEDBACK_REVIEW_MODE` | Variable | No | `provider-pr` (default) enables explicit one-Q&A maintainer review; `disabled` turns the content-bearing review workflow off. This permission is separate from generic page feedback (`FEEDBACK_STORAGE`) and contribution. |
| `FEEDBACK_REVIEW_TTL_SECONDS` | Variable | No | Feedback-review receipt lifetime; default 7 days, bounded to 1 hour–30 days. |
| `FEEDBACK_REVIEW_LEDGER_BACKEND` | Variable | No | Feedback management-receipt authority: inherits `CONTRIBUTION_LEDGER_BACKEND` unless explicitly set. Supports `memory`, `sqlite`, or `redis`. |
| `FEEDBACK_REVIEW_LEDGER_SQLITE_PATH` | Variable | SQLite only | Restart-durable local feedback-review receipt database path. |
| `FEEDBACK_REVIEW_REQUIRE_DURABLE` | Variable | No | Inherits the contribution durable requirement by default; when true, feedback-review intake fails closed without durable receipt storage. |
| `FEEDBACK_REVIEW_REQUIRE_SHARED` | Variable | No | Inherits the contribution shared requirement by default; use for multi-replica deployments that require one authoritative receipt domain. |
| `CONTRIBUTION_REVIEW_MODE` | Variable | `provider-pr` | `provider-pr` (default) creates a native provider review ref immediately after consent; only merge to the canonical branch makes it eligible. `ledger` keeps the historical local/DB quarantine as an explicit compatibility mode and as the fail-closed target for invalid values. |

> **Default-mode migration:** an existing deployment that intentionally relies on
> the historical local/DB quarantine without a write-ready provider Primary must
> set `CONTRIBUTION_REVIEW_MODE=ledger` explicitly. With the new default,
> `provider-pr` fails closed when it cannot open the provider-native review.
| `CONTRIBUTION_REVIEW_TOKEN` | Secret | Optional | Operator-only token for API-driven merge/promotion. In `provider-pr` mode maintainers may instead merge/close directly in the provider UI. |
| `CONTRIBUTION_LEDGER_BACKEND` | Variable | No | `memory` (default), `sqlite` (local transactional/restart-durable), or `redis` (shared transactional authority across replicas in one Redis consistency domain). Redis persistence durability is deployment-conditional and is not inferred by the proxy. |
| `CONTRIBUTION_LEDGER_SQLITE_PATH` | Variable | When using SQLite | Local SQLite database path. Keep it on deployment-owned persistent storage if restart durability is required. |
| `CONTRIBUTION_REQUIRE_DURABLE` | Variable | No | Default `false`. When `true`, contribution intake fails closed unless the configured receipt ledger reports durable storage. Bundled Redis shared mode deliberately does not self-certify external persistence durability. |
| `CONTRIBUTION_REQUIRE_SHARED` | Variable | No | Default `false`. When `true`, contribution intake fails closed unless the active ledger is a ready shared authoritative backend. Use with `CONTRIBUTION_LEDGER_BACKEND=redis` for horizontal replicas. |
| `CONTRIBUTION_LEDGER_REDIS_URL` | Secret | Redis only | Shared receipt-control Redis URL. Keep separate from public configuration; `rediss://` is mandatory when `REDIS_REQUIRE_TLS=true` or `DEPLOYMENT_PROFILE=strict`; certificate and hostname verification are forced by code. |
| `CONTRIBUTION_LEDGER_KEY_SECRET` | Secret | Redis only | Dedicated >=32-byte HMAC secret used to pseudonymize receipt IDs before they become Redis key material. Do not reuse provider or review tokens. |
| `CONTRIBUTION_OPERATION_LEASE_SECONDS` | Variable | No | Shared lifecycle claim lease, bounded to 30–900 seconds (default 120). Withdrawal claims may be retried toward the monotonic withdrawn state. An expired promotion claim becomes reconciliation-required rather than being automatically reassigned, because external Git/provider writes cannot be fenced by Redis alone. |
| `CONTRIBUTION_LEDGER_MAX_RECEIPTS` | Variable | No | Bounded receipt cardinality for the active ledger; protects memory, SQLite, and Redis control-plane state from unbounded intake. |
| `CONTRIBUTION_LEDGER_TERMINAL_RETENTION_SECONDS` | Variable | No | Default `86400`. Retains deleted/expired/withdrawn lifecycle tombstones for bounded status/history before reclaiming capacity; eligible receipts are not auto-retired. |

Actual provider credentials belong in Space **Secrets** referenced by each target's `token_env`. For example, `AI_RECORD_STORAGE_TOKEN_HF_PRIMARY` and `AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR`.

> **Recommended for the bundled Scikit-plots deployment:** keep the code-owned default record topology and set only its referenced Secrets. Use `RECORD_STORAGE_TARGETS` when you intentionally need a different record Primary/Mirror topology; keep legacy variables only for an existing single-HF-repo deployment or rollback path. Full recipes and security notes are in [_dataset/storage.md](./_dataset/storage.md).

### Timeouts

All values are in seconds.  Non-integer values silently fall back to the default.

| Variable | Default | Applies to | Description |
|---|---|---|---|
| `PROXY_TIMEOUT` | `600` | Path 1 | Read timeout for custom `BACKEND_URL`. Covers local model cold starts. |
| `PATH2_TIMEOUT` | `600` | Path 2 | Read timeout for custom ai-model Space.  CPU 7B inference takes 4–5 min. |
| `PATH3_TIMEOUT` | `120` | Path 3 | Read timeout for HF Serverless API.  GPU inference resolves in 30–90 s. |
| `PROXY_CONNECT_TIMEOUT` | `10` | All | TCP handshake timeout. |
| `PROXY_WRITE_TIMEOUT` | `30` | All | Request body upload timeout. |
| `PROXY_POOL_TIMEOUT` | `10` | All | HTTP connection-pool acquire timeout. |
| `PROXY_PROTOCOL_RETRIES` | `1` | Streaming pre-output only | Retries remote protocol/read failures before any browser-visible output. Bounded to `0..2`. Local protocol errors are never retried. |

### Other

| Variable | Default | Description |
|---|---|---|
| `ALLOWED_ORIGINS` | empty | Comma-separated exact browser origins. In `additive` mode they are appended to the three bundled defaults (`https://scikit-plots.github.io`, `https://scikit-plots-learn.readthedocs.io`, `https://sphinx-ai-learn-template.readthedocs.io`). In `replace` mode they are the complete browser allow-list. Missing `Origin` remains valid for server-to-server clients. `*` is an explicit insecure compatibility escape hatch and is not authentication. |
| `ALLOWED_ORIGINS_MODE` | `additive` | `additive` retains the bundled project origins; `replace` starts from an empty allow-list and trusts only valid entries from `ALLOWED_ORIGINS`. Invalid values fail safely back to `additive`. |
| `LOCAL_DEV_ORIGINS` | empty | Optional exact loopback browser origins for local built-doc testing against this deployed proxy. Only `localhost` and numeric loopback addresses are accepted; the exact port remains part of the origin. Public hosts and `*` are ignored. |
| `DEPLOYMENT_PROFILE` | `compat` | `compat` preserves explicit legacy deployment choices. The hardened Dockerfile sets `strict`, which fails startup as root, rejects wildcard origins and opaque-origin **writes**, and requires verified TLS for all configured Redis authorities. Read-only opaque Share compatibility remains a separate explicit opt-in because local `file://` viewers may need it. |
| `REDIS_REQUIRE_TLS` | `false` (`true` in strict) | Requires `rediss://`; URL query parameters are rejected so callers cannot disable certificate verification through redis-py URL options. |
| `REQUIRE_NON_ROOT` | `false` (`true` in strict) | Fails application startup when the process is UID 0 on POSIX. |
| `SHARE_ALLOW_OPAQUE_ORIGIN` | `false` | **Read-only** Share compatibility for browser `Origin: null`: viewer/read and legacy GET/HEAD only. This is not authentication because sandboxed hostile documents can also serialize to `null`. |
| `SHARE_ALLOW_OPAQUE_ORIGIN_WRITE` | `false` | Additional high-risk opt-in for Share create/update/revoke/status-capability mutations from `Origin: null`. It has no effect unless read compatibility is also enabled, and `DEPLOYMENT_PROFILE=strict` refuses it. |
| `SHARE_PUBLIC_BASE_URL` | empty | Optional explicit public Share base. Production remote values must be HTTPS. On HF Spaces, `SPACE_HOST` is used automatically when this is unset, and an accidental `http://<same SPACE_HOST>` value is upgraded safely. |
| `SHARE_STORE_BACKEND` | `memory` | Global Share lifecycle authority: `memory` (process-local compatibility), `sqlite` (restart-durable local authority), or `redis` (shared atomic authority across replicas). |
| `SHARE_STORE_SQLITE_PATH` | `/tmp/scikitplot-ai-global-share.sqlite3` | SQLite file used only with `SHARE_STORE_BACKEND=sqlite`. Put it on deployment-owned persistent storage when restart durability is required. |
| `SHARE_STORE_REDIS_URL` | empty | Redis connection URL used only with `SHARE_STORE_BACKEND=redis`. Treat the URL as a secret. `DEPLOYMENT_PROFILE=strict` requires `rediss://` with certificate and hostname verification. |
| `PROVIDER_ARTIFACT_OUTPUT_ADAPTERS` | empty | Comma list of production output adapters: `openai`, `compatible`. Anything else stops startup. |
| `PROVIDER_ARTIFACT_IMAGE_URL` | empty | `compatible` only: the full `https://.../images/generations` URL. No credentials, query or fragment; no `localhost` or private/loopback IP unless `PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE`; never a link-local (cloud metadata), multicast or reserved IP. Checked at startup. Never shown in `/health`. |
| `PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE` | `false` | `compatible` only: accept a local or intranet endpoint (`localhost`, loopback, private IPs) and plain `http` to those or to a single-label intranet name such as `http://imagegen:8000/...`. Public hosts still need `https`. |
| `PROVIDER_ARTIFACT_IMAGE_MODEL` | empty | `compatible` only, required: the model id sent upstream. |
| `PROVIDER_ARTIFACT_IMAGE_PROVIDER` | `custom` | `compatible` only: the provider name shown in the catalog and receipts (the generator id is `<provider>/<model>`). |
| `PROVIDER_ARTIFACT_IMAGE_TOKEN` | empty | `compatible` only: server-held bearer token (a Space secret); empty sends no `Authorization` header. |
| `PROVIDER_ARTIFACT_IMAGE_SIZES` | `1024x1024` | `compatible` only: comma list of sizes offered, each one the request contract accepts (`auto`, `1024x1024`, `1536x1024`, `1024x1536`, `2048x2048`, `2048x1152`, `3840x2160`, `2160x3840`); the first is the default. |
| `PROVIDER_ARTIFACT_LIFECYCLE_BACKEND` | `memory` | Provider-generated artifact lifecycle authority: `memory` for single-process compatibility or `redis` for atomic multi-worker/multi-replica authority. |
| `PROVIDER_ARTIFACT_LIFECYCLE_REDIS_URL` | empty | Redis/rediss URL used only with the Redis lifecycle backend. Never surfaced in health/errors. Strict deployment requires verified TLS. |
| `PROVIDER_ARTIFACT_LIFECYCLE_KEY_PREFIX` | `sphinx-ai-assistant` | Bounded Redis namespace. All lifecycle keys use one `{provider-artifact}` cluster hash tag for atomic scripts. |
| `PROVIDER_ARTIFACT_LIFECYCLE_REDIS_TIMEOUT_SECONDS` | `2` | Redis lifecycle operation timeout, clamped to 0.25–10 seconds. |
| `PROVIDER_ARTIFACT_LIFECYCLE_REDIS_TOPOLOGY` | `standalone` | `standalone` uses redis-py `Redis`; `cluster` uses `RedisCluster`, requires database `0`, and keeps every lifecycle Lua key in one `{provider-artifact}` hash slot. |
| `PROVIDER_ARTIFACT_LIFECYCLE_REQUIRE_SHARED` | `false` | When true, provider artifact output and provider-artifact ZIP provenance fail closed unless a shared authoritative lifecycle backend is ready. |
| `SHARE_STORE_KEY_PREFIX` | `sphinx-ai-assistant` | Non-secret Redis namespace prefix. Public Share locators are SHA-256 pseudonymized before becoming Redis/SQLite keys. |
| `SHARE_STORE_REDIS_TIMEOUT_SECONDS` | `2` | Redis Share-store timeout, clamped to `0.25..10` seconds. |
| `SHARE_REDIS_DURABILITY_CONFIRMED` | `false` | Operator assertion that the selected Redis service has the persistence/durability contract required for Global Share lifecycle. Shared coordination alone does not make this true. |
| `SHARE_REQUIRE_DURABLE` | `false` | When true, Global Share writes fail closed unless the active store reports durable lifecycle storage. |
| `SHARE_REQUIRE_SHARED` | `false` | When true, Global Share writes fail closed unless the active store is shared and authoritative. Use for horizontally scaled replicas. |
| `MAX_BODY_BYTES` | `10485760` | Maximum accepted chat request body size. Enforced while streaming and hard-clamped to 16 MiB. |
| `MAX_UPSTREAM_RESPONSE_BYTES` | `8388608` | Maximum decoded upstream response body accepted by the proxy. Enforced while streaming before whole-body buffering and hard-clamped to 32 MiB. Oversize or malformed declared lengths fail closed. |
| `CHAT_RATE_LIMIT_PER_HOUR` | `30` | Chat requests per resolved client identity. Enforced by the selected local or Redis backend. |
| `PAID_REQUESTS_PER_DAY` | `0` (no cap) | Spend guard: one deployment-wide cap on requests that reach a real chat, document, image, audio or video backend, per fixed 24-hour window, across **all** callers (rotating addresses does not split it). Stub and diagnostic generators never count. Uses the Redis limiter when configured. `/health` shows it under `capabilities.spend_guard`. |
| `OWN_KEY_ENABLED` | `true` | Readers may use a known provider with their own key, see [A reader's own key](#a-readers-own-key). `false` refuses such requests. |
| `PAID_REQUESTS_REQUIRE_ORIGIN` | `true` | Spend guard: refuse those billed requests when they carry no browser `Origin` (curl, scripts, other servers); `false` allows them. Foreign browser origins are already refused by `ALLOWED_ORIGINS`. A header can be forged, so this filters casual reuse; the window and the cap are the hard bounds. |
| `PAID_ACCESS_MODE` | `window` | `window`: billed backends are in **standby** (refused before anything is forwarded; stub models keep working) until the owner opens a window. `open`: always reachable (the cap still applies). An unknown value means `window`. |
| `PROXY_ADMIN_TOKEN` | empty | **Secret**, at least 32 characters with at least 12 distinct ones (generate one: `python -c "import secrets; print(secrets.token_urlsafe(32))"`), for the owner routes `GET/POST /admin/paid-access`. Kept only as a SHA-256 digest, compared in constant time, never logged. Without it a `window` deployment cannot be opened: it stays in standby. |
| `PROXY_ADMIN_RATE_LIMIT_PER_HOUR` | `120` | Owner-route requests per client address and hour (10..3600), enough for a page that polls every minute. |
| `STANDBY_MAX_REQUEST_BYTES` | `1048576` (1 MiB) | While real models are paused, the largest chat request (JSON or multipart, every upload limit too) the proxy reads before refusing with 413. Only stub models can answer then, so a large upload would cost the Space for nothing. 64 KiB..1 GiB; the normal limits apply once a window opens. |
| `PAID_ACCESS_MAX_MINUTES` | `240` | Longest window the owner may open (1..1440). |
| `PAID_ACCESS_IDLE_MINUTES` | `0` (off) | Close an open window after this many minutes without a billed request. |
| `SHARE_RATE_LIMIT_PER_HOUR` | `10` | Global Share creates/updates per resolved client identity. Enforced by the selected backend. |
| `FEEDBACK_REVIEW_RATE_LIMIT_PER_HOUR` | `20` | New content-bearing maintainer-feedback reviews per resolved client identity. Separate from generic page feedback. |
| `FEEDBACK_REVIEW_UPDATE_RATE_LIMIT_PER_HOUR` | `40` | Changes of a feedback review that is open, per resolved client identity. |
| `CONTRIBUTION_RATE_LIMIT_PER_HOUR` | `5` | New contributions per resolved client identity. |
| `CONTRIBUTION_UPDATE_RATE_LIMIT_PER_HOUR` | `20` | Changes of a contribution that is pending, per resolved client identity. |
| `REVIEW_MAX_REVISIONS` | `20` | Revisions that one contribution or one feedback review can have, the first one included; clamped to 1–1000. Withdrawing always works. |
| `DOCUMENT_GENERATION_RATE_LIMIT_PER_HOUR` | `20` | Document generation requests per resolved client identity; clamped to 1–240. |
| `RATE_LIMIT_BACKEND` | `local` | `local` keeps the bounded per-process abuse gate; `redis` uses one shared atomic fixed-window consistency domain across replicas. |
| `RATE_LIMIT_REDIS_URL` | empty | Redis connection URL used only with `RATE_LIMIT_BACKEND=redis`. Treat it as a secret. `DEPLOYMENT_PROFILE=strict` requires `rediss://` with certificate and hostname verification. |
| `RATE_LIMIT_IDENTITY_SECRET` | empty | Server-only HMAC-SHA256 key, at least 32 UTF-8 bytes. Required by Redis mode so raw client identities are not externalized in rate-limit keys. |
| `RATE_LIMIT_KEY_PREFIX` | `sphinx-ai-assistant` | Non-secret namespace prefix for shared Redis rate-limit keys. |
| `RATE_LIMIT_REDIS_TIMEOUT_SECONDS` | `2` | Redis operation timeout, clamped to `0.25..10` seconds. |
| `RATE_LIMIT_REQUIRE_SHARED` | `false` | When `true`, local limiting is rejected and unavailable/misconfigured Redis fails closed with HTTP 503 rather than silently splitting quota across replicas. |
| `RATE_LIMIT_MAX_IDENTITIES` | `10000` | Hard bound for each local in-memory identity table only (clamped to `128..50000`). New identities fail closed when the table is full. |
| `TRUST_X_FORWARDED_FOR` | `false` | Use leftmost `X-Forwarded-For` only behind a known ingress that overwrites it. Default identity is the direct peer address. |
| `STUB_ENABLED` | `true` | Enable the deterministic `stub/*` diagnostic responder (`echo`, `mirror`, `error`, `hostile`, `qa`, `slow`). Put this non-sensitive boolean in a Space **Variable** only when overriding the default. Set `false` to remove the diagnostic namespace; disabled stub requests fail closed locally with HTTP 503. |

For a horizontally scaled HF deployment that requires one quota across replicas, set `RATE_LIMIT_BACKEND=redis`, provide `RATE_LIMIT_REDIS_URL` and a dedicated `RATE_LIMIT_IDENTITY_SECRET`, and set `RATE_LIMIT_REQUIRE_SHARED=true`. The Redis backend uses one atomic Lua fixed-window operation; if that configured shared backend is unavailable, requests fail closed instead of falling back to independent process-local counters. This guarantee is scoped to a single Redis consistency domain; it is an abuse-control quota, not billing-grade accounting across unrelated/Active-Active stores.

Do not reuse API/provider tokens as `RATE_LIMIT_IDENTITY_SECRET`. The HMAC key exists only to pseudonymize rate-limit identities before shared storage. Health/discovery responses report the selected backend and readiness, never the Redis URL or HMAC secret.

---

## Protecting a public Space (cost and abuse)

### Owner control in five steps (first-time Space owners)

If the status page says **"Owner control is not configured"**, the Space has no owner token yet:
the owner routes (`/admin/*`) answer 404 and real (billed) models stay in standby. That is the
safe default. To control it yourself:

1. **Make a token** on your own computer: at least 32 characters with at least 12 different ones.

   ```sh
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

   From a scikit-plots checkout, `python maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_maintenance/tools/space_owner.py new`
   does the same and checks the token against the proxy's own rule.
2. **Add it to the Space** as a *secret*: open the Space > **Settings** > **Variables and
   secrets** > **New secret**. Name: `PROXY_ADMIN_TOKEN`. Value: the token, with no quotes, spaces
   or newline. Use a *secret*, never a *variable*: variables are public.
3. **Restart the Space** (Settings > **Restart**) and wait until it shows **Running**. A running
   Space reads secrets only when it starts.
4. **Check it.** Put the token in your shell. Never type it on the command line itself, where it
   would be saved in your history.

   ```sh
   read -rs PROXY_ADMIN_TOKEN && export PROXY_ADMIN_TOKEN   # paste, then Enter
   curl -i https://<owner>-<space>.hf.space/admin/paid-access          # expect 401
   curl https://<owner>-<space>.hf.space/admin/paid-access \
     -H "Authorization: Bearer $PROXY_ADMIN_TOKEN"                    # expect the JSON status
   ```

   PowerShell: `$env:PROXY_ADMIN_TOKEN = Read-Host -MaskInput`, then the same `curl.exe` commands
   with `$env:PROXY_ADMIN_TOKEN`.

   Or, from a scikit-plots checkout: `python .../_maintenance/tools/space_owner.py check --space <owner>/<space>`.
   It walks the same steps and says what to fix at the first one that fails.
5. **Keep the token** in a password manager. Never put it in a chat, an issue, a commit or a
   docs `conf.py`. Lost it? Make a new one, replace the secret, and restart.

| You see | It means | Do |
|---|---|---|
| `curl -i .../admin/paid-access` → **404** | no `PROXY_ADMIN_TOKEN` reached the running Space | add it as a *secret* (step 2) and restart (step 3) |
| → **401** with your token | the Space holds a different token, or a pasted space or newline | paste it again, restart |
| → **429** | too many owner requests, or locked after repeated failures | restart the Space from its settings, then check once |
| no answer, or **503** | the Space is asleep or still building | open it in a browser, wait for **Running** |
| startup log `PROXY_ADMIN_TOKEN_TOO_SHORT` or `_TOO_SIMPLE` | the token is ignored: under 32 characters, or under 12 different ones | make a new one (step 1) |

Each wrong token counts toward the lock, so check once, fix, then check again. With the token
working, open or close billed access from the status page (**Owner**) or with the commands in
[Opening and closing billed access](#opening-and-closing-billed-access).

### A reader's own key

A reader with an account at a provider can use it here instead of the site's models. The
question then costs the site nothing, so it also works in standby.

| Header | Holds |
|---|---|
| `X-Model-Provider` | one of the ids under `capabilities.own_key.providers` in `/health` |
| `X-Model-Key` | the reader's key |

`POST /v1/chat/completions` with both headers asks that provider for the `model` of the request.
`GET /v1/own-key/models` lists the models the key may use.
`POST /v1/own-key/image` makes one image:

```bash
curl -X POST https://<space>.hf.space/v1/own-key/image \
  -H "Origin: https://<your docs site>" -H "Content-Type: application/json" \
  -H "X-Model-Provider: gemini" -H "X-Model-Key: $MY_KEY" \
  -d '{"model": "gemini-3.1-flash-image", "prompt": "A red fox in the snow"}' -o fox
```

The answer is the image (PNG, JPEG or WebP), or JSON with `code` and `message`. `"image":
"data:image/png;base64,..."` in the body is an image to change. Gemini, OpenAI and OpenRouter
make images; `"answers"` of each provider in `/health` says so. `GET
/v1/own-key/models?answers=image` lists likely image models first.

`POST /v1/own-key/speech` says one text, with the same headers:

```bash
  -d '{"model": "gemini-3.8-flash-tts", "text": "Hello there.", "voice": "Kore"}' -o hello.wav
```

The answer is WAV (Gemini) or MP3 (OpenRouter). `voice` is optional. `GET
/v1/own-key/models?answers=speech` also has `voices`: names by model, `*` for every model. A text
has at most 4,000 letters, some five minutes; a Chinese, Japanese or Korean character counts as
three. OpenAI is left out because it switches its speech interface off on 6 January 2027.

`POST /v1/own-key/video` starts one video, with the body that an image has, and answers with
`{"job": "<name>"}`. With the same two headers,

- `GET /v1/own-key/video/<name>` answers 202 while it is made, and then with the MP4 or WebM;
- `DELETE /v1/own-key/video/<name>` stops it and has it deleted at the provider. `{"removed": false}`:
  this provider cannot do that (OpenRouter).

The proxy keeps nothing about a job. Asking for it has a limit of its own, 600 an hour for each
address. Gemini (Omni) and OpenRouter make videos; OpenAI ended its video interface in September 2026.
Google can run a job only if it stores the request, so the panel deletes it when it has the video.

- **Google gives keys without billing no images, speech or video.** The proxy says so
  (`OWN_KEY_NO_MEDIA_QUOTA`) instead of "try again".
- Google keeps requests by default; the proxy asks it not to.
- A failed file is not asked for twice, because the provider may have billed it.

- The key is used for the one request it came with. It is not stored, logged or returned.
- It goes to the provider it was sent for and nowhere else. The providers are a fixed table in
  `_space/_utils/_own_key.py`; an address from the browser is never used.
- The rules for `Origin` and the hourly limit per address apply. The daily budget does not.
- The answer limit is at least 8,000 tokens, because reasoning counts towards it.
- A refusal of one reader's key is never remembered for the others.

A new provider with an OpenAI-compatible chat address is one entry in that table.

In the panel this is **Model Configuration > Use your own API key**. It appears when `/health`
offers it, so nothing has to be set in `conf.py`. The panel

- keeps the key in memory. A reload forgets it, unless the reader ticks "Keep it until this tab
  closes" (`sessionStorage`, which other pages of the same site in that tab can read);
- sends it only to the proxy it was typed for, over HTTPS, and follows no redirect with it;
- saves the added model with the provider's name and without the key.

**Images and speech.** The form asks "It answers with" when the provider can make more than text.
A model for images gets the reader's description only, never the page. **Use this image** sends
that image along with the next description, to change it or to begin a video with it. A model for speech gets the text only and says it word
for word. Unless chats are kept "nowhere", these files are kept in the browser (IndexedDB) so that
the next page still has them: as long as their chat when it is kept on the device, else until the
assistant is opened more than a day later. Who deletes a chat deletes its files. Exports and shared
links hold the text, not the file.

**Videos.** A video is a job at the provider. Its message appears at once and is filled when the video
is done; until then the reader can go on, reload or change the page. The panel asks every 10 to 60
seconds, also on a page where it is not open, and stops after an hour until the reader presses
**Check again**. It never starts a video twice. If the page has lost the key, it asks for it. A new
chat does not stop a video: it comes into the chat that asked for it. **Stop**, or deleting the chat,
ends the job where the provider can do that (Google).

Files as a source still need a model of the site.

### What protects the bill

This proxy's source is public, so assume every limit and default is known to
anyone looking for a free model. What bounds your bill is configuration, not
secrecy:

| Threat | Setting |
|---|---|
| Another site's pages call your Space | `ALLOWED_ORIGINS` (additive by default; the built-in origins are the project's own sites). A browser on any other origin is refused before any work. |
| A script or server calls it directly (no `Origin`) | `PAID_REQUESTS_REQUIRE_ORIGIN=true` (the default) |
| Anyone, any time you are not using the site | `PAID_ACCESS_MODE=window` (the default) + `PROXY_ADMIN_TOKEN`: standby until you open a window |
| Guessing the owner token | A random token of 32+ characters (about 190 bits from `token_urlsafe(32)`), 120 requests per address and hour, and a lock after 50 failures in an hour from all addresses together |
| Many addresses, forged headers, a bot farm | `PAID_REQUESTS_PER_DAY=<n>`: one counter for the whole deployment |
| Expensive models | `ALLOWED_MODELS=<cheap ids>` (with `BACKEND_MODEL_CATALOG=live`, restricts the live list) |
| A local site at `localhost` using production | Leave `LOCAL_DEV_ORIGINS` **empty** on production; use a separate test Space or a local proxy for development |
| Spoofed `X-Forwarded-For` to dodge per-IP limits | Keep `TRUST_X_FORWARDED_FOR=false` unless your ingress overwrites the header |

A refused billed request answers 403 (no `Origin`) or 429 (daily cap used up)
and never reaches the provider. `/health`, `/` and the `stub/...` models stay
open, so the sites keep a working test path and you can still diagnose the
deployment. Set a spending limit at the provider too: it is the last line.

### The status page and owner controls

Open the Space (or `https://<space>.hf.space/` in a browser): instead of raw
JSON you get a page with each studio's state and whether real models are
paused. Programs are unaffected: the studios and the panel send
`Accept: application/json`, and `/health` or `/?format=json` always return
JSON.

Under **Owner**, paste `PROXY_ADMIN_TOKEN` and sign in. The token stays in
the page's memory only (reloading forgets it) and is sent only to this
Space. You can then:

- open real models for 15, 30, 45 or 60 minutes, or close them now;
- read the **settings report**, sorted by risk: red *Critical* (for example
  `LOCAL_DEV_ORIGINS` on a public deployment, or `PAID_ACCESS_MODE=open`
  with no daily cap), orange *Check*, yellow *Note*, blue *Info*, green
  *Safe*. The short view shows what needs attention; tick *show all
  settings* for every row. Values are counts and modes, never secrets or
  addresses;
- see usage counts per operation and the recent events.

The settings report is owner-only (`GET /admin/settings-report`): a public
list of weak settings would be a map for an attacker. The page loads nothing
from elsewhere and runs under a strict Content-Security-Policy with a new
nonce per response.

### Opening and closing billed access

```bash
# open for 30 minutes (0 closes it at once); the reply shows the remaining time
curl -X POST https://<space>.hf.space/admin/paid-access \
  -H "Authorization: Bearer $PROXY_ADMIN_TOKEN" -H "Content-Type: application/json" \
  -d '{"minutes": 30}'
# state, remaining time, per-operation counts (chat.admitted, image.refused, ...)
# and the last 200 events, newest first; no client addresses
curl https://<space>.hf.space/admin/paid-access -H "Authorization: Bearer $PROXY_ADMIN_TOKEN"
```

The window lives in the process: a restart returns to standby, the safe
direction. A restart also clears a failure lock: if someone keeps owner
control locked by sending wrong tokens, restart the Space from its
**Settings** (which only you can reach), or set `PAID_ACCESS_MODE=open` there
for a while. Window deadlines use the monotonic clock, so a system clock
change neither extends nor cuts a window. Public `/health` shows only `capabilities.spend_guard.access`
(`mode` and `state`), so a site can tell readers that real models are paused.

Three environments, so development never costs money:

- **Local**: run the proxy on `127.0.0.1` with stub models, or point
  `BACKEND_URL` at a model server on the same machine; `LOCAL_DEV_ORIGINS`
  allows the local site.
- **Test Space**: a separate Space with stub or free backends; loopback
  origins allowed there, never on production.
- **Production**: only the project's origins, `ALLOWED_MODELS`,
  `PAID_REQUESTS_PER_DAY`, the default `PAID_ACCESS_MODE=window` with a
  `PROXY_ADMIN_TOKEN` secret, the default `PAID_REQUESTS_REQUIRE_ORIGIN=true`,
  no `LOCAL_DEV_ORIGINS`.

## Token setup guide

### Create tokens on HuggingFace

Go to **https://huggingface.co/settings/tokens** → **New token** → choose
**Fine-grained** (recommended over classic tokens).

#### Read token → `HF_TOKEN`

```
Type:        Fine-grained
Name:        sphinx-ai-proxy-read   (any descriptive name)
Permissions: ✅ Make calls to the serverless Inference API
             ✅ Read access to contents of all repos under your namespace
             ❌ No write permissions of any kind
```

#### Dataset token → `HF_DATASET_TOKEN`

```
Type:        Fine-grained
Name:        sphinx-ai-proxy-dataset-write  (any descriptive name)
Permissions: ✅ Write access — scoped to ONE repo only:
                scikit-plots/ai-assistant-contributions
             ❌ No Inference API access
             ❌ No write access to any other repo
```

Scoping the write token to a single repo means a leaked token can only append
JSONL files to your training dataset — it cannot modify model weights, code, or
any other repository.

#### Classic tokens (legacy, if fine-grained are unavailable)

```
read  role  →  HF_TOKEN         (inference only; set in Space secrets)
write role  →  HF_DATASET_TOKEN (dataset persistence; broader than fine-grained)
```

### Declare token types in Space secrets

After creating the tokens, set the corresponding type variables so the proxy
can validate least-privilege at startup without network calls:

```
# Fine-grained tokens (recommended):
HF_TOKEN_TYPE         = fine-grained
HF_DATASET_TOKEN_TYPE = fine-grained

# Classic read/write tokens (legacy):
HF_TOKEN_TYPE         = read
HF_DATASET_TOKEN_TYPE = write
```

If you omit these variables the proxy applies a length-based heuristic
(tokens ≥ 52 chars → `fine-grained`; shorter → `unknown`).  The startup log
and status page will show `"unknown"` for the type, which suppresses
least-privilege warnings — always set explicit types in production.

---

## Record storage targets (primary + mirrors)

The proxy can persist the same canonical feedback/contribution record to more
than one repository provider.  The browser never receives write credentials;
all tokens remain server-side.

The code-owned `DEFAULT_TARGET_REGISTRY` is the bundled source of truth for
provider destinations. It contains four authority-scoped entries: the HF record
Primary, the GitHub record Mirror, and one AI Learn publication target per
destination (`github-learn-ai`, `github-template-ai`). The records authority has
exactly one `primary`; each publication target is the destination of the sites
whose profile names it.

`DEFAULT_RECORD_STORAGE_TARGETS` is derived from that registry and contains only
the `authority: "records"` projection. That is what `StorageCoordinator` receives.
If the operator supplies `RECORD_STORAGE_TARGETS`, the explicit value overrides
the bundled record projection and retains the existing schema: exactly one
`primary` plus zero or more `mirror` targets (maximum 8). Supported record
providers are `huggingface`, `github`, `gitlab`, and `bitbucket`.

The bundled registry is equivalent to the following code-owned shape (shown
here for review; operators normally do not need to set it):

```json
[
  {
    "id": "hf-primary",
    "label": "Hugging Face Dataset",
    "authority": "records",
    "provider": "huggingface",
    "role": "primary",
    "repo": "scikit-plots/ai-assistant-contributions",
    "branch": "main",
    "paths": {"feedback": "feedback", "contributions": "contributions"},
    "token_env": "AI_RECORD_STORAGE_TOKEN_HF_PRIMARY",
    "token_type": "fine-grained",
    "expose_links": true
  },
  {
    "id": "github-mirror",
    "label": "GitHub Mirror",
    "authority": "records",
    "provider": "github",
    "role": "mirror",
    "repo": "scikit-plots/ai-assistant-records",
    "branch": "main",
    "paths": {"feedback": "feedback", "contributions": "contributions"},
    "token_env": "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR",
    "expose_links": true
  },
  {
    "id": "github-learn-ai",
    "label": "GitHub Learn AI",
    "authority": "learn-ai-publication",
    "provider": "github",
    "role": "primary",
    "repo": "scikit-plots/learn",
    "branch": "main",
    "workflow": "ai-learn-publish.yml",
    "paths": {"root": "docs/source", "prefix": "docs/source/learn-ai"},
    "max_body_bytes": 49152,
    "draft_pull_requests": false,
    "token_env": [
      "AI_LEARN_GITHUB_TOKEN",
      "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR"
    ],
    "expose_links": true
  },
  {
    "id": "github-template-ai",
    "label": "GitHub AI Learn template",
    "authority": "learn-ai-publication",
    "provider": "github",
    "role": "primary",
    "repo": "scikit-plots/sphinx-ai-learn-template",
    "branch": "main",
    "workflow": "ai-learn-publish.yml",
    "paths": {"root": "docs", "prefix": "docs/learn-ai"},
    "max_body_bytes": 49152,
    "draft_pull_requests": true,
    "token_env": [
      "AI_LEARN_GITHUB_TOKEN",
      "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR"
    ],
    "expose_links": true
  }
]
```

The derived record-storage projection is:

```json
[
  {
    "id": "hf-primary",
    "label": "Hugging Face Dataset",
    "provider": "huggingface",
    "role": "primary",
    "repo": "scikit-plots/ai-assistant-contributions",
    "branch": "main",
    "paths": {
      "feedback": "feedback",
      "contributions": "contributions"
    },
    "token_env": "AI_RECORD_STORAGE_TOKEN_HF_PRIMARY",
    "token_type": "fine-grained"
  },
  {
    "id": "github-mirror",
    "label": "GitHub Mirror",
    "provider": "github",
    "role": "mirror",
    "repo": "scikit-plots/ai-assistant-records",
    "branch": "main",
    "token_env": "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR"
  }
]
```

Set the referenced tokens as independent secrets, for example:

```text
AI_RECORD_STORAGE_TOKEN_HF_PRIMARY=hf_...
AI_RECORD_STORAGE_TOKEN_HF_PRIMARY_TYPE=fine-grained
AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR=<github-repo-token>
```

`token_env` accepts either one `AI_RECORD_STORAGE_TOKEN_*` name or a bounded
ordered array of those names. The first non-empty server-side Secret wins; this
lets operators rotate or migrate credential names without duplicating target
definitions. Every candidate is validated against the same storage-only prefix,
so record storage still cannot borrow unrelated process secrets. For example:

```json
"token_env": [
  "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR",
  "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR_LEGACY"
]
```

Do not place `AI_LEARN_GITHUB_TOKEN` in an operator-supplied
`RECORD_STORAGE_TARGETS` entry. AI Learn publication is a separate authority.
Its targets live in the code-owned `DEFAULT_TARGET_REGISTRY`, where every
`token_env` is the same fixed ordered list `AI_LEARN_GITHUB_TOKEN` then
`AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR`. The publication projection is never
passed to `StorageCoordinator`, so feedback/contribution writes cannot reach a
publication repository through the record-storage loop.

Use **private repositories** for feedback/contribution records unless you have an
explicit public-data policy. Set `"expose_links": false` on a target when its
repository identity should not be published in `GET /`; the manifest will still
report provider/role/health but omits the repo identifier and browser links.

### Hugging Face token capability

Hugging Face has three User Access Token roles:

| Type | Dataset persistence | Guidance |
|---|---|---|
| `fine-grained` | **Allowed when the token has write access to the target dataset repo** | Recommended for production; scope it only to the dataset that receives records. |
| `read` | **Blocked** | Cannot create/push dataset files. |
| `write` | **Allowed** | Works, but grants broader repository write permission than a repo-scoped fine-grained token. |

The proxy therefore does **not** require the token label `write`.  A
`fine-grained` token is preferred.  On versions of `huggingface_hub` exposing
`auth_check(..., write=True)`, startup verifies repo-specific write capability
without mutating the repo.  On older compatible versions the capability is
reported as `unverified` and the first successful commit promotes it to
`verified`.  A declared `read` token is rejected before any commit attempt.

### Persistence semantics

One canonical JSONL payload and record ID are created per accepted write.  The
primary target is written first.  Only primary success defines acceptance;
mirrors are replication and may degrade independently.  Records use the same
logical path on every provider:

```text
feedback/YYYY/MM/DD/fb_<content-hash>.jsonl
contributions/YYYY/MM/DD/ct_<content-hash>.jsonl
```

This makes retries idempotent and gives later reconciliation a stable key.
Provider writes are serialized per target, bounded to two attempts, and protected
by a small circuit breaker after repeated failures.  Server-owned tasks are
shielded from browser disconnects/broken pipes once persistence has started.

Public discovery (`GET /`) exposes only sanitized metadata under `storage`:
provider, role, repo, branch, record paths, status, public links, and token
**type/capability**.  It never returns token values or Authorization headers.

### Backward compatibility

Precedence is intentionally migration-safe:

1. explicit `RECORD_STORAGE_TARGETS` / `DATASET_TARGETS_JSON`;
2. legacy `TRAINING_DATASET_REPO`, synthesized as one Hugging Face Primary;
3. otherwise the bundled `DEFAULT_RECORD_STORAGE_TARGETS` projection.

Legacy synthesis still uses:

```text
TRAINING_DATASET_REPO
HF_DATASET_TOKEN (preferred) or HF_WRITE_TOKEN (legacy alias) or HF_TOKEN (fallback)
HF_DATASET_TOKEN_TYPE / HF_WRITE_TOKEN_TYPE / HF_TOKEN_TYPE
```

Existing deployments that already set `TRAINING_DATASET_REPO` therefore keep
their historical single-HF behavior without migration. New bundled deployments
can omit both topology variables and use the code-owned HF Primary + GitHub
Mirror defaults.

Provider credential minimums for mirror targets:

| Provider | Minimum write capability |
|---|---|
| Hugging Face | Fine-grained token with write access to the specific dataset repo (preferred), or classic `write` |
| GitHub | Fine-grained token / GitHub App token with repository **Contents: write**; `provider-pr` additionally needs **Pull requests: write** |
| GitLab | Token with `api` scope and write access to the target project (branch + merge-request creation/merge) |
| Bitbucket Cloud | Repository/project/workspace access token with repository write permission plus pull-request write permission (`repository:write` + `pullrequest:write`, or corresponding API-token scopes) |


## Dataset / record-storage setup

The proxy supports a legacy single-Hugging-Face dataset and provider-neutral storage with Hugging Face, GitHub, GitLab, and Bitbucket targets. New multi-store deployments should use `RECORD_STORAGE_TARGETS`; the browser still sends one `/v1/feedback` or `/v1/contribute` request and `app.py` performs Primary → Mirror persistence server-side.

For a complete setup and operations walkthrough, use:

**[_dataset/storage.md](./_dataset/storage.md)**

It includes:

- Space **Secret vs Variable** classification;
- HF Fine-grained / Read / Write capability rules;
- HF-only, GitHub-only, HF→GitHub and GitHub→HF examples;
- exact live-write and mirror-failure tests;
- folder/path tuning and sanitized diagnostics;
- `python -m _dataset.deduplicate` legacy and provider-neutral commands;
- mirror-aware audit/recovery and conflict handling;
- migration/rollback checklists and official provider references.

Minimal legacy HF example:

```text
# Variable
TRAINING_DATASET_REPO=scikit-plots/ai-assistant-contributions
HF_DATASET_TOKEN_TYPE=fine-grained

# Secret
HF_DATASET_TOKEN=hf_<repo-scoped-token>
```

Recommended HF Primary + GitHub Mirror example uses two provider Secrets plus one `RECORD_STORAGE_TARGETS` Variable; see Recipe D in the guide rather than duplicating the topology here.

## Quick deployment recipes

**Maintainers of `scikit-plots/ai`:** the Space is deployed from
[scikit-plots](https://github.com/scikit-plots/scikit-plots) by the workflow **CD 📚 Docs stack**
(`deploy`), which first checks that [learn](https://github.com/scikit-plots/learn) and
[sphinx-ai-learn-template](https://github.com/scikit-plots/sphinx-ai-learn-template) run the
same extensions. The update-day steps, setup and troubleshooting are in
[`maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/README.md`](https://github.com/scikit-plots/scikit-plots/blob/main/maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/README.md#the-docs-stack-update-deploy-track).
The recipes below are for your own Space.

### Path 3 — HF Serverless API (simplest, standard provider models)

Use this for models registered with a HuggingFace Inference Provider
(Qwen/\*, mistralai/\*, etc.).

```
# Secret:
HF_TOKEN      = hf_<your-read-token>
# Variables:
DEFAULT_MODEL = Qwen/Qwen2.5-Coder-32B-Instruct
PATH3_TIMEOUT = 120
```

### Path 2 — Custom ZeroGPU Space (mirror repos, free GPU)

Use this for `scikit-plots/*` mirror repos that are not registered with any
Inference Provider.  See [Why mirror repos fail](#why-mirror-repos-fail)
below.

```
# Variables:
HF_SPACES_MODEL_URL        = https://scikit-plots-ai-model.hf.space/v1/chat/completions
HF_SPACES_MODEL_NAMESPACES = scikit-plots
PATH2_TIMEOUT              = 600   ← CPU cold start takes 4–5 minutes
# Path 2 preserves scikitplot-chat-v1 to the model Space; the model service
# independently constructs the same server-owned system policy.
DEFAULT_MODEL              = scikit-plots/Qwen2.5-Coder-7B-Instruct
```

### Path 1 — Local / custom backend (Docker Model Runner, Ollama)

Set in your shell or CI environment — do **not** put a localhost URL in Space
secrets (the Space container cannot reach your local machine).

```bash
export BACKEND_URL=http://localhost:12434/engines/llama.cpp/v1/chat/completions
# Optional dedicated credential for that exact backend only:
export BACKEND_AUTH_TOKEN=<backend-specific-token>
```

### Path 1 — Nebius Token Factory for a whole Space (text, live model list)

One provider for every site of your own Space. To use Nebius for some sites only, use a
[model endpoint](#model-endpoints) instead.

Token Factory is OpenAI-compatible. The proxy posts to `BACKEND_URL` exactly,
so it is the chat route, and the key is a Space **secret**:

```bash
BACKEND_URL=https://api.tokenfactory.nebius.com/v1/chat/completions
BACKEND_AUTH_TOKEN=<Nebius API key>          # secret; never in a docs site
BACKEND_RESOURCE_ADAPTER=nebius              # names the provider in /health
BACKEND_MODEL_CATALOG=live                   # accept what the account lists now
# Optional: ALLOWED_MODELS=<id>,<id>         # narrow the live list
```

With `live`, the proxy reads `.../v1/models?verbose=true` at startup and every
`BACKEND_MODEL_CATALOG_TTL` seconds and keeps the text models (output modality
`text`; embedding, rerank and image models are skipped). `/health` reports
`capabilities.model_catalog` (state, count, age; no URL, key or ids) and the
`generation_catalog` names `nebius` for text and document. A model retired
since the last refresh fails at Nebius; after the next refresh it is refused
locally with `PROXY_MODEL_NOT_ALLOWED`. Token Factory serves no images (its
text-to-image API was disabled on 2026-04-13), so image and whiteboard need an
image generator configured separately.

### Image output from a compatible endpoint

For a hosted images service or a model you deploy yourself (for example on a
serverless GPU) that answers `POST .../images/generations` with
`{"data": [{"b64_json": ...}]}`:

```bash
PROVIDER_ARTIFACT_OUTPUT_ADAPTERS=compatible
PROVIDER_ARTIFACT_IMAGE_URL=https://images.example.org/v1/images/generations
PROVIDER_ARTIFACT_IMAGE_MODEL=<model id>
PROVIDER_ARTIFACT_IMAGE_PROVIDER=<short name>   # shown in /health and receipts
PROVIDER_ARTIFACT_IMAGE_TOKEN=<key>             # secret; omit for an open endpoint
# Optional: PROVIDER_ARTIFACT_IMAGE_SIZES=1024x1024,1536x1024
```

The proxy sends `model`, `prompt`, `size`, `n=1` and `response_format=b64_json`
with no redirects (and no `Authorization` header when the token is empty), reads at most 24 MiB of JSON and accepts at most 16 MiB of
image, which must really be the PNG, JPEG or WebP the studio asked for. A reply
that carries only a `url` is refused and the URL is never fetched. A cold start
counts against the proxy timeout (`PROXY_TIMEOUT`) and ends as
`PROVIDER_ARTIFACT_UPSTREAM_UNAVAILABLE`; warm the endpoint or raise the
timeout. Gemini's OpenAI-compatibility route
(`https://generativelanguage.googleapis.com/v1beta/openai/images/generations`)
has this shape, though not every Gemini image model is served there and
optional fields can differ; check
[the Gemini OpenAI compatibility guide](https://ai.google.dev/gemini-api/docs/openai)
before relying on it.

**Local, intranet or offline.** A model served on the same machine or network
(an air-gapped lab, a workstation GPU, a container beside the proxy) needs the
explicit opt-in, because by default private addresses are refused:

```bash
PROVIDER_ARTIFACT_OUTPUT_ADAPTERS=compatible
PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE=true
PROVIDER_ARTIFACT_IMAGE_URL=http://localhost:8000/v1/images/generations   # or http://imagegen:8000/...
PROVIDER_ARTIFACT_IMAGE_MODEL=<model id>
```

Only literal addresses are classified (a DNS name is not resolved), so the
opt-in is about what the operator wrote, not where a name points. Link-local
addresses such as `169.254.169.254` are refused even with the opt-in. With no
network at all, `STUB_ENABLED=true` (the default) still serves the
deterministic `stub/...` generators so every studio's workflow can be checked.

With `openai` and `compatible` both set, the generation catalog lists both image
backends; `preferred` is the live backend whose id sorts first, and a studio can
still request either by id.

### Full production setup (all features enabled)

```
# Inference
HF_TOKEN                   = hf_<read-token>
HF_TOKEN_TYPE              = fine-grained
HF_SPACES_MODEL_URL        = https://scikit-plots-ai-model.hf.space/v1/chat/completions
HF_SPACES_MODEL_NAMESPACES = scikit-plots
DEFAULT_MODEL              = scikit-plots/Qwen2.5-Coder-7B-Instruct
PATH2_TIMEOUT              = 600
PATH3_TIMEOUT              = 120

# Record storage — legacy single-HF example
# Put repo/type in Variables; put the token in Secrets.
TRAINING_DATASET_REPO      = scikit-plots/ai-assistant-contributions
HF_DATASET_TOKEN_TYPE      = fine-grained
HF_DATASET_TOKEN           = hf_<fine-grained-dataset-token>
# For Primary + Mirrors, use RECORD_STORAGE_TARGETS instead; see _dataset/storage.md.

# Security
# The project's origins are built in:
#   https://scikit-plots.github.io
#   https://scikit-plots-learn.readthedocs.io
#   https://sphinx-ai-learn-template.readthedocs.io
# Leave empty to use only those defaults, or add exact custom origins.
ALLOWED_ORIGINS            =
ALLOWED_ORIGINS_MODE       = additive
LOCAL_DEV_ORIGINS          =
# Fork/downstream alternative:
# ALLOWED_ORIGINS=https://docs.example.org,https://learn.example.org
# ALLOWED_ORIGINS_MODE=replace
# Optional read-only local-file (Origin:null) Share compatibility.
# Keep false unless you explicitly need Global Share viewing from file:// pages.
SHARE_ALLOW_OPAQUE_ORIGIN       = false
# Separate high-risk mutation authority; strict deployments refuse this.
SHARE_ALLOW_OPAQUE_ORIGIN_WRITE = false
```

---

## Canonical multimodal generation routes

The public Space exposes one compact generation route per output modality:

| Capability | Route | Notes |
| --- | --- | --- |
| Chat | ``POST /v1/chat/completions`` | also writes the AI Learn studios' text drafts |
| Image | ``POST /v1/image`` | ``/v1/artifacts/provider-output`` |
| Video | ``POST /v1/video`` | jobs under ``/v1/video/{generation_id}`` |
| Audio | ``POST /v1/audio`` | jobs under ``/v1/audio/{generation_id}`` |
| Document | ``POST /v1/document`` | chat-backed; ``finish_reason`` is ``length`` when the end is missing, ``stop`` when it is whole, else ``null`` |
| AI Learn reviewed publication | ``GET/POST /v1/learn`` | explicit reviewed workflow dispatch |

``GET /v1/learn`` exposes only the calling site's non-secret policy (see
[Where AI Learn publications go](#where-ai-learn-publications-go)). The default
transport mode is ``github``; publication is still unavailable until a valid
server-side dispatch credential is resolved. Credential precedence is fixed in
code: ``AI_LEARN_GITHUB_TOKEN`` first, then
``AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR``, which may be the one key of the Space
([one key for every repository](#one-github-key-for-every-repository)). Its GitHub
permissions must include every publication target's repository.

``POST`` with ``action=test`` verifies disabled/stub/GitHub workflow readiness
without writing. ``action=publish`` accepts a bounded reviewed draft envelope.
``action=feedback`` accepts a bounded generation-bound rating event: quick AI Learn
feedback uses ``-1/+1`` while the detailed panel may submit any integer from ``-5``
through ``+5`` plus optional bounded public comment/credit. Both actions use the same
reviewed JSON-only workflow; in ``stub`` mode they return simulated receipts with no
GitHub write, and in ``github`` mode they may dispatch only the calling site's
server-configured repository workflow. Feedback is append-only and targets an immutable generation id,
so the repository may accept it from an older static page revision only when that
exact generation still exists. Repository projection remains inside
``_sphinx_ai_learn`` in the checked-out repository.

The repository workflow uses two separate GitHub authorities. The server-side
publication key (``AI_LEARN_GITHUB_TOKEN``, or the shared key) only dispatches the fixed
workflow. Once that workflow is running in ``scikit-plots/learn``, its
repository-scoped ``GITHUB_TOKEN`` performs the reviewed branch and PR write with
job-local ``contents: write`` and ``pull-requests: write`` permissions. Checkout
keeps ``persist-credentials: false``: Git credentials are not left in the
repository configuration. Instead, only the branch-replay/fetch and push steps
receive ``GH_TOKEN`` plus a fail-closed ``GIT_ASKPASS`` bridge, with terminal
credential prompting disabled. The token is therefore neither embedded in the
remote URL nor persisted in Git config.

Workflow operations are mutually exclusive and default-branch bound: ``test``
runs only the transport check, while ``publish`` runs only the validation/PR job,
and both require ``github.ref_name`` to equal the repository default branch. A
deterministic ``ai-learn/<request-id>`` branch with an existing open PR is
replayed. If a prior run pushed the branch but failed before opening the PR, a
retry may reuse that orphan branch only when its branch-side changes are all
canonical ``docs/source/learn-ai/*.json`` paths **and** its complete canonical
Learn tree exactly matches the newly rebuilt reviewed plan. A request whose prior
PR is already closed or merged is terminal and is never silently reopened as a
second review. Any other branch collision fails closed instead of being
overwritten.

Image and Whiteboard generation reuse the provider-artifact registry and its
validated binary lifecycle. Document generation reuses the server-owned chat/model
authority but returns a bounded document artifact contract (Markdown, RST, or
plain text); generation does not imply publication. Uploaded document resources
in chat remain a separate input capability.

### Generation catalog: one answer per modality

`/` and `/health` also publish `capabilities.generation_catalog`
(contract `scikitplot-generation-catalog-v1`). It is a view computed only from
the capability sections above and the chat routes the router serves, so it adds
no authority, URL or credential. Each modality (`text`, `document`, `image`,
`audio`, `video`, `whiteboard`) gets one row:

| Field | Meaning |
| --- | --- |
| `state` | `live` (a real backend serves it), `test` (only deterministic test backends: `stub/...` models, diagnostic renderers, the stub video backend) or `unavailable` |
| `preferred` | the backend a studio uses: live before test, then by id |
| `backends` | `{id, provider, model, execution}`; `provider` is the adapter the router resolves for the configured path, never a guess from the model name |
| `depends_on` | `document` is chat-backed (`text`); `whiteboard` is rendered by the active `image` backend |
| `reason` | why it is in that state, for example `no-image-renderer` or `routes-not-ready` (the HF provider path without `HF_TOKEN`) |

Readers should decide availability from this catalog rather than from the
individual sections, so every studio gives the same answer for the same deployment.

## Video generation lifecycle gateway

Video generation is deliberately separate from chat and is **disabled by
default**. The public route may exist while execution remains closed; browsers
should trust ``capabilities.video_generation.enabled`` rather than route
presence. Three operator modes are supported:

| ``VIDEO_GENERATION_MODE`` | Purpose | Publishes media | Lifecycle authority |
| --- | --- | --- | --- |
| ``disabled`` | production-safe default | no | none |
| ``stub`` | deterministic end-to-end UI/API testing | **no** | bounded process memory |
| ``upstream`` | delegate to the real renderer/publisher | backend-defined (normally YouTube) | upstream service |

Configuration:

```bash
# Safe default
VIDEO_GENERATION_MODE=disabled

# End-to-end browser/proxy test without uploading anything
# VIDEO_GENERATION_MODE=stub
# VIDEO_GENERATION_STUB_READY_SECONDS=3

# Real generation service (exact collection endpoint)
# VIDEO_GENERATION_MODE=upstream
# VIDEO_GENERATION_UPSTREAM_URL=https://video-runtime.example.org/v1/video-generations
# VIDEO_GENERATION_UPSTREAM_TOKEN=<server-only bearer token>
# VIDEO_GENERATION_TIMEOUT_SECONDS=600
# VIDEO_GENERATION_RATE_LIMIT_PER_HOUR=12
```

``VIDEO_GENERATION_UPSTREAM_TOKEN`` is a Space Secret. It is attached only by
the proxy to the exact configured upstream HTTPS authority and never appears in
Sphinx HTML, capability discovery, generation receipts, logs, or the public
Assistant model/endpoint bridges. The proxy canonicalizes the Learn request
before forwarding it and validates/privacy-minimizes successful job receipts.
Obvious localhost/private IP source URLs are rejected at this boundary; the real
source-ingestion service must still perform DNS/redirect SSRF validation at fetch
time.

The canonical public lifecycle API is:

```text
POST /v1/video
GET  /v1/video/{generation_id}
POST /v1/video/{generation_id}/cancel
POST /v1/video/{generation_id}/retry
POST /v1/video/{generation_id}/archive
POST /v1/video/{generation_id}/restore
```

Each operation has one address: the former ``-generations`` and
``/v1/learn-publication`` aliases, ``POST /`` and ``/openapi.json`` are removed.
``GET /v1/video`` is deliberately **test-only**: it enumerates the
bounded in-memory jobs in ``stub`` mode and returns 405 in ``upstream`` mode.
Learn's **Your Videos** gallery is a browser-local receipt library, so a public
proxy never needs to enumerate a shared upstream collection. Individual job
status is resolved from the opaque ``generation_id`` returned by creation. A
future authenticated account library should introduce an explicit ownership
contract instead of silently repurposing this public route.

Creation requires ``Idempotency-Key``. Stub mode honors the same idempotency and
lifecycle contracts as upstream mode but returns ``result.test_mode=true``, an
empty media URL, ``publishes_media=false``, and ``publish_provider=none``. This
is intentional: a successful lifecycle test must never be mistaken for a
YouTube publication. In Learn, the primary button therefore becomes **Run Test
Generation** and the readiness row reports **Publishing · No publish**.

For an upstream rollout, activate in this order:

1. keep ``VIDEO_GENERATION_MODE=disabled`` while deploying the proxy changes;
2. exercise ``stub`` mode from ``/learn-ai/videos/new`` and verify submit,
   polling, model provenance, idempotency, archive/restore, and error states;
3. configure the exact upstream URL/token as Variables/Secrets and switch to
   ``upstream``;
4. verify ``GET /health`` advertises ``enabled:true``, ``test_mode:false``, the
   expected contracts/actions, and ``publishes_media:true`` before allowing a
   production generation;
5. keep YouTube/OAuth/upload credentials only in the generation service, never
   in the browser-facing proxy configuration.

---

## Verify the deployment

```bash
BASE=https://scikit-plots-ai.hf.space

# 1. Liveness probe
curl $BASE/health
# {"status":"ok","version":"7.9.1"}

# Optional deterministic stub rig status
curl -s $BASE/health | python3 -m json.tool
# capabilities.stub.enabled is true only when STUB_ENABLED=true.
# Video generation is independently gated:
# capabilities.video_generation.enabled / mode / test_mode / publishes_media

# 1b. Safe lifecycle smoke test (only after setting VIDEO_GENERATION_MODE=stub)
# curl -s $BASE/ | python3 -c 'import json,sys; print(json.load(sys.stdin)["capabilities"]["video_generation"])'
# curl -sS -X POST $BASE/v1/video \
#   -H 'Content-Type: application/json' \
#   -H 'Idempotency-Key: video-smoke-1' \
#   -d '{"contract":"learn.video-generation-request.v1","client_request_id":"video-smoke-1","input":{"mode":"prompt","prompt":"Explain Lasso regularization."},"instructions":"","presentation":{"style":"explainer","length":"short","language":"en","voice":"default","aspect_ratio":"16:9","captions":true,"branding":true},"model_selection":null,"provenance":{"site_id":"smoke","catalog_revision":"smoke","source_page":"https://scikit-plots.github.io/"}}'
# Expected: 202 + learn.video-generation-job.v1 with result.test_mode=true once ready.

# 2. Full status — check routing, token slots, and record-storage readiness
curl $BASE/ | python3 -m json.tool
# Look for:
#   "storage":  { "policy": "primary_then_mirrors", "targets": [...] }
#   "training": { "contribute_ready": true }

# 3. Test a chat completion (Path 3 — HF Serverless)
curl $BASE/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen2.5-Coder-32B-Instruct","messages":[{"role":"user","content":"hi"}]}'

# 4. Test a chat completion (Path 2 — custom Space)
curl $BASE/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"scikit-plots/Qwen2.5-Coder-7B-Instruct","messages":[{"role":"user","content":"hi"}]}'

# 4b. Test the same Path-2 request with stream:true.  The proxy now inspects
# the upstream Content-Type: a JSON-only model Space stays JSON; a true SSE
# backend stays SSE.  Both are valid and the browser handles both.
curl -i $BASE/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"scikit-plots/Qwen2.5-Coder-7B-Instruct","stream":true,"messages":[{"role":"user","content":"hi"}]}'

# 4c. Deterministic wire test (enabled by default; STUB_ENABLED=false disables it).
curl -N $BASE/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"stub/qa","stream":true,"messages":[{"role":"user","content":"ping"}]}'
# Must contain an SSE delta with "pong" and finish with: data: [DONE]

# 4d. Inspect the exact browser→proxy request boundary without calling a model.
# The assistant reply decomposes user text, one-turn file text, page context,
# page descriptor and controls. It reports raw-body bytes + SHA-256, safe header
# metadata, secret-pattern findings, and advisory prompt-injection indicators.
# For scikitplot-chat-v1 it explicitly proves that no client system prompt was
# transmitted; the server-owned system policy is applied only after this boundary.
curl -s $BASE/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"contract":"scikitplot-chat-v1","model":"stub/mirror","user_message":"What context do you see?","context":{"page_text":"Example page context","page_descriptor":"Example · https://docs.example.org/page"},"max_tokens":1000,"stream":false}' \
  | python3 -m json.tool
# The assistant content contains the bounded client-send inspection. No provider is called.

# 5. Test contribution persistence (requires a write-ready Primary target)
curl $BASE/v1/contribute \
  -H "Content-Type: application/json" \
  -d '{
    "schemaVersion": 4,
    "consentFlag": true,
    "consentVersion": "2.0.0",
    "page": "https://example.com",
    "model": {"id":"test-model","provider":"test"},
    "records": [{
      "recordType": "qa",
      "answerIndex": 0,
      "query": "test query",
      "answer": "test answer",
      "ratingValue": 2,
      "ratingLabel": "helpful",
      "message": "",
      "ts": 1781002584724
    }]
  }'
# {"contributed": true, "status": "quarantined", "rows": 1, "receiptId": "...", "deleteToken": "..."}
```

---

## Chat streaming contract (v6.4+)

The browser may request ``"stream": true``, but that is an intent, not proof that
the selected upstream actually speaks Server-Sent Events.  The proxy therefore
opens the upstream response before committing its own response and chooses the
downstream mode from the upstream status and ``Content-Type``.

```text
browser stream:true
        |
        v
proxy opens upstream first
        |
        +-- non-2xx / connect / local protocol failure -> real HTTP 4xx/5xx
        |
        +-- application/json ---------------------------> JSON unchanged
        |
        `-- text/event-stream --------------------------> SSE passthrough
                                                            |
                                                            `-- mid-stream error
                                                                -> event: error
```

This is especially important for the custom ``scikit-plots/ai-model`` Space:
that backend currently produces a complete OpenAI-compatible JSON response
rather than incremental SSE.  Older proxy builds labelled those JSON bytes as
``text/event-stream`` when the panel requested streaming; an SSE parser then had
no valid ``data:`` frames to render.  v6.4 preserves JSON as JSON, and the panel's
existing streaming fallback parser displays the completion normally.

``stub/*`` is also a reserved namespace.  When ``STUB_ENABLED=false`` the proxy
returns local HTTP 503 ``stub_disabled`` and never sends the diagnostic model id
to Path 1/2/3.  Use a Space **Variable**, not a Secret, for this non-sensitive
boolean.

Remote protocol/read failures are retried only before output is visible and only
up to ``PROXY_PROTOCOL_RETRIES`` (default 1, max 2).  A
``LocalProtocolError`` is not retried because HTTPX defines it as a protocol
violation by the local client/request; repeating the same invalid request is not
a recovery strategy.

For ``LocalProtocolError`` the proxy never logs the raw exception message because
HTTP libraries may include a rejected header value in it.  Instead it emits only
a fixed reason label such as ``illegal-header``, ``content-length-overrun``,
``content-length-underrun``, ``missing-host``, ``request-line``, or
``unspecified``.

---

## Why mirror repos fail — and how Path 2 solves it

`scikit-plots/gpt-oss-20b` and `scikit-plots/Qwen2.5-Coder-7B-Instruct` are
**mirror repositories** — weights copied from the originals but **not
registered with any HF Inference Provider**.

| Request | Result |
|---|---|
| `model: "scikit-plots/..."` → `router.huggingface.co` (no Path-2) | ❌ 404 or 503 |
| `model: "Qwen/Qwen2.5-Coder-32B-Instruct"` → `router.huggingface.co` | ✅ works |
| `model: "scikit-plots/..."` → this proxy with `HF_SPACES_MODEL_NAMESPACES=scikit-plots` | ✅ intercepted by Path 2, forwarded to ZeroGPU Space |

Path 2 intercepts requests whose `model` field starts with a configured
namespace **before** they reach the HF Serverless router, and forwards them to
the custom ZeroGPU Space that actually has the weights loaded.  This is why
`DEFAULT_MODEL = scikit-plots/Qwen2.5-Coder-7B-Instruct` works when
`HF_SPACES_MODEL_NAMESPACES = scikit-plots` is set.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `POST /v1/contribute` → 503 / storage not ready | No write-ready Primary target | If using `RECORD_STORAGE_TARGETS`, inspect `GET /` → `storage.targets` and the Primary token capability. In legacy HF mode, set `TRAINING_DATASET_REPO` as a Variable plus a write-capable dataset-token Secret. |
| Primary target shows `missing-token` | Target `token_env` does not resolve to a Secret | Create the exact Space Secret named by `token_env`; do not place the token value inside `RECORD_STORAGE_TARGETS`. |
| HF target shows `denied` / `denied-read-token` | Token cannot write the selected Dataset repo | Prefer a repo-scoped Fine-grained token with write permission; classic Write also works but is broader. A Read token is intentionally blocked. |
| `POST /v1/contribute` → 422 `"consentVersion … is not current"` | Browser widget cached an old page with an outdated consent version string | Hard-refresh the docs page (`Ctrl+Shift+R`) |
| `POST /v1/contribute` → 429 | Rate limit exceeded (5 contributions per IP per hour) | Wait 1 hour or test from a different IP |
| `POST /v1/chat/completions` logs `LocalProtocolError` and the panel is empty | Proxy-side HTTP request violated protocol semantics, or an old build forwarded a disabled `stub/*` model upstream | Deploy proxy v6.4+; `stub/*` now fails closed locally when disabled, blank Bearer headers are never constructed, and pre-header protocol failures return a real 502 instead of an empty 200. |
| Path-2 request returns HTTP 200 but the assistant bubble is empty | Backend returned ordinary JSON while the old proxy advertised it downstream as `text/event-stream` | Deploy proxy v6.4+. The proxy now negotiates by actual upstream `Content-Type`: JSON remains JSON and true SSE remains SSE. |
| Stream starts and then closes with no useful message | Mid-stream transport/protocol failure | Proxy v6.4 emits an explicit `event: error` SSE frame. Check the server-side fixed diagnostic code (`UPSTREAM_PROTOCOL_REMOTE`, `UPSTREAM_TIMEOUT`, etc.); provider bodies and request content are not logged. |
| `Stub · canned answers` does not return `pong` | Proxy stub rig is disabled | The default is enabled. If your deployment explicitly set `STUB_ENABLED=false`, change/remove that override, restart, then confirm `GET /health` reports `capabilities.stub.enabled: true`. |
| `POST /v1/chat/completions` → 400 with `PROXY_MODEL_NOT_ALLOWED` | No endpoint of the calling site serves this model, so the request is rejected locally before any provider call | Check the site's `endpoints` and what `/health` lists for its `Origin`; for the deployment default set `ALLOWED_MODELS` to the exact public model IDs used by the docs, or deploy the current defaults. Do not broaden to `*`. |
| Chat says the provider account has no credit left; the log shows `[UPSTREAM_OUT_OF_CREDIT]: endpoint=...` | The provider answered 402 | Top up that account. The site's next provider answers meanwhile; no restart is needed |
| Chat says a model is no longer served; the log shows `[UPSTREAM_MODEL_NOT_AVAILABLE]` | The provider retired it | Replace it in `ALLOWED_MODELS` and in the site's `conf.py` |
| Publishing says the key is not allowed; the log shows `[LEARN_DISPATCH_REFUSED]` | 403 or 404: the key in the variable named in the log cannot start workflows in that repository. 401: GitHub does not accept that key, mostly because it has expired | 403 or 404: GitHub → Settings → Developer settings → Fine-grained tokens → the token → *Repository access*: add the repository named in the log; *Permissions* → *Actions*: Read and write. A changed token keeps its value. 401: make a new key and replace the Space secret named in the log |
| Startup log shows `[MODEL_ENDPOINT_NOT_READY]` | A site names an endpoint whose secret is not set | Add the named secret to the Space, or remove the endpoint from the profile. The site uses its next endpoint meanwhile |
| `POST /v1/chat/completions` → 401 | `HF_TOKEN` not set or expired | Regenerate token at `huggingface.co/settings/tokens` |
| `POST /v1/chat/completions` → 503 / 404 for `scikit-plots/*` | Path-2 not configured | Set `HF_SPACES_MODEL_URL` and `HF_SPACES_MODEL_NAMESPACES=scikit-plots` |
| Status page shows `contribute_ready: false` | Primary storage is not write-ready | Inspect `storage.targets` first. `RECORD_STORAGE_TARGETS`, when non-empty, is authoritative over legacy `TRAINING_DATASET_REPO`. |
| Legacy status shows `least_privilege_mode: false` | Legacy HF mode is falling back to the inference token | Set a dedicated dataset-token Secret. In provider-neutral mode, use each target's `token_env` Secret instead. |
| Container crashes: `ModuleNotFoundError` for `_space` or a helper module | `_space/` is missing/incomplete in the Space repo or image (or an older upload still has `_utils/` at the top) | Upload the complete `_space/` folder alongside `app.py` and delete any old top-level `_utils/`, `_providers/` and `_page_feedback/`; the Dockerfile copies `_space/` as one package |
| 413 on large chat request | Body exceeds `MAX_BODY_BYTES` (default 10 MiB; hard ceiling 16 MiB) | Reduce the request. The application ceiling is intentionally bounded rather than arbitrarily raised. |
| Startup log: `WARNING: Startup token-config check: HF_TOKEN has type 'write' …` | A write token is being used for inference — violates least-privilege | Replace `HF_TOKEN` with a read or fine-grained token scoped to Inference only; set `HF_TOKEN_TYPE=read` or `HF_TOKEN_TYPE=fine-grained` as a Space Variable |
| Startup diagnostic reports dataset token type `read` | A read-only token is configured for persistence | Replace it with a fine-grained token scoped to write the dataset repo (preferred), or a classic Write token; set `HF_DATASET_TOKEN_TYPE=fine-grained` or `write` as a Space Variable |
| Status page shows `hf_token_type: "unknown"` | `HF_TOKEN_TYPE` not set; length-based heuristic could not determine token type | Set `HF_TOKEN_TYPE=fine-grained` or `HF_TOKEN_TYPE=read` as a Space Variable to enable least-privilege startup checks |
| Status page shows `hf_token_type: "write"` with a startup WARNING | `HF_TOKEN` is a write token — too many permissions for inference | Create a separate read or fine-grained token for `HF_TOKEN` and set `HF_TOKEN_TYPE=read`; keep the dataset token only in `HF_DATASET_TOKEN` |
| Status page says "Owner control is not configured"; `/admin/*` answers 404 | No `PROXY_ADMIN_TOKEN` secret | Add a Space **secret** `PROXY_ADMIN_TOKEN` (32+ characters, 12+ distinct: `python -c "import secrets; print(secrets.token_urlsafe(32))"`) and restart; `/admin/paid-access` then answers 401 without the bearer token |
| The Space does not start; the log shows `[SITE_PROFILES_INVALID]` | `site_profiles.json` (or `SITE_PROFILES_FILE`) breaks `proxy.site-profiles.v1`, or names a feedback route or publication target that does not exist | The log line names the field. Check the file with `python -m _space._utils._site_profiles validate <file>` from the Space root; see [Site profiles](#site-profiles) |
| The Space does not start; the log shows `[ROUTE_CLASSES_INVALID]` | A route was added or removed without updating `ROUTE_CAPABILITY_CLASSES` in `_space/_server.py` | Give the route a capability class (or drop the stale entry); the log line lists them |
| Startup log shows `[SITE_PROFILES_LOCAL_DEV]` | A `local_dev` profile is loaded, so loopback browser origins are trusted | Remove it outside local development |
| The Space does not start; the log shows `[AI_LEARN_DESTINATION_ENV_REMOVED]` | A removed variable (`AI_LEARN_GITHUB_REPOSITORY`, `AI_LEARN_GITHUB_DEFAULT_BRANCH`, `AI_LEARN_GITHUB_WORKFLOW`, `AI_LEARN_CANONICAL_PREFIX`) is still set in the Space settings | Delete it. To publish a site somewhere else, set `repository`/`branch` in its `learn_publication` ([Where AI Learn publications go](#where-ai-learn-publications-go)) |
| AI Learn **Publish** answers 403 "not enabled for this site"; `GET /v1/learn` shows `enabled: false`, `reason: site-publication-off` | The site's profile has `learn_publication: false` | Expected for that site. To enable it, point `learn_publication` at a target whose repository has the `ai-learn-publish.yml` workflow |
| 403 "needs a request from a configured site"; `reason: site-not-configured` | The request has no `Origin`, or its origin is allowed but has no site profile | Publish from the site's own pages, or add a site profile for that origin |
| Publication queues but the run appears in another repository than expected | The site's profile or target points there | `GET /v1/learn` from the site shows `target` and `repository`; fix the profile |

---

## References

- [_dataset/storage.md](./_dataset/storage.md) — End-to-end single/multi-store setup, testing, deduplication, migration, and provider references
- [HuggingFace fine-grained tokens](https://huggingface.co/docs/hub/security-tokens)
- [HTTPX exception hierarchy](https://www.python-httpx.org/exceptions/) — `LocalProtocolError` vs `RemoteProtocolError` semantics used by the stream bridge
- [Hugging Face streaming](https://huggingface.co/docs/text-generation-inference/conceptual/streaming) — OpenAI-compatible `stream=True` / SSE behavior
- [HuggingFace Inference API](https://huggingface.co/docs/api-inference/)
- [HuggingFace Datasets — `huggingface_hub`](https://huggingface.co/docs/huggingface_hub/guides/repository)
- [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu)


### Provider control-response boundary (Run 25 / B44)

Record-storage provider control responses are bounded independently from intentional model/dataset downloads. The default ceiling is **4 MiB** and `AI_RECORD_STORAGE_CONTROL_RESPONSE_MAX_BYTES` is clamped to **16 MiB**. Provider mutations that do not require response content are streamed and closed without buffering a body; metadata JSON is byte-counted before parsing. Custom `api_base` is supported only for GitLab and must be HTTPS with a valid host and no userinfo, query, fragment, control characters, or traversal.

### Native maintainer feedback review (`FEEDBACK_REVIEW_MODE=provider-pr`)

This is a separate content-bearing workflow from generic page feedback on `/v1/feedback`.
The browser must hold the current versioned **Share feedback with maintainers**
permission before it sends one Q&A + rating + optional note to `/v1/feedback/review`.
Telemetry consent never authorizes this endpoint.

The Primary storage provider owns one stable feedback review per participant
management receipt:

```text
first quick/detailed share -> feedback PR/MR #27 · revision 1
identical share again      -> no-op
changed rating/note        -> feedback PR/MR #27 · revision 2
maintainer merge           -> accepted maintainer feedback
maintainer close/decline   -> rejected
participant withdrawal     -> close pending review or remove current canonical feedback view
```

Feedback files use the target's configured `feedback/` folder and an opaque
`fb_<review-key>.jsonl` filename. User text is not placed in branch names or review
titles. A merged feedback row remains `_source=feedback` and
the review ref carries `trainingStatus=eligible`, but the API remains `trainingEligible=false` until a maintainer merge. After merge the canonical Q&A is eligible and includes server-derived `qualityScore`/`qualityPercent` plus the raw rating scale.

The feedback-review receipt ledger is separate from the contribution receipt ledger
so the two authorities cannot be confused. By default its backend/durability policy
inherits the contribution ledger configuration, but it may be configured
independently. Redis URLs and feedback ledger key secrets belong in Space Secrets.

Read [_dataset/feedback-review.md](./_dataset/feedback-review.md) for the browser UX,
reviewer workflow, generic page-feedback boundary, update/no-op semantics, and troubleshooting.

### Native provider review quarantine (`CONTRIBUTION_REVIEW_MODE=provider-pr`)

This mode deliberately separates **durable review presence** from **training eligibility**. The submitted record is written to its final canonical path on a provider-native review ref, never directly to the canonical branch. Review refs use an opaque receipt-derived key such as `ai-contrib-<24 hex>`; user text, page titles, e-mail addresses, and other contribution content are never placed in branch names or review titles.

| Primary provider | Quarantine/review surface | Accept | Reject |
|---|---|---|---|
| Hugging Face Dataset | Hub Pull Request (`refs/pr/*`) | Merge PR | Close PR |
| GitHub | Temporary branch + Pull Request | Merge PR | Close PR |
| GitLab | Temporary branch + Merge Request | Merge MR | Close MR |
| Bitbucket Cloud | Temporary branch + Pull Request | Merge PR | Decline PR |

The configured target `branch` (normally `main`) is the only eligible branch. Participant deletion while review is open closes the provider review first and then clears the active local receipt copy. If a maintainer merged through the provider UI before the participant checks status or withdraws, the proxy detects the merged review and monotonically ratchets the receipt to `eligible`; withdrawal then follows the existing post-promotion removal/tombstone workflow.

Recommended HF Space variable:

```text
CONTRIBUTION_REVIEW_MODE=provider-pr
```

Keep `CONTRIBUTION_REVIEW_TOKEN` only if you also want the authenticated `/promote` endpoint as an automation/fallback merge mechanism. Native provider UI review does not require exposing that token to browsers.


> **Mirror boundary:** native review/merge authority belongs only to the Primary. A maintainer merge updates that canonical branch; it is not synchronously replicated to Mirrors by the review path. Use explicit reconciliation when immediate mirror convergence is required.

### OpenAI resource executor

Run 129 adds `OpenAIResourceExecutor` as the first credential-bearing temporary-file
preparation implementation. Verified resources are streamed unchanged to the official
`https://api.openai.com/v1/files` origin; raster image file-ID flows use
`purpose=vision`, while document/tool resources use `purpose=user_data`. Temporary
uploads request the minimum one-hour provider expiration as a safety net and are also
deleted explicitly through the Run-128 LIFO cleanup lifecycle. The returned `file-*`
identifier stays only in the private provider handle. Route plans, browser state, logs,
exports, Stub Mirror output, and public execution receipts never contain it.

Run 130 completes the Responses execution boundary. OpenAI becomes `enabled` in
capability discovery only during FastAPI lifespan when Path 1 is pinned exactly to
`https://api.openai.com/v1/chat/completions`, `BACKEND_RESOURCE_ADAPTER=openai`, and a
dedicated `BACKEND_AUTH_TOKEN` exists. Otherwise it remains `plan-only`. Native image
resources become Responses `input_image`; raw text/PDF documents use bounded
`input_file` delivery with a conservative 50 MiB combined direct-file ceiling; archive,
data, vector/tool and binary routes are attached to an auto Code Interpreter container.
Responses JSON is converted back to the panel's Chat-compatible result shape, while
Responses SSE deltas are bridged incrementally. A stream is successful only after an
explicit `response.completed`; incomplete/failed/unterminated provider streams produce
bounded errors. Temporary provider files are deleted after buffered completion and in
the streaming generator's cancellation-safe `finally`, so a disconnected browser does
not abandon provider-side resources.


### Anthropic resource executor

Run 131 adds `AnthropicResourceExecutor` using the same Run-128 private-handle and
cancellation-safe cleanup lifecycle. It is registered only when Path 1 is exactly
`https://api.anthropic.com/v1/messages`, `BACKEND_RESOURCE_ADAPTER=anthropic`, and a
dedicated `BACKEND_AUTH_TOKEN` exists. Files are streamed unchanged to `/v1/files`
with `expires_in_seconds=3600` as a safety net and deleted after the request; the
returned file identifier is treated as a bounded opaque server-only capability rather
than assuming today's `file_...` format.

Native `document` blocks are used for plain text and PDF, and native `image` blocks
for JPEG/PNG/GIF/WebP. Other archive/data/vector/binary resources may use
`container_upload`, but only when the selected Claude model matches the current
Code Execution compatibility policy; an unknown Claude model therefore does **not**
inherit ZIP support just because the Files API can store ZIP bytes. Run 131 uses the
current GA `code_execution_20260521` tool on compatible models. Anthropic streaming is
bridged from Messages SSE `text_delta` events to the panel's provider-neutral Chat
deltas and is successful only after an explicit `message_stop`. Thinking/tool/provider
metadata and provider file IDs are never forwarded to the browser. Once this executor
is enabled it owns text-only requests too, so Path 1 receives native Messages payloads
instead of OpenAI-compatible chat JSON. Audio/video stay unsupported unless a later
model-specific policy explicitly adds them.


### Gemini resource executor

Run 133 adds `GeminiResourceExecutor` for native image/GIF, audio, video, and PDF
input through Gemini Files + Interactions. Registration requires the exact official
`https://generativelanguage.googleapis.com/v1beta/interactions` Path-1 URL,
`BACKEND_RESOURCE_ADAPTER=gemini`, and a dedicated backend API key. Provider identity
is still determined by the actual route; a model string containing `gemini` does not
grant Google API authority.

Files use Google's two-step resumable protocol: the proxy starts an upload with the
verified byte length/MIME, validates the returned resumable URL against the exact
`generativelanguage.googleapis.com` HTTPS origin, then streams the original spooled
bytes with `upload, finalize`. Returned file name/URI, size, MIME, and base64 SHA-256
metadata are validated; a supplied provider hash must equal the proxy-computed source
SHA-256. `PROCESSING` media is polled with a bounded deadline until `ACTIVE`. Once a
provider file name exists, every later validation, processing, timeout, or cancellation
error attempts DELETE before escaping, so prepare-time failures cannot bypass the
common Run-128 cleanup lifecycle. Gemini's own 48-hour expiry remains only a safety
net; normal completion/cancellation deletes request-scoped files immediately.

Interactions receives `system_instruction` from the server-owned policy and a mixed
input array containing the fenced user/context text plus URI-backed `image`, `audio`,
`video`, or `document` blocks. Current reviewed native-media model ids are deliberately
allowlisted from documented model cards; unknown/future Gemini ids fail closed until
the capability policy is reviewed. PDF raw-resource delivery is additionally bounded
to 50 MiB. Buffered `model_output` text and streaming `step.delta` text are translated
into the panel's Chat-compatible response vocabulary. Thought signatures/summaries and
private interaction/file identifiers are not forwarded; streaming succeeds only after
an explicit `interaction.completed` event.

Run 134 adds the separately reviewed Gemini File Search execution path. Compatible
models expose `tool` only for resource classes that this executor actually implements:
text/source files, `application/zip`, `application/vnd.ms-excel`, and XLSX. A single
request creates at most one `FileSearchStore`; direct resumable uploads index all
selected retrieval resources into that store, bounded operation polling waits for each
ingestion, Interactions receives a `file_search` tool with the private store name, and
one owner handle force-deletes the store during the common cleanup lifecycle. File
Search's 100 MiB per-document limit is independent from native media limits. Resource
transport capability version 3 therefore carries route-level constraints (`max_file_bytes`
and optional `mime_types`) so the browser can reject a 101 MiB ZIP or Parquet before
constructing multipart. The proxy sanitizes executor constraint dictionaries at the
public boundary, dropping every field other than those bounded limit/MIME values.


### Hugging Face task-aware Chat/VLM executor

Run 135 adds `HuggingFaceResourceExecutor` for Path-3 Chat Completion without treating
Inference Providers as one universal file-chat API. Registration requires **no Path-1
`BACKEND_URL`**, a non-empty `HF_TOKEN`, and `HF_BASE` pinned exactly to
`https://router.huggingface.co`. The executor then owns ordinary Path-3 text chat through
`https://router.huggingface.co/v1/chat/completions`; the token is never redirected to a
custom origin or path.

Raw resource execution is narrower. Only exact reviewed conversational VLMs (currently
`Qwen/Qwen2.5-VL-3B-Instruct`, `zai-org/GLM-4.5V`, and
`zai-org/GLM-5.3-Flash`) plus exact deployment additions in `HF_RESOURCE_VLM_MODELS`
receive `image/native`, and only for JPEG/PNG/WebP. The per-image limit is 8 MiB and the
request aggregate is 24 MiB. Browser→proxy transport remains raw multipart; after proxy
verification the private adapter creates the bounded `data:image/...;base64,...` value
required by HF Chat Completion and clears it during the Run-128 cleanup lifecycle.
Provider-qualified variants such as `zai-org/GLM-5.3-Flash:baseten` retain the reviewed
base-model authority.

HF audio, video, PDF, ZIP, spreadsheet/data, SVG, arbitrary binary, and animated GIF are
**not** advertised by this chat executor. Hugging Face exposes several of those
capabilities through separate task APIs (for example automatic speech recognition), but
storage/task availability is not Chat Completion authority. Those modalities require a
separate reviewed task/composite executor rather than an extension-based guess. Buffered
responses are reduced to assistant text; SSE forwards only `choices[0].delta.content` and
requires an explicit `[DONE]` terminal marker.


### Hugging Face Automatic Speech Recognition task executor

Run 136 extends the same Hugging Face executor with a distinct ASR task path. The reviewed
built-in is `openai/whisper-large-v3`; operators may add exact model ids through
`HF_RESOURCE_ASR_MODELS`. ASR models expose `audio/native` and deliberately disable the
text resource route so task storage/routing is not confused with conversational chat.
The proxy sends exactly one verified audio body to
`https://router.huggingface.co/hf-inference/models/<model>` with the detected audio MIME
and converts only the returned transcript text into the panel's Chat-compatible result.
No browser base64 or provider file ID is involved.

The local ASR route is capped at 25 MiB and one file, with a bounded allowlist covering
common WAV/MPEG/FLAC/OGG/MP4-Audio/AAC/WebM media labels. Route capability constraints now
also support `max_files`. The browser counts modality/route usage and rejects the second
ASR audio before constructing FormData; the proxy independently re-checks file count,
per-file bytes, and MIME before `prepare()`. This server-side duplicate enforcement keeps
a forged or stale client from turning a single-input task into a provider/memory storm.

ASR is intentionally transcript-only in this run. Multi-audio batching and composite
"transcribe then ask another chat model" pipelines require a later orchestration layer
rather than silently chaining models inside one provider executor.


### Route-level executor truth

Run 132 separates provider execution state from **route execution authority**. An
executor being `enabled` no longer makes every planner candidate executable. Each
credential-bearing executor exposes the exact modality→route pairs it implements for
the selected model; `/health` and `/v1/resource-capabilities` intersect planner routes
with that map, while preserving `context` as a local text-plane capability. The proxy
revalidates the selected route before `prepare()`, so a forged/bypassed client cannot
turn an advertised-but-unimplemented `extract`, `tool`, or native route into provider
I/O. This boundary is required before enabling heterogeneous Gemini/HF media routes.

### Provider artifact lifecycle (Run 144)

Run 144 wraps `POST /v1/artifacts/provider-output` in the separately advertised
`scikitplot-provider-artifact-lifecycle-v1` contract. The lifecycle is intentionally
**process-local, bounded, metadata-only, and ephemeral**. It retains hashes/ids/state/timestamps
needed for duplicate suppression, cancellation, expiry, explicit regeneration, and later ZIP
correlation; it retains no raw prompts, generated binary bodies, ZIP paths, provider credentials,
or upstream request/response bodies. The browser owns candidate bytes.

Each lifecycle receives a server-generated public id and an independent browser-generated
cancellation capability. Only the cancellation capability's SHA-256 is retained.
`POST /v1/artifacts/provider-output/cancel` accepts exactly the cancellation contract plus that
capability and can cancel an attached in-flight provider task. Records are capped at 1,024 and
ready candidates expire after 15 minutes; duplicate equivalent generation is suppressed for 90
seconds unless the request explicitly names a valid predecessor lifecycle in `regenerate_of`.
Applied candidates remain duplicate-suppressed, so ordinary replay cannot silently create another
paid generation; explicit regeneration creates a new lifecycle instead.

Run 139 gains only an optional, tightly validated `provider_artifact_id` on a replacement
descriptor. Before rebuilding the ZIP, the proxy requires every correlated lifecycle to be
unexpired and in a ready/delivered state and requires its output size/SHA-256 to match that exact
replacement. The full correlation set is then reserved atomically under one server-generated
reservation id. A competing ZIP request cannot reserve any already-reserved lifecycle, and one
invalid member leaves the whole set untouched. The same lifecycle id cannot be reused for two
paths in one request. A failed/interrupted ZIP build releases the reservation to each record's exact
prior ready/delivered state. The path-free ZIP receipt echoes only the ordered
`provider_artifact_ids` correlation list. The lifecycle becomes `applied` only after the correlated
ZIP response body completes streaming, so a disconnected ZIP download does not consume the
candidate irreversibly. Applied ids are non-replayable.

This lifecycle does not create persistence. Process restart intentionally forgets lifecycle
records; the browser must regenerate rather than reconstruct authority from old receipts. No
provider artifact prompt, binary, cancellation secret, or ZIP path is written to the lifecycle
registry or returned by a lifecycle-status document.

### Shared provider artifact lifecycle (Run 145)

Run 145 keeps the lifecycle ephemeral but makes the authority pluggable. `memory` preserves the
Run 144 process-local behavior. `redis` is the shared atomic backend for deployments where
generation, cancellation, and ZIP application can land on different workers or replicas. The
Redis records contain only generation fingerprints/hashes, lifecycle/cancellation digests,
provider/model/generator identity, state/timestamps, and output size/SHA-256. They contain no raw
prompt, generated binary, ZIP path, provider request/response body, task object, or credential.

The Redis implementation uses one cluster hash slot and atomic Lua transitions. Duplicate
suppression and explicit regeneration are shared across workers; the full ZIP provenance set is
reserved as one transaction; competing workers have exactly one reservation winner; interrupted
ZIP delivery releases the reservation; completed delivery commits every member to terminal
`applied`. Old same-fingerprint records use compare-before-delete index cleanup so expiration cannot
remove a newer lifecycle's dedupe index.

Provider generation tasks themselves remain local asyncio objects. Cross-worker cancellation first
changes shared lifecycle state atomically. The owner worker observes that state with a bounded
cancellation watcher and cancels its local task. `attach_task()` also re-checks shared state to close
the cancel-before-attach race. Startup performs an expiry cleanup and each live replica runs a bounded
shared sweeper, so idle records reach their TTL without needing another user request. Shutdown
initializes/closes only local Redis/task resources and never clears shared lifecycle data. If
Redis/configuration is unavailable, provider artifact output fails closed;
`PROVIDER_ARTIFACT_LIFECYCLE_REQUIRE_SHARED=true` additionally forbids falling back to a process-local
authority in horizontally scaled deployments. `/health` exposes only coarse `backend`, `shared`,
`authoritative`, and `ready` facts—never Redis URLs, hosts, identities, key prefixes, or secrets.

The lifecycle does not require Redis persistence: losing this ephemeral state makes existing
candidates unusable and forces regeneration, which is safer than reconstructing authority. The
production release-evidence schema nevertheless requires verified TLS, non-default least-privilege
identity, and replication for the `providerArtifactLifecycle` Redis plane.

### Redis reconnect and chaos gate (Run 146)

Run 146 hardens ambiguous Redis transport outcomes without changing the provider-artifact public
contract. Lifecycle Lua mutations are retry-idempotent for the exact same operation arguments, so a
connection drop after Redis commits but before the client receives the reply can be retried without
creating a second lifecycle or widening a ZIP reservation. Brief lifecycle-read failures are
tolerated by the provider-task cancellation watcher; repeated authority loss cancels local provider
work fail-closed instead of spending outside the shared control plane.

Redis topology is now explicit. `standalone` uses the normal async Redis client. `cluster` uses the
async Redis Cluster client and rejects any database other than `0`; all script keys retain the same
`{provider-artifact}` hash tag. A standalone client is no longer described as sufficient for a Redis
Cluster simply because the keys happen to share a slot.

The Run 146 doctor includes an optional **real redis-server** gate using a tiny test-only RESP client,
so it executes the production Lua text rather than a semantic mock. In Redis-enabled CI make the gate
mandatory with:

```bash
RUN146_REDIS_CHAOS_REQUIRED=1 pytest -q tests/_hf_spaces_proxy/_space/_utils/test__provider_artifact_lifecycle__redis_chaos.py
```

`RUN146_REDIS_SERVER=/path/to/redis-server` may select an explicit Redis 7/8 binary. The live gate
proves single-winner reservation and terminal apply against Redis itself, then restarts the ephemeral
server and verifies that old candidate authority is lost while new work can recover. The normal test
suite skips only these live-server cases when no Redis executable is installed.

### Reproducible standalone + cluster Redis CI (Run 147)

Run 147 promotes the optional Run 146 live Redis check into a portable CI contract without changing
any provider-artifact request, receipt, lifecycle, or ZIP API. The standard-library entrypoint is:

```bash
python -I maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/gate.py ci.run_redis_chaos --mode all
```

The runner refuses to continue unless `redis-server` reports major 7 or 8 and the selected Python
can import `pytest`, `redis`, and `redis.asyncio.cluster.RedisCluster`. It then enables the mandatory
no-skip flags itself. `standalone` executes the real Run 146 Lua/restart gate. `cluster` bootstraps
six loopback Redis processes (three primaries and three replicas), assigns every cluster slot using
a tiny RESP2 test client rather than `redis-cli`, and exercises the production `RedisCluster`
lifecycle path.

The cluster doctor races **two separate OS processes** for one provider-artifact ZIP reservation,
proves exactly one winner, commits terminal `applied`, kills the primary that owns the
`{provider-artifact}` slot, waits for its replica to be promoted, verifies the terminal lifecycle is
still non-replayable, and creates new lifecycle work after failover. This turns the single-slot Lua
assumption, replica promotion path, and reconnect behavior into executable evidence.

`maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/ci/redis-chaos.Dockerfile` makes Redis-major testing reproducible by copying the
server binary from an official Redis bookworm image into an isolated Python test image. Reference
GitHub Actions and CircleCI fragments run the same gate against Redis 7.4.11 and Redis 8.2.9. The
reference containers are read-only, use bounded tmpfs for disposable Redis state, drop Linux
capabilities, and set `no-new-privileges`. See `maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/ci/README.md`.


### Release security

The proxy's release gates (Runs 148-170: signed evidence, promotion,
publication, transparency, witnesses, governance, trust roots, archives,
Merkle authority and hermetic replay) are maintainer tooling. Their guides
and history live in the maintenance plane, in
`maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/README.md`.
