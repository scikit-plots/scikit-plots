# scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/_space/_server.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
#
# scikit-plots/ai  ·  _hf_spaces_proxy/_space/_server.py  v7.9.1
#
# Server-authoritative chat proxy for sphinx-ai-assistant.
#
# WHICH PROVIDER ANSWERS  (_utils/_model_endpoints.py)
# ────────────────────────────────────────────────────
# A site profile lists its model endpoints in order; the first one that has its
# key and serves the model answers. An endpoint only ever receives its own key.
# Endpoints beyond these three are declared in site_profiles.json, with their
# keys in AI_MODEL_TOKEN_* secrets.
#
#   backend      (Path 1)  BACKEND_URL, key BACKEND_AUTH_TOKEN.
#                          The deployment default when set: it serves every site
#                          whose profile lists no endpoints, and no other.
#                          Read timeout: PROXY_TIMEOUT (default 600 s), also for
#                          declared endpoints.
#   model-space  (Path 2)  HF_SPACES_MODEL_URL, key HF_SPACES_AUTH_TOKEN, for
#                          model owners in HF_SPACES_MODEL_NAMESPACES.
#                          CPU inference on a 7B model takes 4-5 minutes.
#                          Read timeout: PATH2_TIMEOUT (default 600 s).
#   huggingface  (Path 3)  HF_BASE, key HF_TOKEN.
#                          Read timeout: PATH3_TIMEOUT (default 120 s).
#
# WHY PER-PATH TIMEOUTS MATTER  (root cause of the "network error" in v4)
# ─────────────────────────────────────────────────────────────────────────
# v4.0.0 used a single PROXY_TIMEOUT=120 s applied to ALL paths.
# The ai-model Space runs a 7B model on CPU basic hardware.  Cold-start
# inference requires ~50 s tokenizer load + ~50 s model load + ~4.5 min
# generation.  Every request to the ai-model Space timed out at 120 s and
# the browser reported "Sorry, something went wrong: network error".
# v5.0.0 fixes this by:
#   1. Raising DEFAULT_PROXY_TIMEOUT from 120 to 600 s.
#   2. Adding per-path timeouts so Path 3 (fast GPU) stays at 120 s
#      while Path 2 (slow CPU) gets the full 600 s.
#   3. Using httpx per-request timeouts so a single shared client
#      serves both fast and slow paths without interference.
#
# ENVIRONMENT VARIABLES  (Space → Settings → Repository secrets)
# ─────────────────────────────────────────────────────────────
#   HF_TOKEN            Required for Path 3 (read/inference). Keep this token
#                       inference-only whenever a separate dataset token exists.
#   HF_DATASET_TOKEN    Preferred persistence token for feedback/contributions.
#                       A fine-grained token scoped to write only the target
#                       dataset repo is recommended; classic Write also works.
#   HF_WRITE_TOKEN      Historical alias for HF_DATASET_TOKEN. Despite the name,
#                       a repo-scoped fine-grained token is valid. Falls back to
#                       HF_TOKEN only for backward-compatible single-token setups.
#   HF_SPACES_MODEL_URL Path 2 destination URL.
#                       Default: https://scikit-plots-ai-model.hf.space/v1/chat/completions
#   HF_SPACES_MODEL_NAMESPACES  Comma-separated owner namespaces for Path 2.
#                       Default: scikit-plots
#   AI_MODEL_TOKEN_*    Secrets of the model endpoints declared in the site
#                       registry, for example AI_MODEL_TOKEN_NEBIUS.
#   BACKEND_URL         The "backend" endpoint (Path 1), for sites that list none.
#   BACKEND_AUTH_TOKEN  Optional bearer token bound only to BACKEND_URL.
#   PROVIDER_ARTIFACT_OPENAI_TOKEN Separate server-only OpenAI token for binary artifact output.
#   PROVIDER_ARTIFACT_IMAGE_URL / _MODEL / _PROVIDER / _TOKEN / _SIZES  An operator-chosen
#                       OpenAI-images-compatible endpoint (adapter 'compatible').
#                       Never inferred/reused from BACKEND_AUTH_TOKEN; unset disables OpenAI output.
#   HF_SPACES_AUTH_TOKEN Optional bearer token bound only to HF_SPACES_MODEL_URL.
#   ALLOWED_MODELS      Comma-separated exact provider model IDs accepted by chat.
#                       Default matches the public models in _example_conf.py.
#   HF_BASE             HF Serverless API base URL.
#                       Default: https://router.huggingface.co
#   DEFAULT_MODEL       Fallback model when request body omits "model".
#                       Default: scikit-plots/Qwen2.5-Coder-7B-Instruct
#   PROXY_TIMEOUT       Path 1 read timeout in seconds.  Default: 600.
#   PATH2_TIMEOUT       Path 2 read timeout in seconds.  Default: 600.
#   PATH3_TIMEOUT       Path 3 read timeout in seconds.  Default: 120.
#   PROXY_CONNECT_TIMEOUT TCP handshake timeout.  Default: 10.
#   PROXY_WRITE_TIMEOUT   Request body upload timeout.  Default: 30.
#   PROXY_POOL_TIMEOUT    Connection pool acquire timeout.  Default: 10.
#   PROXY_PROTOCOL_RETRIES  Retry a pre-output remote protocol/read failure.
#                       Bounded to 0..2; default: 1. LocalProtocolError is not
#                       retried because it indicates a client/request defect.
#   HF_TOKEN_TYPE       Declare the type of HF_TOKEN so startup validation can
#                       enforce principle-of-least-privilege without network calls.
#                       Accepted values: fine-grained | read | write
#                       When absent the proxy applies a length-based heuristic.
#                       Set to "read" when using a classic read token; set to
#                       "fine-grained" for new-style scoped tokens.  Never set
#                       "write" — that triggers a startup WARNING.
#   HF_DATASET_TOKEN    Preferred dataset-persistence token. A fine-grained
#                       token scoped to write the target dataset repo is
#                       recommended. HF_WRITE_TOKEN remains a legacy alias.
#   HF_DATASET_TOKEN_TYPE  fine-grained | read | write. Read is rejected for
#                       persistence; fine-grained repo-write is preferred.
#   HF_WRITE_TOKEN_TYPE Legacy type declaration for HF_WRITE_TOKEN.
#                       Accepted values: fine-grained | read | write.
#   ALLOWED_ORIGINS     Comma-separated exact CORS origins. Additive by default; use ALLOWED_ORIGINS_MODE=replace for downstream sites.
#   ALLOWED_ORIGINS_MODE additive (default) keeps built-in Scikit-plots origins; replace trusts only ALLOWED_ORIGINS.
#   LOCAL_DEV_ORIGINS   Optional comma-separated exact loopback browser origins
#                       for local docs development (for example
#                       http://127.0.0.1:8000). Non-loopback entries are ignored.
#   SITE_PROFILES_FILE  Optional site-profile registry (proxy.site-profiles.v1)
#                       replacing the bundled site_profiles.json; checked at
#                       startup, an invalid file stops the proxy.
#   RECORD_STORAGE_TARGETS  Optional JSON array defining one primary record
#                       store plus mirrors (huggingface/github/gitlab/bitbucket).
#                       Credentials are referenced only through env names with
#                       prefix AI_RECORD_STORAGE_TOKEN_. When absent, legacy
#                       TRAINING_DATASET_REPO + HF_* token settings are used.
#   MAX_BODY_BYTES      Maximum accepted JSON-only chat body size. Default: 10485760.
#   BACKEND_RESOURCE_ADAPTER Provider identity for Path-1 BACKEND_URL raw-resource routing.
#   BACKEND_MODEL_CATALOG  'static' (ALLOWED_MODELS) or 'live' (read BACKEND_URL's /models).
#   BACKEND_MODEL_CATALOG_TTL Seconds between live model-list refreshes (60..86400, 600).
#                       One of openai/anthropic/gemini/huggingface/self_hosted/custom.
#                       Never inferred from model names; default: custom.
#   RESOURCE_MAX_FILE_BYTES Maximum one raw chat resource. Default: 512 MiB.
#   RESOURCE_MAX_TOTAL_BYTES Aggregate raw resources per request. Default: 1 GiB.
#   RESOURCE_MAX_REQUEST_BYTES Entire multipart request ceiling. Default: resource total + 2 MiB.
#   PAID_REQUESTS_PER_DAY Deployment-wide cap on billed backend requests per 24 h. 0 = none.
#   PAID_REQUESTS_REQUIRE_ORIGIN Refuse billed requests without a browser Origin. Default: true.
#   OWN_KEY_ENABLED     Whether readers may use a known provider with their own key.
#                       Default: true. Such requests never use this proxy's budget.
#   PAID_ACCESS_MODE    'window' (default: standby until the owner opens a window) or 'open'.
#   PROXY_ADMIN_TOKEN   Owner secret (>= 32 chars) for /admin/paid-access. Never logged.
#   PAID_ACCESS_MAX_MINUTES / PAID_ACCESS_IDLE_MINUTES  Longest window (240); idle close (0=off).
#   STANDBY_MAX_REQUEST_BYTES Largest chat request read in standby. Default: 1 MiB.
#   ZIP_EDIT_RATE_LIMIT_PER_HOUR Per-IP ZIP edit artifact operations. Default: 20.
#   PROVIDER_ARTIFACT_RATE_LIMIT_PER_HOUR Per-IP provider binary generation operations. Default: 10.
#   PROVIDER_ARTIFACT_OUTPUT_ADAPTERS Comma-separated explicit production binary-output adapters.
#                       Currently: openai, compatible. Default: empty (production output disabled).
#   VIDEO_GENERATION_MODE disabled (default), stub (test-only/no publication),
#                       or upstream (delegate to a real generation service).
#   VIDEO_GENERATION_UPSTREAM_URL Exact HTTPS /v1/video-generations collection
#                       endpoint used only when mode=upstream.
#   VIDEO_GENERATION_UPSTREAM_TOKEN Optional server-only bearer credential bound
#                       only to VIDEO_GENERATION_UPSTREAM_URL. Never browser-visible.
#   VIDEO_GENERATION_TIMEOUT_SECONDS Upstream lifecycle request timeout. Default: 600.
#   VIDEO_GENERATION_RATE_LIMIT_PER_HOUR Per-IP create operations. Default: 12.
#   DOCUMENT_GENERATION_RATE_LIMIT_PER_HOUR Per-IP document operations. Default: 20.
#   VIDEO_GENERATION_STUB_READY_SECONDS Test backend time-to-ready. Default: 3.
#   PROVIDER_ARTIFACT_LIFECYCLE_BACKEND memory (default) or redis. Redis is the shared
#                       atomic lifecycle authority for multi-worker/multi-replica output + ZIP correlation.
#   PROVIDER_ARTIFACT_LIFECYCLE_REDIS_URL Redis/rediss URL used only when lifecycle backend=redis.
#   PROVIDER_ARTIFACT_LIFECYCLE_KEY_PREFIX Shared Redis namespace. Default: sphinx-ai-assistant.
#   PROVIDER_ARTIFACT_LIFECYCLE_REDIS_TOPOLOGY standalone (default) or cluster. Cluster mode
#                       uses redis.asyncio.cluster.RedisCluster and requires database 0.
#   PROVIDER_ARTIFACT_LIFECYCLE_REQUIRE_SHARED Fail provider-output/ZIP provenance closed unless the
#                       lifecycle backend is initialized shared+authoritative.
#   MAX_UPSTREAM_RESPONSE_BYTES Maximum decoded upstream response bytes. Default: 8388608.
#   SHARE_MAX_BODY_BYTES Global Share request/canonical snapshot limit. Default: 512000.
#   SHARE_MAX_ENTRIES   Maximum live in-memory Global Share entries. Default: 256.
#   SHARE_MAX_TOTAL_BYTES Aggregate live Global Share byte budget. Default: 16777216.
#   SHARE_WRITE_TOKEN   Optional server-only create gate for POST /v1/share.
#                       Never bake this into static Sphinx HTML.
#   SHARE_PUBLIC_BASE_URL Optional externally-visible HTTPS base for Share links.
#   SHARE_STORE_BACKEND memory (compatibility), sqlite (restart-durable local),
#                       or redis (shared multi-replica authority).
#   SHARE_STORE_SQLITE_PATH SQLite file used when backend=sqlite.
#   SHARE_STORE_REDIS_URL Redis/rediss URL used when backend=redis.
#   DEPLOYMENT_PROFILE   compat (default) or strict. The hardened container sets
#                       strict, which requires non-root execution, exact CORS,
#                       and verified TLS for every configured Redis control plane.
#   REDIS_REQUIRE_TLS    Require rediss:// + certificate/hostname verification.
#                       Forced true by DEPLOYMENT_PROFILE=strict.
#   REQUIRE_NON_ROOT     Reject startup as UID 0. Forced true by strict profile.
#   SHARE_REQUIRE_DURABLE Fail Share writes closed unless backend reports durable.
#   SHARE_REQUIRE_SHARED Fail Share writes closed unless backend is shared+authoritative.
#   TRUST_X_FORWARDED_FOR Trust leftmost X-Forwarded-For only when a known
#                       ingress proxy strips/overwrites caller-supplied values.
#   RATE_LIMIT_BACKEND local (default) or redis. Redis is the shared atomic
#                       consistency domain for horizontally scaled HF replicas.
#   RATE_LIMIT_REDIS_URL Redis/rediss connection URL used only when backend=redis.
#   RATE_LIMIT_IDENTITY_SECRET >=32-byte server-only HMAC key. Raw client
#                       identities are never written to shared Redis keys.
#   RATE_LIMIT_KEY_PREFIX Optional shared Redis namespace. Default: sphinx-ai-assistant.
#   RATE_LIMIT_REQUIRE_SHARED When true, local rate limiting is rejected and
#                       Redis initialization/runtime failure returns HTTP 503.
#   RATE_LIMIT_REDIS_TIMEOUT_SECONDS Redis operation timeout; clamped 0.25..10 s.
#   CONTRIBUTION_REVIEW_MODE provider-pr (default) or ledger compatibility.
#                       provider-pr stores consented submissions in a native
#                       provider review ref; only merge into the canonical branch
#                       makes them eligible. Invalid explicit values fall back to ledger.
#   AI_LEARN_PUBLICATION_MODE github (default), stub, or disabled. GitHub mode
#                       still fails closed until a server-side dispatch credential
#                       is available. Generate itself never publishes.
#                       Each site publishes to its own target: the site profile's
#                       learn_publication names a code-owned target, optionally
#                       with repository/branch. A site with none cannot publish.
#   AI_LEARN_GITHUB_TOKEN Optional: a key of its own for AI Learn publication. When
#                       unset, AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR publishes too:
#                       one key may serve every repository. Either one needs Actions
#                       write on each publication repository; the startup log
#                       ([LEARN_PUBLICATION_KEY]) names the key in use and them.
#   CONTRIBUTION_REVIEW_TOKEN Optional operator token for API-driven merge/promotion.
#                       Native provider UI merge/close remains the preferred review path.
#   CONTRIBUTION_QUARANTINE_TTL_SECONDS Pending contribution lifetime. Default 86400.
#   CONTRIBUTION_LEDGER_BACKEND memory (default compatibility) or sqlite.
#   CONTRIBUTION_LEDGER_SQLITE_PATH SQLite control-plane file when backend=sqlite.
#   CONTRIBUTION_REQUIRE_DURABLE When true, /v1/contribute fails closed unless a
#                       durable receipt ledger (currently sqlite) is active.

"""
FastAPI reverse proxy for sphinx-ai-assistant (scikit-plots/ai HF Space).

Sends each chat request to one of the calling site's model endpoints, in the
site's own order, with independent read timeouts. Three are built in, and the
site registry may declare more:

* **Path 1** — ``BACKEND_URL``: the default of sites that list no endpoints.
* **Path 2** — Model namespace in ``HF_SPACES_MODEL_NAMESPACES``:
  forward to ``HF_SPACES_MODEL_URL`` (the ``scikit-plots/ai-model`` Space,
  CPU inference — read timeout 600 s by default).
* **Path 3** — Default: HF Serverless Inference API (GPU, read timeout 120 s).

Notes
-----
Developer note — per-path timeouts
    Each :class:`ModelEndpoint` carries its own ``timeout_s``.
    ``_forward`` builds an ``httpx.Timeout`` from it and
    the shared connect/write/pool values, then passes it **per-request**
    so the shared client never imposes a global ceiling.  This means
    concurrent slow (Path 2) and fast (Path 3) requests never block each
    other.

Developer note — shared HTTP client
    A single :class:`httpx.AsyncClient` is created during lifespan and
    shared across all requests.  It is created with ``timeout=None`` so
    all timeout control lives in each request's own ``httpx.Timeout``
    object.  Streaming opens the upstream response with
    ``build_request(..., timeout=...)`` + ``send(..., stream=True)`` before the
    downstream status is committed.  The returned response is always closed
    explicitly, so concurrent SSE requests are safe.

Developer note — explicit error handling
    ``_forward`` catches ``httpx.ReadTimeout``, ``httpx.ConnectTimeout``,
    and ``httpx.RequestError`` individually and returns meaningful JSON
    errors with appropriate HTTP status codes so the browser widget can
    display a useful message instead of a generic "network error".
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import time as _time
import uuid
import weakref
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

# Generic page feedback comes from ``_page_feedback``, the byte-matched mirror
# of the authoritative ``_sphinx_feedback`` backend (a test keeps them equal),
# so a checkout and the image run one copy. It speaks only the current
# page.feedback-request.v2 protocol; there is no telemetry fallback.
from ._page_feedback._contracts import (
    FeedbackConflictError as PageFeedbackConflictError,
)
from ._page_feedback._contracts import (
    FeedbackValidationError as PageFeedbackValidationError,
)
from ._page_feedback._contracts import (
    decode_feedback_request as decode_page_feedback_request,
)
from ._page_feedback._contracts import (
    feedback_request_hash as page_feedback_request_hash,
)
from ._page_feedback._credentials import refusal as credential_refusal
from ._page_feedback._routes import (
    RouteConfigError as PageFeedbackRouteConfigError,
)
from ._page_feedback._routes import (
    load_routes as load_page_feedback_routes,
)
from ._page_feedback._service import (
    PLACE_ENVS as PAGE_FEEDBACK_PLACE_ENVS,
)
from ._page_feedback._service import (
    FeedbackServiceConfigError as PageFeedbackServiceConfigError,
)
from ._page_feedback._service import (
    FeedbackServiceUnavailable as PageFeedbackServiceUnavailable,
)
from ._page_feedback._service import (
    PageFeedbackService,
)
from ._page_feedback._service import (
    load_service_config as load_page_feedback_service_config,
)
from ._providers import (
    AnthropicResourceExecutor,
    CompatibleImageArtifactOutputExecutor,
    GeminiResourceExecutor,
    HuggingFaceResourceExecutor,
    OpenAIProviderArtifactOutputExecutor,
    OpenAIResourceExecutor,
    ProviderArtifactOutputRegistry,
    ProviderExecutorRegistry,
    ProviderRegistry,
    ResourceExecutionError,
    ResourceExecutionSession,
    StubProviderArtifactOutputExecutor,
)
from ._providers.anthropic import (
    official_anthropic_messages_backend,
)
from ._providers.artifact_output import (
    compatible_images_url,
)
from ._providers.gemini import (
    official_gemini_interactions_backend,
)
from ._providers.huggingface import (
    official_huggingface_router_base,
)
from ._providers.openai import official_openai_chat_backend
from ._providers.policy import (
    ModelResourceOverride,
    provider_names,
)
from ._utils._audio_generation import (
    AUDIO_GENERATION_CAPABILITY_VERSION,
    AUDIO_GENERATION_MAX_REQUEST_BYTES,
    AUDIO_GENERATION_REQUEST_CONTRACT,
    GENERATION_JOB_CONTRACT,
    AudioGenerationError,
    AudioGenerationService,
    parse_audio_generation_request,
)
from ._utils._availability import (
    MAX_REFUSAL_BODY_BYTES,
    UNBILLED,
    Refusal,
    RefusalBoard,
    classify_refusal,
    refusal_in,
)
from ._utils._backend_model_catalog import (
    BackendModelCatalog,
    models_url,
)
from ._utils._chat_contract import (
    CHAT_CONTRACT,
    MAX_HISTORY_TOTAL_CHARS,
    MAX_HISTORY_TURN_CHARS,
    MAX_HISTORY_TURNS,
    MAX_WORKING_FILE_CHARS,
    MAX_WORKING_FILE_TOTAL_CHARS,
    MAX_WORKING_FILES,
    SUPPORTED_CHAT_CONTRACTS,
    ChatContractError,
    build_upstream_payload,
    encode_upstream_payload,
    parse_chat_request,
)
from ._utils._contribution_ledger import (
    ContributionLedgerError,
    build_contribution_ledger,
)

# Private service helpers live in the sibling _utils package.
from ._utils._dataset_schema import (
    MAX_CONTRIBUTION_NOTE_CHARS,
    MAX_CONVERSATION_MESSAGE_CHARS,
    MAX_CONVERSATION_MESSAGES,
    MAX_FEEDBACK_LINEAGE_IDS,
    RESERVED_CONSENT_VERSION,
    normalize_contribution_record,
    normalize_contribution_withdrawal_record,
    normalize_feedback_review_record,
)
from ._utils._document_generation import (
    DOCUMENT_GENERATION_CAPABILITY_VERSION,
    DOCUMENT_GENERATION_REQUEST_CONTRACT,
    MAX_DOCUMENT_GENERATION_REQUEST_BYTES,
    DocumentGenerationError,
    build_document_prompt,
    build_document_response,
    extract_text_completion,
    finish_reason_of,
    parse_document_generation_request,
)
from ._utils._generation_catalog import (
    build_generation_catalog,
)
from ._utils._learn_publication import (
    PUBLICATION_RECEIPT_CONTRACT,
    LearnPublicationCredentialError,
    LearnPublicationPolicy,
    LearnPublicationTransportError,
    parse_publication_request,
    policy_for_target,
    publication_request_id,
    unavailable_capability,
    workflow_dispatch_body,
)
from ._utils._learn_publication import (
    capability_document as _learn_publication_capability_document,
)
from ._utils._model_endpoints import (
    ModelEndpoint,
    accepted_models,
    accepted_namespaces,
    build_endpoint,
    candidates,
    narrow,
    routed_models,
    select_endpoint,
)
from ._utils._own_key import (
    KEY_HEADER,
    PROVIDER_HEADER,
    OwnKeyError,
    models_request,
    own_endpoint,
    own_models,
    own_payload,
    own_refusal,
    public_providers,
)
from ._utils._own_key_image import IMAGES
from ._utils._own_key_media import (
    MAX_ANSWER_BYTES,
    MediaMaker,
    OwnKeyMediaError,
    media_refusal,
)
from ._utils._own_key_speech import SPEECH
from ._utils._own_key_video import (
    JOB_ID,
    MAX_VIDEO_ANSWER_BYTES,
    VIDEOS,
    JobInterface,
    job_name,
    job_state,
    storage_url,
)
from ._utils._paid_access import (
    PaidAccessGate,
    PaidAccessSettings,
)
from ._utils._provider_artifact import (
    PROVIDER_ARTIFACT_CONTRACT,
    PROVIDER_ARTIFACT_MAX_OUTPUT_BYTES,
    PROVIDER_ARTIFACT_MAX_PROMPT_CHARS,
    PROVIDER_ARTIFACT_MAX_REQUEST_BYTES,
    PROVIDER_ARTIFACT_RECEIPT_CONTRACT,
    ProviderArtifactError,
    encode_provider_artifact_receipt_header,
    parse_provider_artifact_request,
)
from ._utils._provider_artifact_lifecycle import (
    PROVIDER_ARTIFACT_CANCEL_CONTRACT,
    PROVIDER_ARTIFACT_CANDIDATE_TTL_SECONDS,
    PROVIDER_ARTIFACT_DUPLICATE_WINDOW_SECONDS,
    PROVIDER_ARTIFACT_LIFECYCLE_CONTRACT,
    build_provider_artifact_lifecycle_registry,
)
from ._utils._rate_limit import (
    RateLimitBackendError,
    RedisRateLimiter,
)
from ._utils._resource_contract import resource_summary
from ._utils._resource_transport import (
    DEFAULT_MAX_MULTIPART_BYTES,
    DEFAULT_MAX_RESOURCE_FILE_BYTES,
    DEFAULT_MAX_RESOURCE_TOTAL_BYTES,
    ResourceTransportError,
    ResourceUpload,
    parse_resource_chat_request,
)
from ._utils._share_contract import (
    ShareValidationError,
    canonicalize_share_snapshot,
    generate_edit_token,
    hash_edit_token,
    render_share,
    render_share_viewer_shell,
    sanitize_share_page_url,
    share_artifact_filename,
    valid_share_id,
    validate_share_format,
    verify_edit_token,
)
from ._utils._share_store import (
    ShareStoreError,
    build_share_store,
)
from ._utils._shared_logic import (
    DEFAULT_AI_LEARN_GITHUB_TOKEN_ENVS,
    DEFAULT_AI_LEARN_PUBLICATION_MODE,
    DEFAULT_AI_LEARN_PUBLICATION_RATE_LIMIT_PER_HOUR,
    DEFAULT_AI_LEARN_PUBLICATION_TARGETS,
    DEFAULT_CONTRIBUTION_REVIEW_MODE,
    DEFAULT_HF_BASE,
    DEFAULT_HF_PROVIDER_MODELS,
    DEFAULT_HF_SPACES_MODEL_NAMESPACES,
    DEFAULT_HF_SPACES_MODEL_URL,
    DEFAULT_MAX_BODY_BYTES,
    DEFAULT_MODEL,
    DEFAULT_PATH2_READ_TIMEOUT,
    DEFAULT_PATH3_READ_TIMEOUT,
    DEFAULT_PROXY_TIMEOUT,
    DEFAULT_RECORD_STORAGE_TARGETS,
    PROXY_VERSION,
    _classify_token_type,
    _mask_ip,
    _RedactingFilter,
    _resolve_first_env_value,
    _safe_float,
    _safe_int,
    _validate_credential_destination,
    _validate_env,
    _validate_token_config,
)
from ._utils._site_profiles import (
    DEFAULT_MODEL_POLICY,
    ModelPolicy,
    SiteProfileError,
    SiteRegistry,
    check_references,
    check_route_classes,
    load_site_profiles,
)
from ._utils._status_page import (
    content_security_policy,
    render_status_page,
    settings_report,
    wants_html,
)
from ._utils._storage import (
    StorageConfigError,
    StorageCoordinator,
    StorageWriteError,
    load_storage_targets,
)
from ._utils._stub_model import (
    is_stub_model,
    parse_stub_mode,
    stub_delay_ms,
    stub_modes,
    stub_payload,
    stub_sse_frames,
)
from ._utils._telemetry import PrivacyJsonFormatter
from ._utils._video_generation import (
    VIDEO_GENERATION_ACTIONS,
    VIDEO_GENERATION_CAPABILITY_VERSION,
    VIDEO_GENERATION_JOB_CONTRACT,
    VIDEO_GENERATION_MAX_BODY_BYTES,
    VIDEO_GENERATION_REQUEST_CONTRACT,
    VIDEO_GENERATION_RESULT_PROVIDERS,
    StubVideoGenerationStore,
    VideoGenerationError,
    normalize_video_job,
    normalize_video_upstream_url,
    parse_video_generation_request,
    validate_generation_id,
    validate_idempotency_key,
)
from ._utils._zip_artifact import (
    ZIP_EDIT_CONTRACT,
    ZIP_EDIT_MAX_ENTRY_BYTES,
    ZIP_EDIT_MAX_REPLACEMENT_TOTAL_BYTES,
    ZIP_EDIT_MAX_REQUEST_BYTES,
    ZIP_EDIT_MAX_SOURCE_BYTES,
    ZIP_EDIT_RECEIPT_CONTRACT,
    ZipArtifactError,
    build_zip_edit_artifact,
    encode_zip_edit_receipt_header,
    parse_zip_edit_request,
)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers — placed before configuration so they are available at module scope
# ─────────────────────────────────────────────────────────────────────────────


def _client_ip(request: Request) -> str:
    """Extract the real client IP from the request.

    Parameters
    ----------
    request : fastapi.Request
        Incoming HTTP request.

    Returns
    -------
    str
        Best-effort client IP string; ``"unknown"`` when unavailable.

    Notes
    -----
    Developer: default to the direct ASGI peer address.  A deployment may opt
    into leftmost ``X-Forwarded-For`` only when a known ingress strips and
    overwrites caller-supplied forwarding headers.  The boolean is a trust
    declaration, not a way to make an arbitrary forwarded header trustworthy.
    """
    # Forwarded identity is accepted only when the deployment explicitly says
    # its ingress overwrites the header.  Otherwise a direct caller can forge
    # X-Forwarded-For and rotate rate-limit identities at will.
    if globals().get("TRUST_X_FORWARDED_FOR", False):
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            return xff.split(",")[0].strip()
    if request.client:
        return request.client.host or "unknown"
    return "unknown"


def _opaque_share_request_mode(request: Request) -> str:
    """Classify an opaque-origin Share request as ``read``, ``write`` or ``none``.

    ``Origin: null`` is shared by legitimate ``file://`` pages and hostile
    sandboxed opaque documents, so compatibility is deliberately route/method
    scoped.  Browser preflights are classified using
    ``Access-Control-Request-Method`` rather than the OPTIONS method itself.
    """
    path = request.url.path
    if path != "/v1/share" and not path.startswith("/v1/share/"):
        return "none"
    method = request.method.upper()
    if method == "OPTIONS":
        method = (
            request.headers.get("access-control-request-method", "").strip().upper()
        )
    if path == "/v1/share" and method in {"GET", "HEAD"}:
        return "read"
    if path in {"/v1/share/read", "/v1/share/download"} and method == "POST":
        return "read"
    if path.startswith("/v1/share/") and method in {"GET", "HEAD"}:
        return "read"
    return "write"


def _origin_allowed(  # ruff: ignore[too-many-return-statements]
    request: Request,
) -> bool:
    """Return whether a browser-supplied Origin is allowed for this service.

    Missing Origin is accepted for server-to-server/curl traffic.  Origin is a
    browser abuse boundary only; it is never treated as authentication.

    ``Origin: null`` read compatibility and mutation authority are separate.
    The broad write opt-in never works by itself: read compatibility must also
    be explicitly enabled, and strict deployments reject opaque-origin writes.
    """
    raw_origin = request.headers.get("origin", "").strip()
    if not raw_origin:
        return True
    if raw_origin == "null":
        mode = _opaque_share_request_mode(request)
        if mode == "read":
            return SHARE_ALLOW_OPAQUE_ORIGIN
        if mode == "write":
            return bool(SHARE_ALLOW_OPAQUE_ORIGIN and SHARE_ALLOW_OPAQUE_ORIGIN_WRITE)
        return False
    origin = _normalise_browser_origin(raw_origin)
    if not origin:
        return False
    if _allowed_origins == ["*"] or origin in _allowed_origins:
        return True
    # Same-origin browser requests remain usable even when the public host is
    # reverse-proxied and therefore is not listed in ALLOWED_ORIGINS.
    host = request.headers.get("host", "").strip().lower()
    if host:
        try:
            from urllib.parse import urlsplit  # ruff: ignore[import-outside-top-level]

            parsed = urlsplit(origin)
            if parsed.scheme in {"http", "https"} and parsed.netloc.lower() == host:
                return True
        except ValueError:
            pass
    return False


class _UpstreamResponseTooLarge(  # ruff: ignore[error-suffix-on-exception-name]
    RuntimeError,
):
    """Raised when decoded upstream response bytes exceed the hard application cap."""


def _upstream_declared_length(response: httpx.Response) -> int | None:
    raw = (response.headers.get("content-length") or "").strip()
    if not raw:
        return None
    if not raw.isdigit():
        raise _UpstreamResponseTooLarge("invalid upstream content-length")
    value = int(raw)
    if value < 0:
        raise _UpstreamResponseTooLarge("invalid upstream content-length")
    return value


def _check_upstream_declared_length(
    response: httpx.Response, max_bytes: int | None = None
) -> None:
    limit = MAX_UPSTREAM_RESPONSE_BYTES if max_bytes is None else int(max_bytes)
    declared = _upstream_declared_length(response)
    if declared is not None and declared > limit:
        raise _UpstreamResponseTooLarge("declared upstream response too large")


async def _read_upstream_limited(
    response: httpx.Response, max_bytes: int | None = None
) -> bytes:
    """Read a streamed upstream response with a decoded-byte hard ceiling."""
    limit = MAX_UPSTREAM_RESPONSE_BYTES if max_bytes is None else int(max_bytes)
    _check_upstream_declared_length(response, limit)
    out = bytearray()
    total = 0
    async for chunk in response.aiter_bytes():
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            raise _UpstreamResponseTooLarge("upstream response too large")
        out.extend(chunk)
    return bytes(out)


async def _read_limited_body(
    request: Request, max_bytes: int, label: str = "Request"
) -> bytes:
    """Read an ASGI request incrementally and stop once *max_bytes* is crossed."""
    raw_cl = request.headers.get("content-length")
    if raw_cl not in (None, ""):
        try:
            content_length = int(raw_cl)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400, detail="Invalid Content-Length header."
            ) from exc
        if content_length < 0:
            raise HTTPException(
                status_code=400, detail="Invalid Content-Length header."
            )
        if content_length > max_bytes:
            raise HTTPException(status_code=413, detail=f"{label} body too large.")

    body = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        if len(body) + len(chunk) > max_bytes:
            raise HTTPException(status_code=413, detail=f"{label} body too large.")
        body.extend(chunk)
    return bytes(body)


def _require_browser_origin(request: Request, *, operation: str) -> None:
    """Answer 403 to a request without an ``Origin``, when the owner asks for one."""
    if PAID_REQUESTS_REQUIRE_ORIGIN and not request.headers.get("origin", "").strip():
        logger.warning(
            json.dumps({"event": "paid.origin_required", "operation": operation})
        )
        raise HTTPException(
            status_code=403,
            detail=(
                "This proxy serves its configured sites' browsers only. "
                "Run your own proxy for scripted use; test (stub/...) models stay open."
            ),
            headers={"Cache-Control": "no-store"},
        )


async def _admit_paid_request(request: Request, *, operation: str) -> None:
    """
    Admit one request that is about to reach a real (billed) backend.

    Parameters
    ----------
    request : fastapi.Request
        The incoming request; only its ``Origin`` header is read.
    operation : str
        Bounded label for the log line (``chat``, ``document``, ...).

    Raises
    ------
    fastapi.HTTPException
        403 when :data:`PAID_REQUESTS_REQUIRE_ORIGIN` is set and the request
        carries no ``Origin``; 429 when :data:`PAID_REQUESTS_PER_DAY` is used
        up for the current window; 503 when a configured shared limiter is
        unavailable (fail closed).

    Notes
    -----
    Call it only after stub interception, so test models never count. A
    disallowed browser origin never gets here: :func:`_browser_origin_guard`
    refused it already.
    """
    _require_browser_origin(request, operation=operation)
    if not _PAID_ACCESS.admit(operation):
        raise HTTPException(
            status_code=503,
            detail=(
                "Real models are paused by the site owner (standby); "
                "test (stub/...) models still work."
            ),
            headers={"Retry-After": "900", "Cache-Control": "no-store"},
        )
    if PAID_REQUESTS_PER_DAY <= 0:
        return
    allowed, _count = await _consume_rate_limit(
        _paid_rl,
        _paid_rl_lock,
        _PAID_IDENTITY,
        limit=PAID_REQUESTS_PER_DAY,
        window_seconds=_PAID_WINDOW_SECONDS,
        scope="paid-requests",
    )
    if not allowed:
        logger.warning(
            json.dumps({"event": "paid.budget_exhausted", "operation": operation})
        )
        raise HTTPException(
            status_code=429,
            detail=(
                "This proxy's daily budget for real model requests is used up; "
                "test (stub/...) models still work."
            ),
            headers={"Retry-After": "3600", "Cache-Control": "no-store"},
        )


def _spend_guard_status() -> dict[str, Any]:
    """Public, count-only view of the spend guard for ``/health``."""
    return {
        "daily_cap": PAID_REQUESTS_PER_DAY or None,
        "require_origin": PAID_REQUESTS_REQUIRE_ORIGIN,
        "window_seconds": _PAID_WINDOW_SECONDS,
        "scope": "deployment",
        "access": _PAID_ACCESS.public_status(),
    }


async def _consume_rate_limit(
    store: dict[str, tuple[int, float]],
    lock: asyncio.Lock,
    identity: str,
    *,
    limit: int,
    window_seconds: int = 3600,
    scope: str = "generic",
) -> tuple[bool, int]:
    """Consume one rate slot from the configured control plane.

    ``local`` mode preserves the bounded process-local abuse gate. ``redis``
    mode is fail-closed: a configured shared limiter that is unavailable never
    silently falls back to per-process counters, because that would split one
    advertised quota into independent replica-local windows.
    """
    if RATE_LIMIT_REQUIRE_SHARED and RATE_LIMIT_BACKEND == "local":
        raise HTTPException(
            status_code=503, detail="Shared rate limiter required by deployment policy."
        )
    if RATE_LIMIT_BACKEND != "local":
        if (
            _RATE_LIMIT_CONFIG_ERROR
            or _SHARED_RATE_LIMITER is None
            or not _SHARED_RATE_LIMITER_READY
        ):
            raise HTTPException(
                status_code=503, detail="Shared rate limiter unavailable."
            )
        try:
            allowed, count, _retry_after = await _SHARED_RATE_LIMITER.consume(
                identity, scope=scope, limit=limit, window_seconds=window_seconds
            )
            return allowed, count
        except RateLimitBackendError as exc:
            logger.error(
                "Shared rate limiter failure: code=%s scope=%s", exc.code, scope
            )
            raise HTTPException(
                status_code=503, detail="Shared rate limiter unavailable."
            ) from exc

    now = _time.time()
    async with lock:
        cutoff = now - window_seconds
        stale = [key for key, (_count, started) in store.items() if started <= cutoff]
        for key in stale:
            store.pop(key, None)

        if identity not in store and len(store) >= _MAX_RL_ENTRIES:
            # Fail closed rather than adding another attacker-controlled key.
            return False, 0

        count, window_start = store.get(identity, (0, now))
        if now - window_start >= window_seconds:
            count, window_start = 0, now
        count += 1
        store[identity] = (count, window_start)
        return count <= limit, count


#: One lock for each review that is being changed. It is gone when nobody holds it.
_REVIEW_CHANGE_LOCKS: weakref.WeakValueDictionary[str, asyncio.Lock] = (
    weakref.WeakValueDictionary()
)


def _one_change_at_a_time(
    handler: Callable[[str, Request], Awaitable[JSONResponse]],
) -> Callable[[str, Request], Awaitable[JSONResponse]]:
    """
    Let the changes of one review follow each other.

    Parameters
    ----------
    handler : callable
        Route handler that changes the review of a receipt.

    Returns
    -------
    callable
        The same handler; a second change of the same receipt waits for the first.

    Notes
    -----
    **Developer note** -- A change is judged by the revision that is stored, so
    that revision must not move while the change is on its way. Only changes wait
    here: reading the state and withdrawing never do.
    """

    @functools.wraps(handler)
    async def change(receipt_id: str, request: Request) -> JSONResponse:
        lock = _REVIEW_CHANGE_LOCKS.setdefault(
            f"{handler.__name__}:{receipt_id}", asyncio.Lock()
        )
        async with lock:
            return await handler(receipt_id, request)

    return change


def _next_review_revision(operation: Mapping[str, Any]) -> int:
    """
    Return the revision that a new text of an open review will have.

    Parameters
    ----------
    operation : mapping
        The ``operation`` of the ledger entry; it holds the current revision.

    Returns
    -------
    int
        The current revision plus one.

    Raises
    ------
    fastapi.HTTPException
        429 when the review has ``REVIEW_MAX_REVISIONS`` revisions.

    Notes
    -----
    **Developer note** -- The answer is never 409: the page takes that for a
    review that was closed and drops the receipt, and with the receipt the
    reader loses the way to withdraw.
    """
    revision = max(1, int(operation.get("reviewRevision") or 1)) + 1
    if revision > REVIEW_MAX_REVISIONS:
        raise HTTPException(
            status_code=429,
            detail=(
                "This review has its largest number of revisions. "
                "It can still be withdrawn."
            ),
        )
    return revision


def _hf_space_public_base() -> str:
    """Return the deployment-owned public HF Space origin, if available.

    Hugging Face injects ``SPACE_HOST`` into Spaces.  Treat it as a hostname,
    never as a free-form URL, and accept only the platform ``*.hf.space``
    namespace.  This lets a Docker Space whose ASGI scope is internally HTTP
    mint the externally correct HTTPS Share URL without trusting caller-supplied
    forwarding headers.
    """
    raw = str(SPACE_HOST or "").strip().lower().rstrip(".")
    if not raw or any(ch in raw for ch in ("/", "\\", "?", "#", "@")) or ":" in raw:
        return ""
    if not raw.endswith(".hf.space") or raw == ".hf.space":
        return ""
    return f"https://{raw}"


def _share_public_base(request: Request) -> str:
    """Return the externally safe base URL used in public Share links.

    Precedence is explicit operator configuration, then Hugging Face's
    deployment-owned ``SPACE_HOST``, then the ASGI request base.  An explicit
    HTTP URL is upgraded only when it names this same HF Space; arbitrary
    remote HTTP bases remain an error.
    """
    space_base = _hf_space_public_base()
    candidate = SHARE_PUBLIC_BASE_URL or space_base or str(request.base_url)
    safe = sanitize_share_page_url(candidate).rstrip("/")
    if not safe:
        raise HTTPException(status_code=500, detail="Share public base URL is invalid.")

    if safe.startswith("http://"):
        from urllib.parse import (  # ruff: ignore[import-outside-top-level]
            urlsplit,
            urlunsplit,
        )

        parsed = urlsplit(safe)
        host = (parsed.hostname or "").lower()
        if host in {"localhost", "127.0.0.1", "::1"}:
            return safe

        # Common HF Docker deployment mistake: SHARE_PUBLIC_BASE_URL was set to
        # the public Space hostname but with http:// because the internal
        # container listener is HTTP.  SPACE_HOST is deployment-owned evidence
        # that the same hostname is externally HTTPS, so upgrade only this exact
        # case instead of trusting X-Forwarded-* from arbitrary callers.
        if space_base and host == space_base.removeprefix("https://"):
            return urlunsplit(("https", parsed.netloc, parsed.path, "", "")).rstrip("/")

        raise HTTPException(
            status_code=500, detail="Share public base URL must use HTTPS."
        )
    return safe


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────


# Privacy-safe structured formatter shared with the direct model service.
# Exception tracebacks are reduced to bounded filename/function/line metadata
# and all messages pass the same high-confidence secret/URL redactor.
_handler = logging.StreamHandler()
_handler.setFormatter(PrivacyJsonFormatter())
_handler.addFilter(_RedactingFilter())
logging.root.handlers = [_handler]
logging.root.setLevel(logging.INFO)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration — read once at module import, never at request time
# ─────────────────────────────────────────────────────────────────────────────

#: Explicit custom backend URL (Path 1).
BACKEND_URL: str = os.environ.get("BACKEND_URL", "").strip()

#: Resource adapter used only when Path 1 (BACKEND_URL) wins. Provider identity
#: must come from the configured upstream path, never from the model namespace.
BACKEND_RESOURCE_ADAPTER: str = (
    os.environ.get("BACKEND_RESOURCE_ADAPTER", "custom").strip().lower() or "custom"
)
if BACKEND_RESOURCE_ADAPTER not in set(provider_names()):
    raise RuntimeError("BACKEND_RESOURCE_ADAPTER is not a supported resource adapter")


_raw_provider_artifact_output_adapters = tuple(
    dict.fromkeys(
        row.strip().lower()
        for row in os.environ.get("PROVIDER_ARTIFACT_OUTPUT_ADAPTERS", "").split(",")
        if row.strip()
    )
)
_unsupported_provider_artifact_output_adapters = set(
    _raw_provider_artifact_output_adapters
) - {"openai", "compatible"}
if _unsupported_provider_artifact_output_adapters:
    raise RuntimeError(
        "PROVIDER_ARTIFACT_OUTPUT_ADAPTERS contains an unsupported output adapter"
    )
PROVIDER_ARTIFACT_OUTPUT_ADAPTERS: tuple[str, ...] = (
    _raw_provider_artifact_output_adapters
)

#: Dedicated Path-1 bearer token. Never reuse HF_TOKEN for custom backends.
BACKEND_AUTH_TOKEN: str = os.environ.get("BACKEND_AUTH_TOKEN", "").strip()
PROVIDER_ARTIFACT_OPENAI_TOKEN: str = os.environ.get(
    "PROVIDER_ARTIFACT_OPENAI_TOKEN", ""
).strip()

#: An operator-chosen OpenAI-images-compatible endpoint (output adapter
#: ``compatible``): a hosted service or a model the operator deploys. The URL is
#: the full ``.../images/generations`` route, https, never a private address; the
#: token is a server-held secret. Validated here so a bad value stops startup.
PROVIDER_ARTIFACT_IMAGE_URL: str = os.environ.get(
    "PROVIDER_ARTIFACT_IMAGE_URL", ""
).strip()
PROVIDER_ARTIFACT_IMAGE_MODEL: str = os.environ.get(
    "PROVIDER_ARTIFACT_IMAGE_MODEL", ""
).strip()
PROVIDER_ARTIFACT_IMAGE_PROVIDER: str = (
    os.environ.get("PROVIDER_ARTIFACT_IMAGE_PROVIDER", "custom").strip().lower()
    or "custom"
)
PROVIDER_ARTIFACT_IMAGE_TOKEN: str = os.environ.get(
    "PROVIDER_ARTIFACT_IMAGE_TOKEN", ""
).strip()
PROVIDER_ARTIFACT_IMAGE_SIZES: tuple[str, ...] = tuple(
    s.strip()
    for s in os.environ.get("PROVIDER_ARTIFACT_IMAGE_SIZES", "1024x1024").split(",")
    if s.strip()
)
#: Explicit opt-in for a local or intranet image endpoint (localhost, private
#: addresses, plain http to those or to single-label intranet names). Link-local
#: and reserved addresses stay refused.
PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE: bool = os.environ.get(
    "PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE", "false"
).strip().lower() in ("true", "1", "yes")
if "compatible" in PROVIDER_ARTIFACT_OUTPUT_ADAPTERS:
    try:
        compatible_images_url(
            PROVIDER_ARTIFACT_IMAGE_URL,
            allow_private=PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE,
        )
    except ValueError as exc:
        raise RuntimeError(f"PROVIDER_ARTIFACT_IMAGE_URL: {exc}") from None
    if not PROVIDER_ARTIFACT_IMAGE_MODEL:
        raise RuntimeError(
            "PROVIDER_ARTIFACT_IMAGE_MODEL is required for the compatible image adapter"
        )

PROVIDER_ARTIFACT_LIFECYCLE_BACKEND: str = (
    os.environ.get("PROVIDER_ARTIFACT_LIFECYCLE_BACKEND", "memory").strip().lower()
    or "memory"
)
PROVIDER_ARTIFACT_LIFECYCLE_REDIS_URL: str = os.environ.get(
    "PROVIDER_ARTIFACT_LIFECYCLE_REDIS_URL", ""
).strip()
PROVIDER_ARTIFACT_LIFECYCLE_KEY_PREFIX: str = (
    os.environ.get(
        "PROVIDER_ARTIFACT_LIFECYCLE_KEY_PREFIX", "sphinx-ai-assistant"
    ).strip()
    or "sphinx-ai-assistant"
)
try:
    _raw_provider_artifact_lifecycle_redis_timeout = float(
        os.environ.get("PROVIDER_ARTIFACT_LIFECYCLE_REDIS_TIMEOUT_SECONDS", "2") or 2
    )
except (TypeError, ValueError):
    _raw_provider_artifact_lifecycle_redis_timeout = 2.0
PROVIDER_ARTIFACT_LIFECYCLE_REDIS_TIMEOUT_SECONDS: float = max(
    0.25, min(10.0, _raw_provider_artifact_lifecycle_redis_timeout)
)
PROVIDER_ARTIFACT_LIFECYCLE_REQUIRE_SHARED: bool = os.environ.get(
    "PROVIDER_ARTIFACT_LIFECYCLE_REQUIRE_SHARED", "false"
).strip().lower() in ("true", "1", "yes")
PROVIDER_ARTIFACT_LIFECYCLE_REDIS_TOPOLOGY: str = (
    os.environ.get("PROVIDER_ARTIFACT_LIFECYCLE_REDIS_TOPOLOGY", "standalone")
    .strip()
    .lower()
    or "standalone"
)
if PROVIDER_ARTIFACT_LIFECYCLE_REDIS_TOPOLOGY not in {"standalone", "cluster"}:
    raise RuntimeError(
        "PROVIDER_ARTIFACT_LIFECYCLE_REDIS_TOPOLOGY must be standalone or cluster"
    )

#: Dedicated Path-2 bearer token bound to HF_SPACES_MODEL_URL.
HF_SPACES_AUTH_TOKEN: str = os.environ.get("HF_SPACES_AUTH_TOKEN", "").strip()

#: HuggingFace API token for **inference** (read-only).
#: Required for Path 3 (HF Serverless API). Never used for Paths 1 or 2.
#: Use a read-only / ``inference-api``-scoped fine-grained token here.
#: This token is forwarded to upstream model backends and must not carry
#: unnecessary write permission — see ``HF_WRITE_TOKEN`` below.
HF_TOKEN: str = os.environ.get("HF_TOKEN", "").strip()

#: Historical HuggingFace dataset-token alias. New deployments should prefer
#: ``HF_DATASET_TOKEN`` below. Despite this variable's old name, a repo-scoped
#: fine-grained token is valid and preferred; a classic ``write`` token is not
#: required.
#:
#: Separation of concerns (principle of least privilege):
#:
#: * ``HF_TOKEN``         — read / inference-api scope.
#:                          Injected into upstream inference requests.
#: * ``HF_DATASET_TOKEN`` — dataset-repo write capability only (preferred).
#: * ``HF_WRITE_TOKEN``   — backward-compatible alias for dataset writes.
#:
#: How to create each token on HuggingFace
#: ----------------------------------------
#: Go to ``https://huggingface.co/settings/tokens`` → **New token**:
#:
#: Read token (``HF_TOKEN``)
#:   Type: Fine-grained
#:   Permissions: ``Make calls to the serverless Inference API``
#:   (Do NOT grant any repo write access)
#:
#: Dataset token (``HF_DATASET_TOKEN``; preferred)
#:   Type: Fine-grained
#:   Permissions: ``Write access`` scoped to
#:   ``scikit-plots/ai-assistant-contributions`` (or your dataset repo)
#:   (Do NOT grant Inference API access — not needed for writes)
#:
#: Classic tokens (legacy, less secure than fine-grained):
#:   ``read`` role  → ``HF_TOKEN``       (inference only)
#:   ``write`` role → ``HF_DATASET_TOKEN`` or legacy ``HF_WRITE_TOKEN``
#:
#: Fallback behaviour
#: ------------------
#: If the preferred ``HF_DATASET_TOKEN`` is absent, the proxy tries legacy
#: ``HF_WRITE_TOKEN`` and finally ``HF_TOKEN`` so existing deployments remain
#: compatible.
HF_WRITE_TOKEN: str = os.environ.get("HF_WRITE_TOKEN", "").strip()

#: Preferred neutral dataset-persistence secret. Unlike the historical name
#: ``HF_WRITE_TOKEN``, this does not imply the classic Hugging Face ``write``
#: role: a repo-scoped fine-grained token is preferred for production.
HF_DATASET_TOKEN_EXPLICIT: str = os.environ.get("HF_DATASET_TOKEN", "").strip()

#: Effective token used **only** for HuggingFace dataset write operations.
#: Priority: HF_DATASET_TOKEN (preferred) -> HF_WRITE_TOKEN (legacy alias) ->
#: HF_TOKEN (single-token compatibility fallback). Never forward this token to
#: model inference backends.
HF_DATASET_TOKEN: str = HF_DATASET_TOKEN_EXPLICIT or HF_WRITE_TOKEN or HF_TOKEN

#: Classified type for HF_TOKEN — used by startup validation and log output.
#:
#: Source priority:
#:   1. Explicit ``HF_TOKEN_TYPE`` env var (``fine-grained`` | ``read`` | ``write``).
#:   2. Length-based heuristic: tokens ≥ 52 chars are classified ``"fine-grained"``;
#:      shorter classic tokens that cannot be distinguished return ``"unknown"``.
#:
#: Set ``HF_TOKEN_TYPE=read`` or ``HF_TOKEN_TYPE=fine-grained`` in Space secrets
#: to enable accurate least-privilege startup warnings.
HF_TOKEN_TYPE: str = _classify_token_type(
    HF_TOKEN,
    declared_type=os.environ.get("HF_TOKEN_TYPE"),
)

#: Classified type for HF_WRITE_TOKEN.
#: Source priority mirrors HF_TOKEN_TYPE above.
#: Accepted values: ``"fine-grained"``, ``"write"``.
#: Returns ``"unknown"`` when the token is absent or type cannot be inferred.
HF_WRITE_TOKEN_TYPE: str = _classify_token_type(
    HF_WRITE_TOKEN,
    declared_type=os.environ.get("HF_WRITE_TOKEN_TYPE"),
)

#: Classified type for the effective dataset token.
#: ``HF_DATASET_TOKEN_TYPE`` is preferred when HF_DATASET_TOKEN is set; legacy
#: aliases inherit their existing type declaration.
HF_DATASET_TOKEN_TYPE: str = (
    _classify_token_type(
        HF_DATASET_TOKEN_EXPLICIT,
        declared_type=os.environ.get("HF_DATASET_TOKEN_TYPE"),
    )
    if HF_DATASET_TOKEN_EXPLICIT
    else (HF_WRITE_TOKEN_TYPE if HF_WRITE_TOKEN else HF_TOKEN_TYPE)
)

#: HF Serverless Inference API base URL (no trailing slash).
HF_BASE: str = os.environ.get("HF_BASE", DEFAULT_HF_BASE).rstrip("/")

#: Exact additional Path-3 Chat Completion VLMs allowed to receive raw raster
#: images through the reviewed HF VLM executor.  This is an exact allowlist;
#: provider/model-name heuristics never grant image authority.
HF_RESOURCE_VLM_MODELS: tuple[str, ...] = tuple(
    row.strip()
    for row in os.environ.get("HF_RESOURCE_VLM_MODELS", "").split(",")
    if row.strip()
)
HF_RESOURCE_ASR_MODELS: tuple[str, ...] = tuple(
    row.strip()
    for row in os.environ.get("HF_RESOURCE_ASR_MODELS", "").split(",")
    if row.strip()
)
if set(HF_RESOURCE_VLM_MODELS) & set(HF_RESOURCE_ASR_MODELS):
    raise RuntimeError(
        "HF_RESOURCE_VLM_MODELS and HF_RESOURCE_ASR_MODELS must not overlap"
    )

#: Fallback model when request body omits ``model``.
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

#: Path 2 destination URL — the custom ai-model HF Space.
HF_SPACES_MODEL_URL: str = os.environ.get(
    "HF_SPACES_MODEL_URL", DEFAULT_HF_SPACES_MODEL_URL
).strip()

#: Parsed model owner namespaces routed to HF_SPACES_MODEL_URL (Path 2).
_raw_namespaces: str = os.environ.get(
    "HF_SPACES_MODEL_NAMESPACES",
    ",".join(DEFAULT_HF_SPACES_MODEL_NAMESPACES),
)
HF_SPACES_MODEL_NAMESPACES: tuple[str, ...] = (
    tuple(ns.strip() for ns in _raw_namespaces.split(",") if ns.strip())
    or DEFAULT_HF_SPACES_MODEL_NAMESPACES
)

#: Exact provider models this proxy will route. Namespaced Path-2 models are
#: separately allowed by HF_SPACES_MODEL_NAMESPACES.
_DEFAULT_ALLOWED_MODELS: tuple[str, ...] = tuple(
    dict.fromkeys((DEFAULT_MODEL, *DEFAULT_HF_PROVIDER_MODELS))
)
_raw_allowed_models = os.environ.get(
    "ALLOWED_MODELS", ",".join(_DEFAULT_ALLOWED_MODELS)
)
ALLOWED_MODELS: tuple[str, ...] = (
    tuple(dict.fromkeys(m.strip() for m in _raw_allowed_models.split(",") if m.strip()))
    or _DEFAULT_ALLOWED_MODELS
)

#: Where Path 1's accepted models come from. ``static``: ALLOWED_MODELS.
#: ``live``: the backend's own ``/models`` list, read with BACKEND_AUTH_TOKEN and
#: refreshed every BACKEND_MODEL_CATALOG_TTL seconds; an explicit ALLOWED_MODELS
#: then narrows it. Hosted catalogs change often, so a fixed list goes stale.
BACKEND_MODEL_CATALOG: str = (
    os.environ.get("BACKEND_MODEL_CATALOG", "static").strip().lower() or "static"
)
if BACKEND_MODEL_CATALOG not in ("static", "live"):
    raise RuntimeError("BACKEND_MODEL_CATALOG must be 'static' or 'live'")
_BACKEND_MODELS_URL = (
    models_url(BACKEND_URL) if BACKEND_MODEL_CATALOG == "live" else None
)
if BACKEND_MODEL_CATALOG == "live" and not _BACKEND_MODELS_URL:
    raise RuntimeError(
        "BACKEND_MODEL_CATALOG=live needs BACKEND_URL ending in /chat/completions"
    )
BACKEND_MODEL_CATALOG_TTL: int = max(
    60, min(_safe_int(os.environ.get("BACKEND_MODEL_CATALOG_TTL"), 600), 86400)
)
_BACKEND_MODELS: BackendModelCatalog | None = (
    BackendModelCatalog(
        url=_BACKEND_MODELS_URL,
        token=BACKEND_AUTH_TOKEN,
        ttl_s=BACKEND_MODEL_CATALOG_TTL,
        restrict=ALLOWED_MODELS if "ALLOWED_MODELS" in os.environ else None,
    )
    if _BACKEND_MODELS_URL
    else None
)


#: Hugging Face's own list of the chat models it serves now. It narrows the
#: allowed models, so one it retires disappears instead of failing each reader.
_HF_MODELS: BackendModelCatalog | None = (
    BackendModelCatalog(
        url=f"{HF_BASE.rstrip('/')}/v1/models",
        token=HF_TOKEN,
        ttl_s=BACKEND_MODEL_CATALOG_TTL,
        restrict={
            m.split(":", 1)[0] for m in (*ALLOWED_MODELS, *_DEFAULT_ALLOWED_MODELS)
        },
    )
    if HF_TOKEN and official_huggingface_router_base(HF_BASE)
    else None
)

#: What providers and publication destinations refused a moment ago.
_REFUSALS = RefusalBoard()


def _refusal_reason(endpoint: ModelEndpoint, model: str) -> str | None:
    """Return why *endpoint* would refuse *model* now, or None."""
    return _REFUSALS.reason(("endpoint", endpoint.id)) or _REFUSALS.reason(
        ("model", endpoint.id, model)
    )


def _pick_endpoint(
    endpoints: Sequence[ModelEndpoint], model: str
) -> ModelEndpoint | None:
    """Return the endpoint to use for *model*, past ones that just refused it."""
    return select_endpoint(
        endpoints, model, refused=lambda e, m: _refusal_reason(e, m) is not None
    )


#: Most models of one provider in the reader's choice.
MAX_CHOICE_MODELS = 64


def _model_policy(headers: Mapping[str, str]) -> ModelPolicy:
    """
    Return how the calling site chooses a model and its provider.

    ``DEFAULT_MODEL`` is the default of sites without an order of their own.
    A site that lists its ``endpoints`` starts with the first one that can
    answer; otherwise one variable of the whole Space would send every site to
    the provider that they list last.
    """
    profile = SITE_REGISTRY.profile_for_origin(headers.get("origin") or "")
    policy = DEFAULT_MODEL_POLICY if profile is None else profile.models
    if policy.default or (profile is not None and profile.endpoints is not None):
        return policy
    return replace(policy, default=DEFAULT_MODEL)


def _route_of(
    headers: Mapping[str, str], requested: str
) -> tuple[tuple[ModelEndpoint, ...], str]:
    """
    Return who may answer *requested* for the calling site.

    Parameters
    ----------
    headers : mapping of str to str
        The request headers; only ``Origin`` is read.
    requested : str
        ``model`` or ``model@endpoint``.

    Returns
    -------
    tuple of (tuple of ModelEndpoint, str)
        The endpoints, and the provider's own model id.
    """
    endpoints = _site_endpoints(headers)
    if not _model_policy(headers).reader_chooses_provider:
        return endpoints, requested
    return narrow(endpoints, requested)


def _allowed_requests(headers: Mapping[str, str]) -> tuple[str, ...]:
    """Return every model, and ``model@endpoint``, the calling site may name."""
    endpoints = _site_endpoints(headers)
    if not _model_policy(headers).reader_chooses_provider:
        return accepted_models(endpoints)
    return (*accepted_models(endpoints), *routed_models(endpoints))


async def _ask(
    endpoints: Sequence[ModelEndpoint],
    model: str,
    send: Callable[[ModelEndpoint], Awaitable[Response]],
    *,
    fallback: bool,
) -> Response:
    """
    Ask for one answer, past providers that refuse without charging.

    Parameters
    ----------
    endpoints : sequence of ModelEndpoint
        Who may answer, in the site's order.
    model : str
        The provider's own model id: the same for every provider asked.
    send : callable
        Sends the request to one endpoint.
    fallback : bool
        Whether a second provider may be asked at all.

    Returns
    -------
    fastapi.Response
        The first answer that is not such a refusal; else the first refusal,
        because it is the one of the provider the site prefers.

    Raises
    ------
    ChatContractError
        If no endpoint serves the model.
    """
    asked = candidates(
        endpoints, model, refused=lambda e, m: _refusal_reason(e, m) is not None
    )
    if not asked:
        raise ChatContractError("requested model is not allowed by this proxy")
    first: Response | None = None
    for endpoint in asked if fallback else asked[:1]:
        response = await send(endpoint)
        refusal = refusal_in(getattr(response, "body", None))
        if refusal is None or refusal.code not in UNBILLED:
            response.headers["X-AI-Answered-By"] = endpoint.id
            return response
        first = first or response
    return first


def _note_answer(endpoint: ModelEndpoint, model: str) -> None:
    """Forget what *endpoint* refused: it has just answered for *model*."""
    _REFUSALS.forget(("endpoint", endpoint.id), ("model", endpoint.id, model))


async def _note_refusal(
    upstream: httpx.Response,
    endpoint: ModelEndpoint,
    model: str,
    classify: Callable[[int, bytes], Refusal] | None = None,
) -> Refusal:
    """
    Classify a refusal, remember it when it will repeat, and tell the owner.

    Parameters
    ----------
    upstream : httpx.Response
        The open, unread, non-success answer. The caller closes it.
    endpoint : ModelEndpoint
        Who refused.
    model : str
        The requested model id.
    classify : callable, optional
        What reads the refusal; by default the one for the endpoint's chat.

    Returns
    -------
    Refusal
    """
    head = b""
    if upstream.status_code in {400, 422} or endpoint.any_model:
        try:
            async for chunk in upstream.aiter_bytes():
                head += chunk
                if len(head) >= MAX_REFUSAL_BODY_BYTES:
                    break
        except httpx.HTTPError:
            head = b""
    if classify is None:
        classify = own_refusal if endpoint.any_model else classify_refusal
    refusal = classify(upstream.status_code, head[:MAX_REFUSAL_BODY_BYTES])
    if refusal.scope is not None and refusal.reason is not None:
        key = (
            ("endpoint", endpoint.id)
            if refusal.scope == "endpoint"
            else ("model", endpoint.id, model)
        )
        _REFUSALS.note(key, refusal.reason)
    logger.warning(
        "AI proxy [%s]: endpoint=%s model=%s status=%d%s",
        refusal.code,
        endpoint.id,
        model,
        upstream.status_code,
        f" ({refusal.reason})" if refusal.reason else "",
    )
    return refusal


def _builtin_endpoints() -> dict[str, ModelEndpoint]:
    """
    Return the environment-configured model endpoints, by id.

    Returns
    -------
    dict of str to ModelEndpoint
        ``backend``, ``model-space`` and ``huggingface``. One whose address is
        not configured accepts nothing.

    Notes
    -----
    **Developer note** -- ``ALLOWED_MODELS`` describes the deployment default:
    ``BACKEND_URL`` when it is set, otherwise the Hugging Face endpoints. With
    ``BACKEND_URL`` set, the Hugging Face endpoints a site profile may still
    name keep the shipped model list.
    """
    namespaces = HF_SPACES_MODEL_NAMESPACES
    hf_models = _DEFAULT_ALLOWED_MODELS if BACKEND_URL else ALLOWED_MODELS
    space_models = (
        tuple(m for m in hf_models if m.split("/", 1)[0] in namespaces)
        if HF_SPACES_MODEL_URL
        else ()
    )
    return {
        "backend": ModelEndpoint(
            id="backend",
            provider=BACKEND_RESOURCE_ADAPTER,
            url=BACKEND_URL,
            timeout_s=_proxy_timeout_secs,
            token=BACKEND_AUTH_TOKEN,
            # With a live list, only that list counts (fail closed).
            static_models=(
                ALLOWED_MODELS if BACKEND_URL and _BACKEND_MODELS is None else ()
            ),
            catalog=_BACKEND_MODELS,
            namespaces=namespaces if BACKEND_URL else (),
            # The Hugging Face executor holds HF_TOKEN and its own address, so
            # it never acts for a custom backend that carries the same name.
            executor=(
                None
                if BACKEND_RESOURCE_ADAPTER == "huggingface"
                else BACKEND_RESOURCE_ADAPTER
            ),
            ready=bool(BACKEND_URL),
        ),
        "huggingface": ModelEndpoint(
            id="huggingface",
            provider="huggingface",
            url=f"{HF_BASE.rstrip('/')}/v1/chat/completions",
            timeout_s=_path3_timeout_secs,
            token=HF_TOKEN,
            static_models=tuple(m for m in hf_models if m not in space_models),
            catalog=_HF_MODELS,
            executor="huggingface",
            ready=bool(HF_TOKEN),
        ),
        "model-space": ModelEndpoint(
            id="model-space",
            provider="self_hosted",
            url=HF_SPACES_MODEL_URL,
            timeout_s=_path2_timeout_secs,
            token=HF_SPACES_AUTH_TOKEN,
            static_models=space_models,
            namespaces=namespaces if HF_SPACES_MODEL_URL else (),
            relays_contract=True,
            ready=bool(HF_SPACES_MODEL_URL),
        ),
    }


def _default_endpoints() -> tuple[ModelEndpoint, ...]:
    """Return the endpoints of a caller whose site names none."""
    builtin = _builtin_endpoints()
    if BACKEND_URL:
        return (builtin["backend"],)
    return (builtin["huggingface"], builtin["model-space"])


def _site_endpoints(headers: Mapping[str, str]) -> tuple[ModelEndpoint, ...]:
    """
    Return the model endpoints of the calling site, in its order.

    Parameters
    ----------
    headers : mapping of str to str
        The request headers; only ``Origin`` is read.

    Returns
    -------
    tuple of ModelEndpoint
        The deployment default for an origin without a profile, a profile
        without ``endpoints`` and a request without an ``Origin``.
    """
    profile = SITE_REGISTRY.profile_for_origin(headers.get("origin") or "")
    if profile is None or profile.endpoints is None:
        return _default_endpoints()
    known = {**DECLARED_ENDPOINTS, **_builtin_endpoints()}
    return tuple(known[endpoint_id] for endpoint_id in profile.endpoints)


def _default_model(
    endpoints: Sequence[ModelEndpoint], policy: ModelPolicy = DEFAULT_MODEL_POLICY
) -> str:
    """
    Return the model used when a request names none.

    Parameters
    ----------
    endpoints : sequence of ModelEndpoint
        The calling site's model endpoints.
    policy : ModelPolicy, optional
        The calling site's choice.

    Returns
    -------
    str
        The policy's default when it can answer now; otherwise the first
        model, in the site's order of providers, that can; or an empty string.
    """
    if policy.default:
        own, model = narrow(endpoints, policy.default)
        chosen = _pick_endpoint(own, model)
        if chosen is not None and _refusal_reason(chosen, model) is None:
            return policy.default
    ready = accepted_models([e for e in endpoints if e.ready])
    return next(
        (
            m
            for m in ready
            if (e := _pick_endpoint(endpoints, m)) is not None
            and _refusal_reason(e, m) is None
        ),
        ready[0] if ready else "",
    )


def _endpoint_for_model(
    model: str, endpoints: Sequence[ModelEndpoint]
) -> ModelEndpoint:
    """Return the endpoint that answers for *model*, or refuse the request."""
    endpoint = _pick_endpoint(endpoints, model)
    if endpoint is None:
        raise ChatContractError("requested model is not allowed by this proxy")
    return endpoint


#: AI Learn reviewed-publication transport. GitHub is the default transport.
#: Destinations are per site (see ``AI_LEARN_SITE_POLICIES``) and server-owned:
#: repository, workflow, branch, subtree and credential never come from a
#: browser request.
AI_LEARN_PUBLICATION_MODE: str = (
    os.environ.get("AI_LEARN_PUBLICATION_MODE", DEFAULT_AI_LEARN_PUBLICATION_MODE)
    .strip()
    .lower()
    or DEFAULT_AI_LEARN_PUBLICATION_MODE
)

#: Environment variables that once set the single publication destination.
#: Several sites now publish to several repositories, so each would be
#: ambiguous; one left set stops startup with the replacement named.
REMOVED_AI_LEARN_DESTINATION_ENVS: tuple[str, ...] = (
    "AI_LEARN_GITHUB_REPOSITORY",
    "AI_LEARN_GITHUB_DEFAULT_BRANCH",
    "AI_LEARN_GITHUB_WORKFLOW",
    "AI_LEARN_CANONICAL_PREFIX",
)


def _check_removed_destination_envs(environ: Mapping[str, str]) -> None:
    """Stop startup when a removed publication destination variable is set."""
    stale = [name for name in REMOVED_AI_LEARN_DESTINATION_ENVS if environ.get(name)]
    if stale:
        raise RuntimeError(
            "AI proxy [AI_LEARN_DESTINATION_ENV_REMOVED]: removed variable set: "
            + ", ".join(stale)
            + ". Each site publishes to the target its site profile names: "
            "delete the variable, and set learn_publication repository/branch "
            "in SITE_PROFILES_FILE to publish elsewhere."
        )


_check_removed_destination_envs(os.environ)
AI_LEARN_GITHUB_TOKEN, AI_LEARN_GITHUB_TOKEN_ENV = _resolve_first_env_value(
    DEFAULT_AI_LEARN_GITHUB_TOKEN_ENVS
)
#: Operator override of every target's request size limit, or None.
_raw_max_body = os.environ.get("AI_LEARN_PUBLICATION_MAX_BODY_BYTES", "").strip()
AI_LEARN_PUBLICATION_MAX_BODY_BYTES: int | None = (
    max(4096, min(_safe_int(_raw_max_body, 49_152), 60_000)) if _raw_max_body else None
)
AI_LEARN_PUBLICATION_RATE_LIMIT_PER_HOUR: int = max(
    1,
    min(
        _safe_int(
            os.environ.get("AI_LEARN_PUBLICATION_RATE_LIMIT_PER_HOUR"),
            DEFAULT_AI_LEARN_PUBLICATION_RATE_LIMIT_PER_HOUR,
        ),
        120,
    ),
)

# Generic page feedback has its own strict contract/storage authority even when
# hosted by this public proxy. By default every site and docs channel is stored
# where ``page_feedback_routes.json`` (contract ``page.feedback-routes.v1``)
# says: feedback on https://scikit-plots.github.io (``scikit-plots``) opens a
# reviewed pull request in scikit-plots/scikit-plots, feedback on
# https://scikit-plots-learn.readthedocs.io (``scikit-plots-learn``) one in
# scikit-plots/learn, each under ``docs/source/_feedback/<channel>``. A site or
# channel with no route is refused (422 ``route_not_found``), never stored
# somewhere by default. A Space that sets FEEDBACK_ROUTES_FILE, FEEDBACK_STORAGE or
# FEEDBACK_SITE uses that instead, and FEEDBACK_STORAGE=off takes no page feedback;
# invalid configuration fails startup.
#: The route table this proxy ships.
PAGE_FEEDBACK_ROUTES_FILE = (
    Path(__file__).resolve().with_name("page_feedback_routes.json")
)
#: Site IDs of the shipped routes, reported by ``/health``.
_PAGE_FEEDBACK_DEFAULT_SITE_IDS: tuple[str, ...] = (
    "scikit-plots",
    "scikit-plots-learn",
)
_page_feedback_env = dict(os.environ)
if any(
    str(_page_feedback_env.get(name) or "").strip() for name in PAGE_FEEDBACK_PLACE_ENVS
):
    # FEEDBACK_STORAGE takes answers for any site_id unless it is bound; keep the
    # public Space bound to the two Scikit-Plots sites. A route table names its own.
    if not str(_page_feedback_env.get("FEEDBACK_ROUTES_FILE") or "").strip():
        _page_feedback_env.setdefault(
            "FEEDBACK_ALLOWED_SITE_IDS",
            ",".join(_PAGE_FEEDBACK_DEFAULT_SITE_IDS),
        )
else:
    _page_feedback_env["FEEDBACK_ROUTES_FILE"] = str(PAGE_FEEDBACK_ROUTES_FILE)
try:
    PAGE_FEEDBACK_SERVICE_CONFIG = load_page_feedback_service_config(_page_feedback_env)
except PageFeedbackServiceConfigError as exc:
    raise RuntimeError("Generic page feedback configuration is invalid") from exc
PAGE_FEEDBACK_SERVICE = PageFeedbackService(PAGE_FEEDBACK_SERVICE_CONFIG)
PAGE_FEEDBACK_MAX_BODY_BYTES = PAGE_FEEDBACK_SERVICE_CONFIG.max_body_bytes
PAGE_FEEDBACK_RATE_LIMIT_PER_HOUR = PAGE_FEEDBACK_SERVICE_CONFIG.rate_limit_per_hour

# Site profiles (contract ``proxy.site-profiles.v1``): which documentation
# site, identified by its exact browser origins, may use which capability.
# ``site_profiles.json`` ships next to this file; SITE_PROFILES_FILE replaces
# it whole. The registry is loaded and cross-checked at startup, and an
# invalid one stops the proxy. Requests are not yet gated by it.
#: The site-profile registry this proxy ships.
SITE_PROFILES_DEFAULT_FILE = Path(__file__).resolve().with_name("site_profiles.json")
SITE_PROFILES_FILE = Path(
    os.environ.get("SITE_PROFILES_FILE", "").strip() or SITE_PROFILES_DEFAULT_FILE
)


def _load_site_registry(path: Path) -> SiteRegistry:
    """Load the site registry and check its references, or stop startup.

    Feedback route references are checked against the route table the
    feedback service uses; when it is another one than a file, against the shipped
    route table, so a service that is switched off never hides a wrong reference.
    """
    try:
        registry = load_site_profiles(path)
        routes = PAGE_FEEDBACK_SERVICE_CONFIG.routes
        file = str(_page_feedback_env.get("FEEDBACK_ROUTES_FILE") or "").strip()
        if routes is None or not file:
            routes = load_page_feedback_routes(PAGE_FEEDBACK_ROUTES_FILE)
        check_references(
            registry,
            feedback_routes={route.id: route.site_id for route in routes.routes},
            publication_targets=tuple(DEFAULT_AI_LEARN_PUBLICATION_TARGETS),
            model_providers=provider_names(),
        )
    except (SiteProfileError, PageFeedbackRouteConfigError) as exc:
        raise RuntimeError(f"AI proxy [SITE_PROFILES_INVALID]: {exc}") from None
    return registry


SITE_REGISTRY = _load_site_registry(SITE_PROFILES_FILE)
# Counts and the fingerprint only: never site IDs, origins or repositories.
logger.info(
    "AI proxy [SITE_PROFILES_LOADED]: %s",
    json.dumps(SITE_REGISTRY.summary(), sort_keys=True),
)


def _build_declared_endpoints(registry: SiteRegistry) -> dict[str, ModelEndpoint]:
    """
    Return the registry's model endpoints by id, or stop startup.

    Parameters
    ----------
    registry : SiteRegistry
        The loaded site registry.

    Returns
    -------
    dict of str to ModelEndpoint
        Every declared endpoint; one whose key is not set accepts nothing.

    Raises
    ------
    RuntimeError
        ``[SITE_PROFILES_INVALID]`` when a key would go to an unsafe address.
    """
    endpoints: dict[str, ModelEndpoint] = {}
    for spec in registry.endpoints:
        try:
            endpoints[spec.id] = build_endpoint(
                spec,
                os.environ,
                timeout_s=_safe_int(
                    os.environ.get("PROXY_TIMEOUT"), DEFAULT_PROXY_TIMEOUT
                ),
                catalog_ttl_s=BACKEND_MODEL_CATALOG_TTL,
            )
        except RuntimeError as exc:
            raise RuntimeError(
                f"AI proxy [SITE_PROFILES_INVALID]: endpoint {spec.id}: {exc}"
            ) from None
        used = any(spec.id in (p.endpoints or ()) for p in registry.profiles)
        if used and not endpoints[spec.id].ready:
            logger.warning(
                "AI proxy [MODEL_ENDPOINT_NOT_READY]: %s is off until the secret "
                "%s is set; its sites use their next endpoint.",
                spec.id,
                spec.token_env,
            )
    return endpoints


#: Model endpoints declared in the site registry, by id.
DECLARED_ENDPOINTS: dict[str, ModelEndpoint] = _build_declared_endpoints(SITE_REGISTRY)


def _build_site_policies(registry: SiteRegistry) -> dict[str, LearnPublicationPolicy]:
    """
    Return each publishing site's publication policy, or stop startup.

    Parameters
    ----------
    registry : SiteRegistry
        The loaded site registry (its target references already checked).

    Returns
    -------
    dict of str to LearnPublicationPolicy
        By ``site_id``; a site without ``learn_publication`` has no entry.

    Raises
    ------
    RuntimeError
        ``[SITE_PROFILES_INVALID]`` when a profile's repository or branch
        override, or its target, makes an unsafe policy.
    """
    policies: dict[str, LearnPublicationPolicy] = {}
    for profile in registry.profiles:
        capability = profile.capabilities.get("learn_publication")
        if capability is None:
            continue
        try:
            policies[profile.site_id] = policy_for_target(
                DEFAULT_AI_LEARN_PUBLICATION_TARGETS[capability.target],
                site_id=profile.site_id,
                mode=AI_LEARN_PUBLICATION_MODE,
                repository=capability.repository,
                branch=capability.branch,
                max_request_bytes=AI_LEARN_PUBLICATION_MAX_BODY_BYTES,
            )
        except LearnPublicationTransportError as exc:
            raise RuntimeError(
                f"AI proxy [SITE_PROFILES_INVALID]: {profile.site_id}: "
                f"learn_publication: {exc}"
            ) from None
    return policies


#: One publication policy per site that publishes, by ``site_id``.
AI_LEARN_SITE_POLICIES: dict[str, LearnPublicationPolicy] = _build_site_policies(
    SITE_REGISTRY
)


def _publication_key_notice(
    policies: Mapping[str, LearnPublicationPolicy], key_name: str
) -> str:
    """
    Say which key publishes, and what it must be allowed to do where.

    Parameters
    ----------
    policies : mapping of str to LearnPublicationPolicy
        The publication policy of each site that publishes.
    key_name : str
        The variable that holds the key in use, or ``""`` without one.

    Returns
    -------
    str
        One line for the log, or ``""`` when no site publishes through GitHub or
        no key is set. It holds the name of the variable, never the key.

    Notes
    -----
    **User notes.** One key may serve every repository. GitHub gives it nothing
    for being in the same organization: each repository has to be selected.
    """
    repositories = sorted(
        {p.repository for p in policies.values() if p.mode == "github"}
    )
    if not key_name or not repositories:
        return ""
    return (
        f"{key_name} publishes for AI Learn. It needs the permission Actions: "
        f"read and write on: {', '.join(repositories)}"
    )


_key_notice = _publication_key_notice(AI_LEARN_SITE_POLICIES, AI_LEARN_GITHUB_TOKEN_ENV)
if _key_notice:
    logger.info("AI proxy [LEARN_PUBLICATION_KEY]: %s", _key_notice)
if any(profile.local_dev for profile in SITE_REGISTRY.profiles):
    logger.warning(
        "AI proxy [SITE_PROFILES_LOCAL_DEV]: a local_dev profile is loaded; "
        "loopback browser origins are trusted. Remove it outside development."
    )

#: Maximum accepted request body size (bytes).
MAX_BODY_BYTES: int = max(
    16_384,
    min(
        _safe_int(os.environ.get("MAX_BODY_BYTES"), DEFAULT_MAX_BODY_BYTES),
        16 * 1024 * 1024,
    ),
)

#: First-class resource transport limits. Uploads are streamed/spooled; these
#: ceilings protect disk/network/process resources independently of the small
#: JSON-only chat envelope. Deployments may narrow but never widen the hard caps.
RESOURCE_MAX_FILE_BYTES: int = max(
    1024 * 1024,
    min(
        _safe_int(
            os.environ.get("RESOURCE_MAX_FILE_BYTES"), DEFAULT_MAX_RESOURCE_FILE_BYTES
        ),
        2 * 1024 * 1024 * 1024,
    ),
)
RESOURCE_MAX_TOTAL_BYTES: int = max(
    RESOURCE_MAX_FILE_BYTES,
    min(
        _safe_int(
            os.environ.get("RESOURCE_MAX_TOTAL_BYTES"), DEFAULT_MAX_RESOURCE_TOTAL_BYTES
        ),
        4 * 1024 * 1024 * 1024,
    ),
)
RESOURCE_MAX_REQUEST_BYTES: int = max(
    RESOURCE_MAX_TOTAL_BYTES + 64 * 1024,
    min(
        _safe_int(
            os.environ.get("RESOURCE_MAX_REQUEST_BYTES"), DEFAULT_MAX_MULTIPART_BYTES
        ),
        4 * 1024 * 1024 * 1024 + 2 * 1024 * 1024,
    ),
)

_HF_RESOURCE_OVERRIDES = {
    model: ModelResourceOverride(
        adapter="huggingface", routes={"text": ("context",), "image": ("native",)}
    )
    for model in HF_RESOURCE_VLM_MODELS
}
_HF_RESOURCE_OVERRIDES.update(
    {
        model: ModelResourceOverride(
            adapter="huggingface", routes={"audio": ("native",)}
        )
        for model in HF_RESOURCE_ASR_MODELS
    }
)
_RESOURCE_PROVIDER_REGISTRY = ProviderRegistry(
    overrides=_HF_RESOURCE_OVERRIDES,
    max_files=256,
    max_file_bytes=RESOURCE_MAX_FILE_BYTES,
    max_total_bytes=RESOURCE_MAX_TOTAL_BYTES,
)

# Planning and execution are intentionally separate authorities. Adding a
# provider capability never enables provider I/O by itself. Credential-bearing
# executors register explicitly only when deployment authority enables a verified implementation.
_RESOURCE_EXECUTOR_REGISTRY = ProviderExecutorRegistry(provider_names())
# Binary output generation is a separate authority from chat/resource input.
_PROVIDER_ARTIFACT_OUTPUT_REGISTRY = ProviderArtifactOutputRegistry()
_AUDIO_GENERATION_SERVICE: AudioGenerationService | None = None
_PROVIDER_ARTIFACT_LIFECYCLE = None  # configured after Redis transport policy is known


def _openai_resource_executor_configured() -> bool:
    """Return whether this deployment grants the official OpenAI resource executor."""
    return bool(
        BACKEND_RESOURCE_ADAPTER == "openai"
        and BACKEND_AUTH_TOKEN
        and official_openai_chat_backend(BACKEND_URL)
    )


def _openai_provider_artifact_output_configured() -> bool:
    """Return whether this deployment explicitly enables OpenAI binary output."""
    return bool(
        "openai" in PROVIDER_ARTIFACT_OUTPUT_ADAPTERS
        and BACKEND_RESOURCE_ADAPTER == "openai"
        and official_openai_chat_backend(BACKEND_URL)
        and PROVIDER_ARTIFACT_OPENAI_TOKEN
    )


def _anthropic_resource_executor_configured() -> bool:
    """Return whether this deployment grants the official Anthropic executor."""
    return bool(
        BACKEND_RESOURCE_ADAPTER == "anthropic"
        and BACKEND_AUTH_TOKEN
        and official_anthropic_messages_backend(BACKEND_URL)
    )


def _gemini_resource_executor_configured() -> bool:
    """Return whether this deployment grants the official Gemini executor."""
    return bool(
        BACKEND_RESOURCE_ADAPTER == "gemini"
        and BACKEND_AUTH_TOKEN
        and official_gemini_interactions_backend(BACKEND_URL)
    )


def _huggingface_resource_executor_configured() -> bool:
    """Return whether Path-3 grants the official HF Chat/VLM executor."""
    return bool(HF_TOKEN and official_huggingface_router_base(HF_BASE))


def _configure_resource_executors(client: httpx.AsyncClient) -> None:
    """Register credential-bearing executors from explicit deployment authority only."""
    _RESOURCE_EXECUTOR_REGISTRY.unregister("openai")
    _RESOURCE_EXECUTOR_REGISTRY.unregister("anthropic")
    _RESOURCE_EXECUTOR_REGISTRY.unregister("gemini")
    _RESOURCE_EXECUTOR_REGISTRY.unregister("huggingface")
    if _openai_resource_executor_configured():
        _RESOURCE_EXECUTOR_REGISTRY.register(
            "openai",
            OpenAIResourceExecutor(
                api_key=BACKEND_AUTH_TOKEN,
                client=client,
                response_timeout_seconds=_proxy_timeout_secs,
            ),
        )
    if _anthropic_resource_executor_configured():
        _RESOURCE_EXECUTOR_REGISTRY.register(
            "anthropic",
            AnthropicResourceExecutor(
                api_key=BACKEND_AUTH_TOKEN,
                client=client,
                response_timeout_seconds=_proxy_timeout_secs,
            ),
        )
    if _gemini_resource_executor_configured():
        _RESOURCE_EXECUTOR_REGISTRY.register(
            "gemini",
            GeminiResourceExecutor(
                api_key=BACKEND_AUTH_TOKEN,
                client=client,
                response_timeout_seconds=_proxy_timeout_secs,
            ),
        )
    if _huggingface_resource_executor_configured():
        _RESOURCE_EXECUTOR_REGISTRY.register(
            "huggingface",
            HuggingFaceResourceExecutor(
                api_key=HF_TOKEN,
                client=client,
                base_url=HF_BASE,
                response_timeout_seconds=_path3_timeout_secs,
                vlm_models=HF_RESOURCE_VLM_MODELS,
                asr_models=HF_RESOURCE_ASR_MODELS,
            ),
        )


def _configure_provider_artifact_outputs(client: httpx.AsyncClient) -> None:
    """Register only explicitly authorized binary-output generators."""
    _PROVIDER_ARTIFACT_OUTPUT_REGISTRY.clear()
    if STUB_ENABLED:
        _PROVIDER_ARTIFACT_OUTPUT_REGISTRY.register(
            StubProviderArtifactOutputExecutor()
        )
    # Production generation requires a second, explicit output-plane opt-in in
    # addition to exact provider/backend/credential authority. Configuring chat
    # or raw-resource input must never silently enable a paid binary generator.
    if _openai_provider_artifact_output_configured():
        _PROVIDER_ARTIFACT_OUTPUT_REGISTRY.register(
            OpenAIProviderArtifactOutputExecutor(
                api_key=PROVIDER_ARTIFACT_OPENAI_TOKEN,
                client=client,
                timeout_seconds=_proxy_timeout_secs,
            )
        )
    if "compatible" in PROVIDER_ARTIFACT_OUTPUT_ADAPTERS:
        _PROVIDER_ARTIFACT_OUTPUT_REGISTRY.register(
            CompatibleImageArtifactOutputExecutor(
                url=PROVIDER_ARTIFACT_IMAGE_URL,
                model=PROVIDER_ARTIFACT_IMAGE_MODEL,
                provider=PROVIDER_ARTIFACT_IMAGE_PROVIDER,
                api_key=PROVIDER_ARTIFACT_IMAGE_TOKEN,
                sizes=PROVIDER_ARTIFACT_IMAGE_SIZES,
                client=client,
                timeout_seconds=_proxy_timeout_secs,
                allow_private=PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE,
            )
        )


def _executor_state(endpoint: ModelEndpoint) -> str:
    """Return the state of the provider-native executor for one endpoint."""
    if endpoint.executor is None:
        return "plan-only"
    return _RESOURCE_EXECUTOR_REGISTRY.execution_state(endpoint.executor)


def _sanitize_public_route_constraint(spec: object) -> dict[str, Any]:
    """Return the tiny non-secret subset allowed in browser route constraints.

    Executor objects are trusted server code, but capability documents are a
    public boundary.  Future adapters must therefore be unable to leak opaque
    provider IDs, credentials, URLs, or arbitrary metadata merely by adding a
    field to ``route_constraints()``.
    """
    if not isinstance(spec, dict):
        return {}
    out: dict[str, Any] = {}
    value = spec.get("max_files")
    if value is not None:
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = 0
        if 1 <= number <= 256:  # ruff: ignore[magic-value-comparison]
            out["max_files"] = number
    value = spec.get("max_file_bytes")
    if value is not None:
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = 0
        if 1 <= number <= 2 * 1024 * 1024 * 1024:
            out["max_file_bytes"] = number
    raw_mimes = spec.get("mime_types")
    if isinstance(raw_mimes, (list, tuple)):
        safe: list[str] = []
        allowed = frozenset(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$&^_.+*-/"
        )
        for raw in raw_mimes[:64]:
            mime = str(raw or "").strip().lower()
            if (
                3 <= len(mime) <= 161  # ruff: ignore[magic-value-comparison]
                and mime.count("/") == 1
                and not mime.startswith("/")
                and not mime.endswith("/")
                and all(ch in allowed for ch in mime)
                and mime not in safe
            ):
                safe.append(mime)
        if safe:
            out["mime_types"] = safe
    return out


def _resource_capability_doc(
    model: str, endpoints: Sequence[ModelEndpoint]
) -> dict[str, Any]:
    """Return non-secret resource routes for one already-authorized model id."""
    if model == "stub/mirror" and STUB_ENABLED:
        # Mirror terminates at this proxy and can inspect every verified resource
        # without forwarding provider bytes, so its diagnostic executor is real.
        return {
            "adapter": "stub-mirror",
            "execution": "enabled",
            "routes": {
                modality: ["tool"]
                for modality in (
                    "text",
                    "image",
                    "animated_image",
                    "vector_image",
                    "audio",
                    "video",
                    "document",
                    "archive",
                    "data",
                    "binary",
                )
            },
        }
    endpoint = _endpoint_for_model(model, endpoints)
    adapter_name = endpoint.provider
    caps = _RESOURCE_PROVIDER_REGISTRY.get(adapter_name).capabilities(model)
    execution = _executor_state(endpoint)
    routes = {k: list(v) for k, v in sorted(caps.modality_routes.items())}
    route_constraints: dict[str, Any] = {}
    if execution == "enabled":
        executor = _RESOURCE_EXECUTOR_REGISTRY.get(adapter_name)
        executable = (
            executor.executable_routes(model)
            if callable(getattr(executor, "executable_routes", None))
            else {}
        )
        filtered: dict[str, list[str]] = {}
        for modality, planned in routes.items():
            allowed = set(executable.get(modality, ()))
            # ``context`` is a browser/proxy text-plane capability and does not
            # require provider raw-file execution.  Extract/tool/native do.
            kept = [
                route for route in planned if route == "context" or route in allowed
            ]
            filtered[modality] = kept or ["unsupported"]
        routes = filtered
        constraint_fn = getattr(executor, "route_constraints", None)
        if callable(constraint_fn):
            raw_constraints = constraint_fn(model)
            if isinstance(raw_constraints, dict):
                # Executor-generated, non-secret data. Keep only constraints for
                # routes that survived the execution intersection so health
                # cannot advertise limits for an unavailable facility.
                for modality, route_rows in raw_constraints.items():
                    if modality not in routes or not isinstance(route_rows, dict):
                        continue
                    kept_rows = {}
                    for route_name, spec in route_rows.items():
                        if route_name in routes.get(modality, ()):
                            public_spec = _sanitize_public_route_constraint(spec)
                            if public_spec:
                                kept_rows[route_name] = public_spec
                    if kept_rows:
                        route_constraints[modality] = kept_rows
    return {
        "adapter": adapter_name,
        "execution": execution,
        "routes": routes,
        "route_constraints": route_constraints,
    }


def _resource_model_allowed(model: str, endpoints: Sequence[ModelEndpoint]) -> bool:
    """Return whether one of *endpoints* (or the mirror stub) serves *model*."""
    if not model or len(model) > 256:  # ruff: ignore[magic-value-comparison]
        return False
    if model == "stub/mirror" and STUB_ENABLED:
        return True
    return select_endpoint(endpoints, model) is not None


#: Maximum decoded upstream response bytes accepted before the proxy aborts the
#: provider stream. This is independent from request-body limits because a
#: malicious/misconfigured upstream controls response size.
MAX_UPSTREAM_RESPONSE_BYTES: int = max(
    64 * 1024,
    min(
        _safe_int(os.environ.get("MAX_UPSTREAM_RESPONSE_BYTES"), 8 * 1024 * 1024),
        32 * 1024 * 1024,
    ),
)

#: Maximum JSON request size accepted by Global Share.  Kept independent from
#: chat bodies so a public share service cannot consume 10 MiB per request.
SHARE_MAX_BODY_BYTES: int = max(
    16_384,
    min(
        _safe_int(os.environ.get("SHARE_MAX_BODY_BYTES"), 512_000),
        2_000_000,
    ),
)

#: Hard in-memory share-store bounds.  A deployment can lower these values but
#: cannot raise them beyond conservative process-safety ceilings here.
SHARE_MAX_ENTRIES: int = max(
    1,
    min(
        _safe_int(os.environ.get("SHARE_MAX_ENTRIES"), 256),
        2048,
    ),
)
SHARE_MAX_TOTAL_BYTES: int = max(
    SHARE_MAX_BODY_BYTES,
    min(
        _safe_int(os.environ.get("SHARE_MAX_TOTAL_BYTES"), 16 * 1024 * 1024),
        64 * 1024 * 1024,
    ),
)

#: Deployment hardening profile. ``compat`` preserves existing deployments.
#: ``strict`` is used by the release container and cannot be weakened by a
#: per-feature setting: it requires non-root execution, exact-origin CORS, and
#: verified TLS for every configured Redis control plane.
DEPLOYMENT_PROFILE: str = (
    os.environ.get("DEPLOYMENT_PROFILE", "compat").strip().lower() or "compat"
)
_DEPLOYMENT_PROFILE_VALID: bool = DEPLOYMENT_PROFILE in {"compat", "strict"}
DEPLOYMENT_STRICT: bool = DEPLOYMENT_PROFILE == "strict"
REDIS_REQUIRE_TLS: bool = DEPLOYMENT_STRICT or os.environ.get(
    "REDIS_REQUIRE_TLS", "false"
).strip().lower() in ("true", "1", "yes")
REQUIRE_NON_ROOT: bool = DEPLOYMENT_STRICT or os.environ.get(
    "REQUIRE_NON_ROOT", "false"
).strip().lower() in ("true", "1", "yes")

#: Optional deployment-level write gate for creating new Global Shares.  This
#: secret must live only on the server.  Static Sphinx builds intentionally do
#: not serialize it; browser users may supply a short-lived runtime credential
#: only when an operator chooses this deployment mode.
SHARE_WRITE_TOKEN: str = os.environ.get("SHARE_WRITE_TOKEN", "").strip()

#: Optional externally-visible base URL for Share links when the app sits behind
#: a reverse proxy that does not preserve the public scheme/host in ASGI scope.
#: Must be HTTP(S); production non-local bases must be HTTPS.  Hugging Face
#: Spaces normally do not need this because SPACE_HOST provides the public host.
SHARE_PUBLIC_BASE_URL: str = os.environ.get("SHARE_PUBLIC_BASE_URL", "").strip()

#: Global Share lifecycle storage.  ``memory`` is compatibility only; it must
#: never be represented as durable/shared.  Requirements fail writes closed.
SHARE_STORE_BACKEND: str = (
    os.environ.get("SHARE_STORE_BACKEND", "memory").strip().lower() or "memory"
)
SHARE_STORE_SQLITE_PATH: str = os.environ.get(
    "SHARE_STORE_SQLITE_PATH",
    "/tmp/scikitplot-ai-global-share.sqlite3",  # ruff: ignore[hardcoded-temp-file]
).strip()
SHARE_STORE_REDIS_URL: str = os.environ.get("SHARE_STORE_REDIS_URL", "").strip()
SHARE_STORE_KEY_PREFIX: str = (
    os.environ.get("SHARE_STORE_KEY_PREFIX", "sphinx-ai-assistant").strip()
    or "sphinx-ai-assistant"
)
try:
    _raw_share_redis_timeout = float(
        os.environ.get("SHARE_STORE_REDIS_TIMEOUT_SECONDS", "2") or 2
    )
except (TypeError, ValueError):
    _raw_share_redis_timeout = 2.0
SHARE_STORE_REDIS_TIMEOUT_SECONDS: float = max(
    0.25, min(10.0, _raw_share_redis_timeout)
)
SHARE_REDIS_DURABILITY_CONFIRMED: bool = os.environ.get(
    "SHARE_REDIS_DURABILITY_CONFIRMED", "false"
).strip().lower() in ("true", "1", "yes")
SHARE_REQUIRE_DURABLE: bool = os.environ.get(
    "SHARE_REQUIRE_DURABLE", "false"
).strip().lower() in ("true", "1", "yes")
SHARE_REQUIRE_SHARED: bool = os.environ.get(
    "SHARE_REQUIRE_SHARED", "false"
).strip().lower() in ("true", "1", "yes")

#: Hugging Face-provided public Space hostname (for example,
#: ``owner-space.hf.space``).  This is deployment metadata, not caller input.
SPACE_HOST: str = os.environ.get("SPACE_HOST", "").strip()

#: Server-owned Share transport generation. Generation 2 means the public locator
#: belongs in URL fragment/body transport and MUST NOT be served by capability-bearing
#: legacy ``/v1/share/{id}`` request paths. Missing/1 marks pre-Run-14 objects only.
SHARE_TRANSPORT_VERSION: int = 2

# ── Per-path read timeouts ────────────────────────────────────────────────────
#: Path 1 (BACKEND_URL) read timeout in seconds.
_proxy_timeout_secs: float = float(
    _safe_int(
        os.environ.get("PROXY_TIMEOUT"),
        DEFAULT_PROXY_TIMEOUT,
    )
)

#: Path 2 (ai-model Space, CPU inference) read timeout in seconds.
#: Default 600 s — covers 4-5 min CPU inference with 1 min headroom.
_path2_timeout_secs: float = _safe_float(
    os.environ.get("PATH2_TIMEOUT"),
    DEFAULT_PATH2_READ_TIMEOUT,
)

#: Path 3 (HF Serverless API, GPU) read timeout in seconds.
#: Default 120 s — generous margin for GPU-backed inference (30-90 s typical).
_path3_timeout_secs: float = _safe_float(
    os.environ.get("PATH3_TIMEOUT"),
    DEFAULT_PATH3_READ_TIMEOUT,
)

# ── Shared phase timeouts (apply to all paths) ────────────────────────────────
#: TCP handshake timeout in seconds.
#: Uses ``_safe_float`` — a non-numeric env var logs a warning and falls back
#: to the default rather than raising ``ValueError`` at startup.
_connect_timeout_secs: float = _safe_float(
    os.environ.get("PROXY_CONNECT_TIMEOUT"), 10.0
)
#: Request body upload timeout in seconds.
_write_timeout_secs: float = _safe_float(os.environ.get("PROXY_WRITE_TIMEOUT"), 30.0)
#: Connection pool acquire timeout in seconds.
_pool_timeout_secs: float = _safe_float(os.environ.get("PROXY_POOL_TIMEOUT"), 10.0)

#: Number of retries for a *remote* protocol/read failure before any response
#: bytes have been exposed to the browser.  A chat completion has no persistence
#: side effect, so one bounded retry is a useful recovery from a stale upstream
#: keep-alive connection.  ``LocalProtocolError`` is deliberately never retried:
#: it means our own request violated HTTP semantics and repeating it is pointless.
_protocol_retries: int = max(
    0, min(_safe_int(os.environ.get("PROXY_PROTOCOL_RETRIES"), 1), 2)
)


# ─────────────────────────────────────────────────────────────────────────────
# CORS
# ─────────────────────────────────────────────────────────────────────────────

#: The project's own public sites: the documentation, the Learning Hub and the
#: Learn template's demo (its clones run their own proxy or add their origin).
_DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = (
    "https://scikit-plots.github.io",
    "https://scikit-plots-learn.readthedocs.io",
    "https://sphinx-ai-learn-template.readthedocs.io",
)
_ALLOWED_ORIGIN_MODES: frozenset[str] = frozenset({"additive", "replace"})


def _normalise_browser_origin(value: str) -> str:
    """Return a canonical HTTP(S) origin, or ``""`` for malformed entries."""
    candidate = str(value or "").strip().rstrip("/")
    if not candidate:
        return ""
    try:
        from urllib.parse import urlsplit  # ruff: ignore[import-outside-top-level]

        parsed = urlsplit(candidate)
    except ValueError:
        return ""
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return ""
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        return ""
    if parsed.path not in {"", "/"}:
        return ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def _normalise_local_dev_origin(value: str) -> str:
    """Return a canonical exact loopback origin for local browser development.

    This intentionally accepts only ``localhost`` or numeric loopback addresses.
    It is a developer convenience layer, not a second general-purpose public
    origin allowlist. Exact ports remain part of the browser origin.
    """
    origin = _normalise_browser_origin(value)
    if not origin:
        return ""
    try:
        from ipaddress import ip_address  # ruff: ignore[import-outside-top-level]
        from urllib.parse import urlsplit  # ruff: ignore[import-outside-top-level]

        parsed = urlsplit(origin)
        hostname = (parsed.hostname or "").lower()
        if hostname == "localhost":
            return origin
        try:
            if ip_address(hostname).is_loopback:
                return origin
        except ValueError:
            pass
    except ValueError:
        pass
    return ""


def _build_local_dev_origins(raw: str) -> list[str]:
    """Build an exact, loopback-only local-development origin allowlist."""
    merged: list[str] = []
    for item in str(raw or "").split(","):
        item = item.strip()  # ruff: ignore[redefined-loop-name]
        if not item:
            continue
        normalised = _normalise_local_dev_origin(item)
        if not normalised:
            logger.warning(
                "AI proxy [CORS_LOCAL_DEV_ORIGIN_IGNORED]: LOCAL_DEV_ORIGINS accepts only exact localhost/loopback HTTP(S) origins."
            )
            continue
        if normalised not in merged:
            merged.append(normalised)
    return merged


def _normalise_allowed_origins_mode(value: str) -> str:
    """Return the supported CORS composition mode without echoing bad input."""
    mode = str(value or "additive").strip().lower() or "additive"
    if mode not in _ALLOWED_ORIGIN_MODES:
        logger.warning(
            "AI proxy [CORS_MODE_INVALID]: invalid ALLOWED_ORIGINS_MODE; using additive defaults."
        )
        return "additive"
    return mode


def _build_allowed_origins(raw: str, *, mode: str = "additive") -> list[str]:
    """Build the exact general browser-origin allowlist.

    ``additive`` retains the package defaults and appends deployment-specific
    exact origins. ``replace`` starts empty so downstream/open-source deployments
    can own their complete browser-origin trust boundary without editing source.
    Local-development origins are intentionally composed in a separate step.
    Only an explicit ``ALLOWED_ORIGINS=*`` selects wildcard compatibility mode.
    """
    text = str(raw or "").strip()
    if text == "*":
        return ["*"]
    selected_mode = _normalise_allowed_origins_mode(mode)
    merged: list[str] = (
        list(_DEFAULT_ALLOWED_ORIGINS) if selected_mode == "additive" else []
    )
    for item in text.split(","):
        item = item.strip()  # ruff: ignore[redefined-loop-name]
        if not item:
            continue
        normalised = _normalise_browser_origin(item)
        if not normalised:
            logger.warning(
                "AI proxy [CORS_ORIGIN_IGNORED]: malformed ALLOWED_ORIGINS entry ignored."
            )
            continue
        if normalised not in merged:
            merged.append(normalised)
    return merged


def _merge_local_dev_origins(
    origins: list[str], local_dev_origins: list[str]
) -> list[str]:
    """Merge explicit loopback dev origins without weakening wildcard semantics."""
    if origins == ["*"]:
        return ["*"]
    merged = list(origins)
    for origin in local_dev_origins:
        if origin not in merged:
            merged.append(origin)
    return merged


_raw_origins: str = os.environ.get("ALLOWED_ORIGINS", "").strip()
_raw_local_dev_origins: str = os.environ.get("LOCAL_DEV_ORIGINS", "").strip()
_local_dev_origins: list[str] = _build_local_dev_origins(_raw_local_dev_origins)
ALLOWED_ORIGINS_MODE: str = _normalise_allowed_origins_mode(
    os.environ.get("ALLOWED_ORIGINS_MODE", "additive")
)
_allowed_origins: list[str] = _merge_local_dev_origins(
    _build_allowed_origins(_raw_origins, mode=ALLOWED_ORIGINS_MODE),
    _local_dev_origins,
)

#: Optional Share-only compatibility for browser opaque origins such as
#: ``file://`` documents, which browsers serialize as ``Origin: null``.  This is
#: deliberately disabled by default because sandboxed/opaque hostile documents
#: can also produce ``Origin: null``; enabling it is an operator abuse-surface
#: decision, not a way to authenticate local files.
SHARE_ALLOW_OPAQUE_ORIGIN: bool = os.environ.get(
    "SHARE_ALLOW_OPAQUE_ORIGIN", "false"
).strip().lower() in ("true", "1", "yes")

#: Additional high-risk opt-in for mutation/capability-management requests from
#: ``Origin: null``.  It never grants anything unless read compatibility above
#: is also enabled.  Strict deployments reject this flag entirely because a
#: sandboxed hostile document is indistinguishable from a local file by Origin.
SHARE_ALLOW_OPAQUE_ORIGIN_WRITE: bool = os.environ.get(
    "SHARE_ALLOW_OPAQUE_ORIGIN_WRITE", "false"
).strip().lower() in ("true", "1", "yes")

# Starlette's CORS middleware must know about the literal serialized opaque
# origin for the browser preflight to succeed.  The application guard below
# still limits that opt-in to /v1/share routes only.
_cors_allowed_origins: list[str] = list(_allowed_origins)
if SHARE_ALLOW_OPAQUE_ORIGIN and _cors_allowed_origins != ["*"]:
    _cors_allowed_origins.append("null")

if _allowed_origins == ["*"]:
    logger.warning(
        "AI proxy [CORS_WILDCARD]: ALLOWED_ORIGINS=* explicitly enables every browser origin; "
        "use an exact comma-separated origin list in production."
    )
elif ALLOWED_ORIGINS_MODE == "replace":
    logger.info(
        "AI proxy CORS: replacement mode active; only exact ALLOWED_ORIGINS entries are trusted."
    )
elif _raw_origins:
    logger.info(
        "AI proxy CORS: built-in documentation origins retained; ALLOWED_ORIGINS contributes additional exact origins."
    )

if _local_dev_origins:
    logger.warning(
        "AI proxy CORS [LOCAL_DEV_ORIGINS_ENABLED]: exact loopback browser origins are enabled for local development; keep this list narrow and remove it when not needed."
    )

#: Trust ``X-Forwarded-For`` only when a known ingress proxy strips/overwrites
#: caller-supplied values.  Default false prevents rate-limit identity spoofing.
TRUST_X_FORWARDED_FOR: bool = os.environ.get(
    "TRUST_X_FORWARDED_FOR", "false"
).strip().lower() in ("true", "1", "yes")

#: HuggingFace Dataset repo for training contributions.
#: Must be set if POST /v1/contribute is expected to succeed.
TRAINING_DATASET_REPO: str = os.environ.get("TRAINING_DATASET_REPO", "").strip()

#: Provider-neutral record storage targets. JSON array; see README. Explicit
#: topology wins, then the deprecated DATASET_TARGETS_JSON alias. If neither is
#: set, a legacy TRAINING_DATASET_REPO still preserves historical single-HF
#: synthesis; otherwise the code-owned records projection of DEFAULT_TARGET_REGISTRY
#: provides the bundled HF Primary + GitHub Mirror topology.
_EXPLICIT_RECORD_STORAGE_TARGETS: str = (
    os.environ.get("RECORD_STORAGE_TARGETS", "").strip()
    or os.environ.get("DATASET_TARGETS_JSON", "").strip()
)
RECORD_STORAGE_TARGETS: str = _EXPLICIT_RECORD_STORAGE_TARGETS or (
    "" if TRAINING_DATASET_REPO else DEFAULT_RECORD_STORAGE_TARGETS
)


#: Content-bearing maintainer feedback is a separate authority from generic
#: page feedback. ``provider-pr`` opens/updates one native review per participant
#: receipt; ``disabled`` rejects the maintainer-review workflow. Assistant rating
#: controls remain local UI state regardless of this server setting. Browser
#: review permission is independently versioned and required on every review
#: create/update.
FEEDBACK_REVIEW_MODE: str = (
    os.environ.get("FEEDBACK_REVIEW_MODE", "provider-pr").strip().lower()
    or "provider-pr"
)
if FEEDBACK_REVIEW_MODE not in {"disabled", "provider-pr"}:
    FEEDBACK_REVIEW_MODE = "disabled"
FEEDBACK_REVIEW_CONSENT_VERSION: str = "2.0.0"
FEEDBACK_TRAINING_CONSENT_VERSION: str = "1.0.0"
FEEDBACK_REVIEW_MAX_BODY_BYTES: int = 256 * 1024
FEEDBACK_REVIEW_TTL_SECONDS: int = max(
    3600,
    min(
        30 * 86400, _safe_int(os.environ.get("FEEDBACK_REVIEW_TTL_SECONDS"), 7 * 86400)
    ),
)

#: Pending contribution review configuration.
#: ``ledger`` keeps the historical process/DB quarantine and requires explicit
#: promotion. ``provider-pr`` writes the future eligible record to a native
#: provider review ref (GitHub PR, GitLab MR, Bitbucket PR, or Hugging Face PR);
#: only merging into the configured canonical branch makes it training eligible.
CONTRIBUTION_REVIEW_MODE: str = (
    os.environ.get("CONTRIBUTION_REVIEW_MODE", DEFAULT_CONTRIBUTION_REVIEW_MODE)
    .strip()
    .lower()
    or DEFAULT_CONTRIBUTION_REVIEW_MODE
)
if CONTRIBUTION_REVIEW_MODE not in {"ledger", "provider-pr"}:
    CONTRIBUTION_REVIEW_MODE = "ledger"
CONTRIBUTION_REVIEW_TOKEN: str = os.environ.get("CONTRIBUTION_REVIEW_TOKEN", "").strip()
CONTRIBUTION_MAX_BODY_BYTES: int = 256 * 1024
CONTRIBUTION_QUARANTINE_TTL_SECONDS: int = max(
    300,
    min(
        604800,
        int(os.environ.get("CONTRIBUTION_QUARANTINE_TTL_SECONDS", "86400") or 86400),
    ),
)
CONTRIBUTION_QUARANTINE_MAX_ENTRIES: int = max(
    1,
    min(1024, int(os.environ.get("CONTRIBUTION_QUARANTINE_MAX_ENTRIES", "128") or 128)),
)
CONTRIBUTION_QUARANTINE_MAX_TOTAL_BYTES: int = max(
    65536,
    min(
        64 * 1024 * 1024,
        int(
            os.environ.get(
                "CONTRIBUTION_QUARANTINE_MAX_TOTAL_BYTES", str(4 * 1024 * 1024)
            )
            or (4 * 1024 * 1024)
        ),
    ),
)
CONTRIBUTION_LEDGER_BACKEND: str = (
    os.environ.get("CONTRIBUTION_LEDGER_BACKEND", "memory").strip().lower() or "memory"
)
CONTRIBUTION_LEDGER_SQLITE_PATH: str = os.environ.get(
    "CONTRIBUTION_LEDGER_SQLITE_PATH",
    "/tmp/scikitplot-ai-contribution-lifecycle.sqlite3",  # ruff: ignore[hardcoded-temp-file]
).strip()
CONTRIBUTION_REQUIRE_DURABLE: bool = os.environ.get(
    "CONTRIBUTION_REQUIRE_DURABLE", "false"
).strip().lower() in ("true", "1", "yes")
CONTRIBUTION_REQUIRE_SHARED: bool = os.environ.get(
    "CONTRIBUTION_REQUIRE_SHARED", "false"
).strip().lower() in ("true", "1", "yes")
CONTRIBUTION_LEDGER_REDIS_URL: str = os.environ.get(
    "CONTRIBUTION_LEDGER_REDIS_URL", ""
).strip()
CONTRIBUTION_LEDGER_KEY_SECRET: str = os.environ.get(
    "CONTRIBUTION_LEDGER_KEY_SECRET", ""
)
CONTRIBUTION_LEDGER_KEY_PREFIX: str = (
    os.environ.get("CONTRIBUTION_LEDGER_KEY_PREFIX", "sphinx-ai-assistant").strip()
    or "sphinx-ai-assistant"
)
CONTRIBUTION_OPERATION_LEASE_SECONDS: int = max(
    30, min(900, _safe_int(os.environ.get("CONTRIBUTION_OPERATION_LEASE_SECONDS"), 120))
)
try:
    _raw_contribution_redis_timeout = float(
        os.environ.get("CONTRIBUTION_LEDGER_REDIS_TIMEOUT_SECONDS", "2") or 2
    )
except (TypeError, ValueError):
    _raw_contribution_redis_timeout = 2.0
CONTRIBUTION_LEDGER_REDIS_TIMEOUT_SECONDS: float = max(
    0.25, min(10.0, _raw_contribution_redis_timeout)
)
CONTRIBUTION_LEDGER_MAX_RECEIPTS: int = max(
    CONTRIBUTION_QUARANTINE_MAX_ENTRIES,
    min(100_000, _safe_int(os.environ.get("CONTRIBUTION_LEDGER_MAX_RECEIPTS"), 10_000)),
)
CONTRIBUTION_LEDGER_TERMINAL_RETENTION_SECONDS: int = max(
    300,
    min(
        30 * 86400,
        _safe_int(
            os.environ.get("CONTRIBUTION_LEDGER_TERMINAL_RETENTION_SECONDS"), 86400
        ),
    ),
)


#: Feedback-review lifecycle uses the same hardened ledger implementation but
#: a distinct namespace/file so its participant capabilities and capacity never
#: collide with dataset-contribution receipts. Defaults inherit the contribution
#: backend topology for operator simplicity.
FEEDBACK_REVIEW_LEDGER_BACKEND: str = (
    os.environ.get("FEEDBACK_REVIEW_LEDGER_BACKEND", CONTRIBUTION_LEDGER_BACKEND)
    .strip()
    .lower()
    or CONTRIBUTION_LEDGER_BACKEND
)
FEEDBACK_REVIEW_LEDGER_SQLITE_PATH: str = os.environ.get(
    "FEEDBACK_REVIEW_LEDGER_SQLITE_PATH",
    CONTRIBUTION_LEDGER_SQLITE_PATH + ".feedback-review",
).strip()
FEEDBACK_REVIEW_LEDGER_REDIS_URL: str = os.environ.get(
    "FEEDBACK_REVIEW_LEDGER_REDIS_URL", CONTRIBUTION_LEDGER_REDIS_URL
).strip()
FEEDBACK_REVIEW_LEDGER_KEY_SECRET: str = os.environ.get(
    "FEEDBACK_REVIEW_LEDGER_KEY_SECRET", CONTRIBUTION_LEDGER_KEY_SECRET
)
FEEDBACK_REVIEW_LEDGER_KEY_PREFIX: str = os.environ.get(
    "FEEDBACK_REVIEW_LEDGER_KEY_PREFIX",
    CONTRIBUTION_LEDGER_KEY_PREFIX + ":feedback-review",
).strip() or (CONTRIBUTION_LEDGER_KEY_PREFIX + ":feedback-review")
FEEDBACK_REVIEW_REQUIRE_DURABLE: bool = os.environ.get(
    "FEEDBACK_REVIEW_REQUIRE_DURABLE",
    "true" if CONTRIBUTION_REQUIRE_DURABLE else "false",
).strip().lower() in ("true", "1", "yes")
FEEDBACK_REVIEW_REQUIRE_SHARED: bool = os.environ.get(
    "FEEDBACK_REVIEW_REQUIRE_SHARED",
    "true" if CONTRIBUTION_REQUIRE_SHARED else "false",
).strip().lower() in ("true", "1", "yes")
FEEDBACK_REVIEW_LEDGER_MAX_RECEIPTS: int = max(
    128,
    min(
        100_000,
        _safe_int(os.environ.get("FEEDBACK_REVIEW_LEDGER_MAX_RECEIPTS"), 10_000),
    ),
)


#: Rate-limit backend. ``local`` is the bounded compatibility abuse gate.
#: ``redis`` is a shared atomic fixed-window decision domain suitable for
#: horizontally scaled proxy replicas. Redis mode requires a >=32-byte secret
#: so raw client identities are HMACed before they enter external storage.
RATE_LIMIT_BACKEND: str = (
    os.environ.get("RATE_LIMIT_BACKEND", "local").strip().lower() or "local"
)
RATE_LIMIT_REDIS_URL: str = os.environ.get("RATE_LIMIT_REDIS_URL", "").strip()
RATE_LIMIT_IDENTITY_SECRET: str = os.environ.get("RATE_LIMIT_IDENTITY_SECRET", "")
RATE_LIMIT_KEY_PREFIX: str = (
    os.environ.get("RATE_LIMIT_KEY_PREFIX", "sphinx-ai-assistant").strip()
    or "sphinx-ai-assistant"
)
RATE_LIMIT_REQUIRE_SHARED: bool = os.environ.get(
    "RATE_LIMIT_REQUIRE_SHARED", "false"
).strip().lower() in ("true", "1", "yes")
try:
    _raw_rate_limit_timeout = float(
        os.environ.get("RATE_LIMIT_REDIS_TIMEOUT_SECONDS", "2") or 2
    )
except (TypeError, ValueError):
    _raw_rate_limit_timeout = 2.0
RATE_LIMIT_REDIS_TIMEOUT_SECONDS: float = max(0.25, min(10.0, _raw_rate_limit_timeout))

CHAT_RATE_LIMIT_PER_HOUR: int = max(
    1, min(_safe_int(os.environ.get("CHAT_RATE_LIMIT_PER_HOUR"), 30), 10_000)
)
#: Spend guard. Per-IP limits do not bound a bill: callers rotate addresses,
#: and the source is public, so every limit is known. These two settings bound
#: what the *deployment* spends on real (billed) backends:
#:
#: ``PAID_REQUESTS_PER_DAY``
#:     Space-wide cap on requests that reach a real chat, document, image,
#:     audio or video backend, in one fixed 24-hour window, across all
#:     callers. ``0`` (default) means no cap. Stub and diagnostic generators
#:     never count, so the test workflow keeps working after the cap.
#: ``PAID_REQUESTS_REQUIRE_ORIGIN`` (default ``true``; ``false`` to allow)
#:     Refuse those requests when they carry no browser ``Origin``. The CORS
#:     allowlist already refuses foreign *browser* origins; this closes the
#:     scripted path (curl, servers) that sends none. A header can be forged,
#:     so it is a filter against casual reuse, not authentication: the cap is
#:     the hard bound.
PAID_REQUESTS_PER_DAY: int = max(
    0, min(_safe_int(os.environ.get("PAID_REQUESTS_PER_DAY"), 0), 10_000_000)
)
OWN_KEY_ENABLED: bool = os.environ.get(
    "OWN_KEY_ENABLED", "true"
).strip().lower() not in {"0", "false", "no", "off"}
#: What an own key can make besides text: the panel's word for it, and how.
OWN_KEY_MEDIA: dict[str, MediaMaker] = {
    "image": IMAGES,
    "speech": SPEECH,
    "video": VIDEOS,
}
#: How long that may take. Large images with much planning need minutes.
OWN_KEY_MEDIA_TIMEOUT_SECONDS: float = 300.0
#: How often an address may ask per hour whether its videos are done. Asking
#: costs nothing at the providers, and a chat limit would end after one video.
OWN_KEY_JOB_CHECKS_PER_HOUR: int = 600
#: Finished videos are held in memory while they pass; this many at a time.
_OWN_KEY_JOB_READS = asyncio.Semaphore(3)
_own_key_job_rl: dict[str, tuple[int, float]] = {}
_own_key_job_rl_lock = asyncio.Lock()
PAID_REQUESTS_REQUIRE_ORIGIN: bool = os.environ.get(
    "PAID_REQUESTS_REQUIRE_ORIGIN", "true"
).strip().lower() not in ("false", "0", "no")
#: Owner-controlled access window (``_utils/_paid_access.py``): in the default
#: ``window`` mode billed backends are in standby until the owner opens a window
#: with ``PROXY_ADMIN_TOKEN``. Problems are logged as codes, never values.
_PAID_ACCESS_SETTINGS, _paid_access_problems = PaidAccessSettings.from_environ(
    os.environ
)
for _problem in _paid_access_problems:
    logger.warning(
        "AI proxy [%s]: billed backends stay in standby until fixed.", _problem
    )
_PAID_ACCESS = PaidAccessGate(_PAID_ACCESS_SETTINGS)
#: Largest chat request read while billed backends are in standby. Only stub
#: models can answer then, so a huge upload would cost the Space memory and
#: bandwidth for nothing; the normal limits apply again once a window opens.
STANDBY_MAX_REQUEST_BYTES: int = max(
    64 * 1024,
    min(_safe_int(os.environ.get("STANDBY_MAX_REQUEST_BYTES"), 1024 * 1024), 1024**3),
)
#: Owner-route requests per client address and hour, successful or not. High
#: enough for a status page that polls every minute; brute force is bounded by
#: the token's strength and the process-wide failure lock, not by this.
PROXY_ADMIN_RATE_LIMIT_PER_HOUR: int = max(
    10, min(_safe_int(os.environ.get("PROXY_ADMIN_RATE_LIMIT_PER_HOUR"), 120), 3600)
)
ZIP_EDIT_RATE_LIMIT_PER_HOUR: int = max(
    1, min(_safe_int(os.environ.get("ZIP_EDIT_RATE_LIMIT_PER_HOUR"), 20), 10_000)
)
PROVIDER_ARTIFACT_RATE_LIMIT_PER_HOUR: int = max(
    1,
    min(_safe_int(os.environ.get("PROVIDER_ARTIFACT_RATE_LIMIT_PER_HOUR"), 10), 10_000),
)
SHARE_RATE_LIMIT_PER_HOUR: int = max(
    1, min(_safe_int(os.environ.get("SHARE_RATE_LIMIT_PER_HOUR"), 10), 10_000)
)
FEEDBACK_REVIEW_RATE_LIMIT_PER_HOUR: int = max(
    1, min(_safe_int(os.environ.get("FEEDBACK_REVIEW_RATE_LIMIT_PER_HOUR"), 20), 10_000)
)
CONTRIBUTION_RATE_LIMIT_PER_HOUR: int = max(
    1, min(_safe_int(os.environ.get("CONTRIBUTION_RATE_LIMIT_PER_HOUR"), 5), 10_000)
)
#: Changes of what was sent have numbers of their own, so that a correction
#: takes nothing away from what a reader may send anew.
FEEDBACK_REVIEW_UPDATE_RATE_LIMIT_PER_HOUR: int = max(
    1,
    min(
        _safe_int(os.environ.get("FEEDBACK_REVIEW_UPDATE_RATE_LIMIT_PER_HOUR"), 40),
        10_000,
    ),
)
CONTRIBUTION_UPDATE_RATE_LIMIT_PER_HOUR: int = max(
    1,
    min(
        _safe_int(os.environ.get("CONTRIBUTION_UPDATE_RATE_LIMIT_PER_HOUR"), 20),
        10_000,
    ),
)
#: Revisions that one contribution or one rating can have; the first counts.
REVIEW_MAX_REVISIONS: int = max(
    1, min(_safe_int(os.environ.get("REVIEW_MAX_REVISIONS"), 20), 1000)
)

#: Whether this proxy forwards the reasoning-control parameters that the
#: documentation panel can send (``reasoning_effort`` for OpenAI-compatible
#: upstreams, ``thinking`` for Anthropic).
#:
#: Configuration
#: -------------
#: HF Spaces -> Settings -> Repository secrets -> add
#: ``REASONING_ENABLED`` = ``true``  (also accepts ``1``, ``yes``)
#:
#: **Operator note** -- Default ``false``, and deliberately so.  A strict
#: upstream rejects a request carrying an unknown top-level field with a 400,
#: so advertising support the upstream does not have would break every chat
#: request rather than degrade one setting.  Turn this on once you know the
#: model behind this proxy accepts the fields.
#:
#: **Developer note** -- This flag only controls what ``/health`` ADVERTISES.
#: The proxy forwards request bodies verbatim either way; it is a transparent
#: pipe, and making it strip or inject fields would break that contract and
#: hide upstream errors from the operator.  The flag exists so the panel can
#: stop relying on a hand-written declaration in a different repository.
#: Whether the deterministic stub responder ("Path 0") is reachable.
#:
#: Configuration
#: -------------
#: HF Spaces -> Settings -> Variables -> add
#: ``STUB_ENABLED`` = ``true``
#:
#: **Operator note** -- Default ``true`` so the documentation panel's built-in
#: diagnostics work out of the box. The stub never forwards upstream and never
#: reads a credential. Set ``STUB_ENABLED=false`` for deployments that do not
#: want the reserved diagnostic namespace reachable. Every stub request is logged.
#:
#: **Developer note** -- ``stub/*`` is a reserved fail-closed namespace. With
#: this off, the proxy returns a local HTTP 503 ``stub_disabled`` response and
#: never forwards the diagnostic request to a real inference provider.
STUB_ENABLED: bool = os.environ.get(
    "STUB_ENABLED",
    "true",
).strip().lower() in ("true", "1", "yes")

REASONING_ENABLED: bool = os.environ.get(
    "REASONING_ENABLED", "false"
).strip().lower() in ("true", "1", "yes")

#: Wire field name for the effort level, when ``REASONING_ENABLED`` is set.
#: Override only for an upstream that renames it.
REASONING_EFFORT_PARAM: str = os.environ.get(
    "REASONING_EFFORT_PARAM", "reasoning_effort"
).strip()

#: Wire field name for the extended-reasoning object.  Set to an empty string
#: for an upstream that offers effort but not a thinking budget.
REASONING_THINKING_PARAM: str = os.environ.get("REASONING_THINKING_PARAM", "").strip()

#: Thinking payload mode advertised to the panel when a Thinking field is
#: configured.  The proxy remains a transparent forwarder; this tells the UI
#: only which validated adapter shape the upstream is known to accept.
_raw_reasoning_thinking_mode = (
    os.environ.get("REASONING_THINKING_MODE", "budget").strip().lower()
)
if _raw_reasoning_thinking_mode not in {"boolean", "adaptive", "budget"}:
    logger.error(
        "AI proxy [REASONING_CONFIG_INVALID]: invalid REASONING_THINKING_MODE; "
        "safe budget mode will be advertised."
    )
    _raw_reasoning_thinking_mode = "budget"
REASONING_THINKING_MODE: str = _raw_reasoning_thinking_mode


def _reasoning_env_int(name: str, default: int) -> int:
    """Return a bounded reasoning integer without logging its raw value."""
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw or default)
    except (TypeError, ValueError):
        logger.error(
            "AI proxy [REASONING_CONFIG_INVALID]: invalid %s; safe default used.",
            name,
        )
        value = default
    return max(500, min(16000, value))


#: Token-budget bounds advertised to the panel. Invalid environment values are
#: fail-soft and privacy-safe: only the fixed option name is logged, never the
#: supplied value or request data.
REASONING_BUDGET_MIN: int = _reasoning_env_int("REASONING_BUDGET_MIN", 500)
REASONING_BUDGET_MAX: int = max(
    REASONING_BUDGET_MIN,
    _reasoning_env_int("REASONING_BUDGET_MAX", 16000),
)

#: Maximum records per contribution POST.
MAX_CONTRIBUTION_RECORDS: int = 100

#: Video generation stays fail-closed unless an operator deliberately enables
#: either the deterministic test backend or an HTTPS upstream generation API.
#: ``stub`` is safe for end-to-end browser testing: it never publishes media.
#: ``upstream`` delegates lifecycle calls to VIDEO_GENERATION_UPSTREAM_URL and
#: keeps any bearer token server-side.
VIDEO_GENERATION_MODE: str = (
    os.environ.get(
        "VIDEO_GENERATION_MODE",
        "disabled",
    )
    .strip()
    .lower()
)
VIDEO_GENERATION_RATE_LIMIT_PER_HOUR: int = max(
    1,
    min(_safe_int(os.environ.get("VIDEO_GENERATION_RATE_LIMIT_PER_HOUR"), 12), 120),
)
DOCUMENT_GENERATION_RATE_LIMIT_PER_HOUR: int = max(
    1,
    min(_safe_int(os.environ.get("DOCUMENT_GENERATION_RATE_LIMIT_PER_HOUR"), 20), 240),
)
VIDEO_GENERATION_TIMEOUT_SECONDS: float = max(
    5.0,
    min(_safe_float(os.environ.get("VIDEO_GENERATION_TIMEOUT_SECONDS"), 600.0), 3600.0),
)
VIDEO_GENERATION_STUB_READY_SECONDS: float = max(
    0.0,
    min(_safe_float(os.environ.get("VIDEO_GENERATION_STUB_READY_SECONDS"), 3.0), 300.0),
)
VIDEO_GENERATION_UPSTREAM_TOKEN: str = os.environ.get(
    "VIDEO_GENERATION_UPSTREAM_TOKEN",
    "",
).strip()
_VIDEO_GENERATION_CONFIG_ERROR: str = ""
_VIDEO_GENERATION_UPSTREAM_URL: str = ""
if VIDEO_GENERATION_MODE not in {"disabled", "stub", "upstream"}:
    _VIDEO_GENERATION_CONFIG_ERROR = "invalid-mode"
    logger.error(
        "AI proxy [VIDEO_GENERATION_CONFIG_INVALID]: unsupported VIDEO_GENERATION_MODE."
    )
    VIDEO_GENERATION_MODE = "disabled"
if VIDEO_GENERATION_MODE == "upstream":
    try:
        _VIDEO_GENERATION_UPSTREAM_URL = normalize_video_upstream_url(
            os.environ.get("VIDEO_GENERATION_UPSTREAM_URL", "")
        )
        if not _VIDEO_GENERATION_UPSTREAM_URL:
            raise VideoGenerationError(
                "VIDEO_UPSTREAM_INVALID", "Video generation upstream is not configured."
            )
    except VideoGenerationError:
        _VIDEO_GENERATION_CONFIG_ERROR = "invalid-upstream"
        logger.error(
            "AI proxy [VIDEO_GENERATION_CONFIG_INVALID]: VIDEO_GENERATION_UPSTREAM_URL is missing or invalid."
        )

_VIDEO_GENERATION_STUB = StubVideoGenerationStore(
    ready_seconds=VIDEO_GENERATION_STUB_READY_SECONDS
)

#: Maximum number of distinct identities kept in each in-memory rate-limit dict.
#: Expired windows are swept before admission; when all remaining entries are
#: live, a new identity fails closed instead of growing the map.  This keeps
#: attacker-controlled identity cardinality strictly O(_MAX_RL_ENTRIES).
_MAX_RL_ENTRIES: int = max(
    128,
    min(
        _safe_int(os.environ.get("RATE_LIMIT_MAX_IDENTITIES"), 10_000),
        50_000,
    ),
)

#: In-memory per-IP rate-limit stores. Raw identities are process-memory only;
#: application logs receive only the existing masked representation.
_chat_rl: dict[str, tuple[int, float]] = {}
_chat_rl_lock = asyncio.Lock()
_zip_edit_rl: dict[str, tuple[int, float]] = {}
_zip_edit_rl_lock = asyncio.Lock()
_provider_artifact_rl: dict[str, tuple[int, float]] = {}
_provider_artifact_rl_lock = asyncio.Lock()
_video_generation_rl: dict[str, tuple[int, float]] = {}
_video_generation_rl_lock = asyncio.Lock()
_audio_generation_rl: dict[str, tuple[int, float]] = {}
_audio_generation_rl_lock = asyncio.Lock()
_document_generation_rl: dict[str, tuple[int, float]] = {}
_document_generation_rl_lock = asyncio.Lock()
# AI Learn publication is intentionally privacy-minimal. In local limiter mode
# never keep the raw client address as a dictionary key; retain only a
# process-secret, abuse-scope-specific HMAC pseudonym. The key is never
# serialized or logged and rotates on process restart. Shared Redis mode uses
# a stable deployment-secret, publication-scope HMAC before the generic Redis
# limiter adds its own HMAC, preventing cross-scope key correlation.
_learn_publication_local_identity_secret: bytes = secrets.token_bytes(32)
_learn_publication_rl: dict[str, tuple[int, float]] = {}
_learn_publication_rl_lock = asyncio.Lock()
# Generic page feedback keeps durable event identity separate from abuse-control
# identity. Only a process-secret HMAC pseudonym and request commitment enter
# the short-lived limiter state; neither is written to feedback records.
_page_feedback_local_identity_secret: bytes = secrets.token_bytes(32)
_page_feedback_rl: dict[str, tuple[int, float]] = {}
_page_feedback_rl_lock = asyncio.Lock()
_page_feedback_retry_rl: dict[tuple[str, str], tuple[int, float]] = {}
_page_feedback_retry_rl_lock = asyncio.Lock()
_PAGE_FEEDBACK_SAME_REQUEST_RETRIES = 3
_PAGE_FEEDBACK_MAX_RETRY_KEYS = max(256, min(_MAX_RL_ENTRIES * 5, 50_000))
_PAGE_FEEDBACK_RETRY_PRUNE_INTERVAL_SECONDS = 60.0
_PAGE_FEEDBACK_RETRY_WINDOW_SECONDS = 3600.0
_page_feedback_retry_last_prune = 0.0
_contrib_rl: dict[str, tuple[int, float]] = {}
_contrib_rl_lock = asyncio.Lock()
_feedback_review_rl: dict[str, tuple[int, float]] = {}
_feedback_review_rl_lock = asyncio.Lock()
_contrib_update_rl: dict[str, tuple[int, float]] = {}
_contrib_update_rl_lock = asyncio.Lock()
_feedback_review_update_rl: dict[str, tuple[int, float]] = {}
_feedback_review_update_rl_lock = asyncio.Lock()
#: One deployment-wide counter for the spend guard (a single identity, so it
#: cannot be split by rotating client addresses).
_paid_rl: dict[str, tuple[int, float]] = {}
_paid_rl_lock = asyncio.Lock()
_owner_rl: dict[str, tuple[int, float]] = {}
_owner_rl_lock = asyncio.Lock()
_PAID_IDENTITY = "deployment"
_PAID_WINDOW_SECONDS = 86_400

#: Optional shared rate-limit authority. Configuration errors are retained as
#: bounded codes and cause every rate-limited route to fail closed in redis mode.
_RATE_LIMIT_CONFIG_ERROR: str = ""
_SHARED_RATE_LIMITER: RedisRateLimiter | None = None
_SHARED_RATE_LIMITER_READY: bool = False
if RATE_LIMIT_BACKEND == "redis":
    try:
        _SHARED_RATE_LIMITER = RedisRateLimiter(
            RATE_LIMIT_REDIS_URL,
            identity_secret=RATE_LIMIT_IDENTITY_SECRET,
            key_prefix=RATE_LIMIT_KEY_PREFIX,
            socket_timeout_seconds=RATE_LIMIT_REDIS_TIMEOUT_SECONDS,
            require_tls=REDIS_REQUIRE_TLS,
        )
    except RateLimitBackendError as _rl_exc:
        _RATE_LIMIT_CONFIG_ERROR = _rl_exc.code
elif RATE_LIMIT_BACKEND != "local":
    _RATE_LIMIT_CONFIG_ERROR = "UNSUPPORTED_RATE_LIMIT_BACKEND"

#: Mutable contribution receipt control plane.  The default ``memory`` mode
#: preserves compatibility and intentionally remains process-local.  SQLite is
#: the local transactional/restart-durable option.  Redis is the shared atomic
#: cross-replica authority when configured with a dedicated HMAC key; deployments
#: may require either property explicitly and fail closed when it is unavailable.
#: External Redis persistence/durability is a separate operator guarantee.
_CONTRIBUTION_LEDGER_CONFIG_ERROR: str = ""
_CONTRIBUTION_LEDGER_READY: bool = False
try:
    _CONTRIBUTION_LEDGER = build_contribution_ledger(
        CONTRIBUTION_LEDGER_BACKEND,
        sqlite_path=CONTRIBUTION_LEDGER_SQLITE_PATH,
        redis_url=CONTRIBUTION_LEDGER_REDIS_URL,
        redis_key_secret=CONTRIBUTION_LEDGER_KEY_SECRET,
        redis_key_prefix=CONTRIBUTION_LEDGER_KEY_PREFIX,
        redis_timeout_seconds=CONTRIBUTION_LEDGER_REDIS_TIMEOUT_SECONDS,
        operation_lease_seconds=CONTRIBUTION_OPERATION_LEASE_SECONDS,
        require_redis_tls=REDIS_REQUIRE_TLS,
        max_pending_entries=CONTRIBUTION_QUARANTINE_MAX_ENTRIES,
        max_pending_bytes=CONTRIBUTION_QUARANTINE_MAX_TOTAL_BYTES,
        max_receipts=CONTRIBUTION_LEDGER_MAX_RECEIPTS,
        terminal_retention_seconds=CONTRIBUTION_LEDGER_TERMINAL_RETENTION_SECONDS,
    )
except ContributionLedgerError as _ledger_exc:
    _CONTRIBUTION_LEDGER_CONFIG_ERROR = _ledger_exc.code
    _CONTRIBUTION_LEDGER = build_contribution_ledger(
        "memory",
        sqlite_path=CONTRIBUTION_LEDGER_SQLITE_PATH,
        max_pending_entries=CONTRIBUTION_QUARANTINE_MAX_ENTRIES,
        max_pending_bytes=CONTRIBUTION_QUARANTINE_MAX_TOTAL_BYTES,
        max_receipts=CONTRIBUTION_LEDGER_MAX_RECEIPTS,
        terminal_retention_seconds=CONTRIBUTION_LEDGER_TERMINAL_RETENTION_SECONDS,
    )

# Compatibility-only inspection alias used by older tests/debug tooling. Routes
# never use this mapping as authority. It is populated only by memory backend.
_contrib_quarantine: dict[str, dict[str, Any]] = getattr(
    _CONTRIBUTION_LEDGER, "entries", {}
)

_FEEDBACK_REVIEW_LEDGER_CONFIG_ERROR: str = ""
_FEEDBACK_REVIEW_LEDGER_READY: bool = False
try:
    _FEEDBACK_REVIEW_LEDGER = build_contribution_ledger(
        FEEDBACK_REVIEW_LEDGER_BACKEND,
        sqlite_path=FEEDBACK_REVIEW_LEDGER_SQLITE_PATH,
        redis_url=FEEDBACK_REVIEW_LEDGER_REDIS_URL,
        redis_key_secret=FEEDBACK_REVIEW_LEDGER_KEY_SECRET,
        redis_key_prefix=FEEDBACK_REVIEW_LEDGER_KEY_PREFIX,
        redis_timeout_seconds=CONTRIBUTION_LEDGER_REDIS_TIMEOUT_SECONDS,
        operation_lease_seconds=CONTRIBUTION_OPERATION_LEASE_SECONDS,
        require_redis_tls=REDIS_REQUIRE_TLS,
        max_pending_entries=max(128, CONTRIBUTION_QUARANTINE_MAX_ENTRIES),
        max_pending_bytes=max(4 * 1024 * 1024, CONTRIBUTION_QUARANTINE_MAX_TOTAL_BYTES),
        max_receipts=FEEDBACK_REVIEW_LEDGER_MAX_RECEIPTS,
        terminal_retention_seconds=CONTRIBUTION_LEDGER_TERMINAL_RETENTION_SECONDS,
    )
except ContributionLedgerError as _feedback_ledger_exc:
    _FEEDBACK_REVIEW_LEDGER_CONFIG_ERROR = _feedback_ledger_exc.code
    _FEEDBACK_REVIEW_LEDGER = build_contribution_ledger(
        "memory",
        sqlite_path=FEEDBACK_REVIEW_LEDGER_SQLITE_PATH,
        max_pending_entries=max(128, CONTRIBUTION_QUARANTINE_MAX_ENTRIES),
        max_pending_bytes=max(4 * 1024 * 1024, CONTRIBUTION_QUARANTINE_MAX_TOTAL_BYTES),
        max_receipts=FEEDBACK_REVIEW_LEDGER_MAX_RECEIPTS,
        terminal_retention_seconds=CONTRIBUTION_LEDGER_TERMINAL_RETENTION_SECONDS,
    )

#: In-memory per-IP rate-limit store for share endpoint.
_share_rl: dict[str, tuple[int, float]] = {}
_share_rl_lock = asyncio.Lock()

#: Global Share lifecycle control plane.  The compatibility alias below is
#: populated only by the memory backend; routes never use it as authority.
_SHARE_STORE_CONFIG_ERROR: str = ""
_SHARE_STORE_READY: bool = False
try:
    _SHARE_STORE = build_share_store(
        SHARE_STORE_BACKEND,
        sqlite_path=SHARE_STORE_SQLITE_PATH,
        redis_url=SHARE_STORE_REDIS_URL,
        redis_key_prefix=SHARE_STORE_KEY_PREFIX,
        redis_timeout_seconds=SHARE_STORE_REDIS_TIMEOUT_SECONDS,
        redis_durable_confirmed=SHARE_REDIS_DURABILITY_CONFIRMED,
        require_redis_tls=REDIS_REQUIRE_TLS,
        max_entries=SHARE_MAX_ENTRIES,
        max_total_bytes=SHARE_MAX_TOTAL_BYTES,
    )
except ShareStoreError as _share_store_exc:
    _SHARE_STORE_CONFIG_ERROR = _share_store_exc.code
    _SHARE_STORE = build_share_store(
        "memory",
        sqlite_path=SHARE_STORE_SQLITE_PATH,
        max_entries=SHARE_MAX_ENTRIES,
        max_total_bytes=SHARE_MAX_TOTAL_BYTES,
    )
_share_store: dict[str, dict[str, Any]] = getattr(_SHARE_STORE, "entries", {})
_share_store_lock = asyncio.Lock()  # compatibility-only test/debug symbol

#: Provider-generated artifact lifecycle authority. Memory is compatibility-only
#: and process-local. Redis is the shared atomic cross-replica authority.
_PROVIDER_ARTIFACT_LIFECYCLE_CONFIG_ERROR: str = ""
_PROVIDER_ARTIFACT_LIFECYCLE_READY: bool = False
try:
    _PROVIDER_ARTIFACT_LIFECYCLE = build_provider_artifact_lifecycle_registry(
        PROVIDER_ARTIFACT_LIFECYCLE_BACKEND,
        redis_url=PROVIDER_ARTIFACT_LIFECYCLE_REDIS_URL,
        redis_key_prefix=PROVIDER_ARTIFACT_LIFECYCLE_KEY_PREFIX,
        redis_timeout_seconds=PROVIDER_ARTIFACT_LIFECYCLE_REDIS_TIMEOUT_SECONDS,
        require_redis_tls=REDIS_REQUIRE_TLS,
        redis_cluster_mode=PROVIDER_ARTIFACT_LIFECYCLE_REDIS_TOPOLOGY == "cluster",
    )
except ProviderArtifactError as _provider_artifact_lifecycle_exc:
    _PROVIDER_ARTIFACT_LIFECYCLE_CONFIG_ERROR = _provider_artifact_lifecycle_exc.code
    _PROVIDER_ARTIFACT_LIFECYCLE = build_provider_artifact_lifecycle_registry("memory")

#: Strong references for storage tasks shielded from client disconnects.
#: asyncio.shield() alone protects cancellation propagation, but retaining the
#: Task explicitly guarantees the event loop can keep it alive until completion.
_storage_tasks: set[asyncio.Task[Any]] = set()


async def _persist_storage_record(
    *,
    kind: str,
    content: bytes,
    commit_message: str,
    path_timestamp: float | None = None,
):
    """Run one storage write independently of the request socket lifetime."""
    task = asyncio.create_task(
        _STORAGE.write(
            kind=kind,
            content=content,
            commit_message=commit_message,
            path_timestamp=path_timestamp,
        )
    )
    _storage_tasks.add(task)
    task.add_done_callback(_storage_tasks.discard)
    return await asyncio.shield(task)


# ─────────────────────────────────────────────────────────────────────────────
# Storage target normalization. Invalid multi-target configuration degrades to
# the legacy Hugging Face target rather than preventing inference from starting.
try:
    _storage_targets = load_storage_targets(
        RECORD_STORAGE_TARGETS,
        legacy_repo=TRAINING_DATASET_REPO,
        legacy_token=HF_DATASET_TOKEN,
        legacy_token_type=HF_DATASET_TOKEN_TYPE,
    )
except StorageConfigError as _storage_exc:
    logger.error("Record storage configuration rejected: code=%s", str(_storage_exc))
    _storage_targets = load_storage_targets(
        "",
        legacy_repo=TRAINING_DATASET_REPO,
        legacy_token=HF_DATASET_TOKEN,
        legacy_token_type=HF_DATASET_TOKEN_TYPE,
    )
_STORAGE = StorageCoordinator(_storage_targets)

# Startup validation — fail fast with actionable messages
# ─────────────────────────────────────────────────────────────────────────────

_validate_env(BACKEND_URL, HF_TOKEN, HF_SPACES_MODEL_URL)
if BACKEND_AUTH_TOKEN:
    _validate_credential_destination(
        BACKEND_URL, credential_kind="BACKEND_AUTH_TOKEN", allow_local_http=True
    )
if HF_SPACES_AUTH_TOKEN:
    _validate_credential_destination(
        HF_SPACES_MODEL_URL, credential_kind="HF_SPACES_AUTH_TOKEN"
    )
if HF_TOKEN:
    _validate_credential_destination(HF_BASE, credential_kind="HF_TOKEN")

# Token-type least-privilege validation.  Runs after _validate_env confirms
# that routing is viable.  Issues are logged at WARNING or ERROR level but
# never block startup — the proxy starts in degraded mode so operators can
# read the log and fix the configuration without a redeploy loop.
# RECORD_STORAGE_TARGETS is authoritative when present.  Keep
# TRAINING_DATASET_REPO available for legacy discovery/rollback, but do not run
# the legacy HF token-consistency checks against it when provider-neutral
# storage is active: those writes use each target's token_env instead.
_LEGACY_HF_STORAGE_ACTIVE: bool = bool(
    TRAINING_DATASET_REPO and not RECORD_STORAGE_TARGETS
)
_token_config_issues: list[str] = _validate_token_config(
    HF_TOKEN,
    HF_DATASET_TOKEN,
    TRAINING_DATASET_REPO if _LEGACY_HF_STORAGE_ACTIVE else "",
    hf_token_type=HF_TOKEN_TYPE,
    hf_write_token_type=HF_DATASET_TOKEN_TYPE,
)
for _issue in _token_config_issues:
    _log_level = logging.ERROR if _issue.startswith("ERROR:") else logging.WARNING
    logger.log(_log_level, "Startup token-config check: %s", _issue)

if not BACKEND_URL and not HF_TOKEN:
    logger.warning(
        "HF_TOKEN is not set. Standard provider inference is unavailable; "
        "custom model-space routing remains configured=%s namespace_count=%d.",
        bool(HF_SPACES_MODEL_URL),
        len(HF_SPACES_MODEL_NAMESPACES),
    )


def is_read_only(token_type: str = HF_DATASET_TOKEN_TYPE):
    """is_read_only."""
    return token_type == "read"  # ruff: ignore[hardcoded-password-string]


if (
    _LEGACY_HF_STORAGE_ACTIVE
    and HF_DATASET_TOKEN
    and is_read_only(HF_DATASET_TOKEN_TYPE)
):
    logger.error(
        "Dataset persistence token is read-only; configure a repo-scoped "
        "fine-grained token or a classic write token."
    )

if _LEGACY_HF_STORAGE_ACTIVE and not HF_DATASET_TOKEN:
    logger.warning(
        "Legacy HF record storage is configured but no dataset token is present. "
        "POST /v1/contribute will return 503 until a write-capable token is configured."
    )
elif _LEGACY_HF_STORAGE_ACTIVE and (HF_DATASET_TOKEN_EXPLICIT or HF_WRITE_TOKEN):
    logger.info(
        "Legacy HF record storage enabled with a dedicated dataset token "
        "(inference_type=%s dataset_type=%s).",
        HF_TOKEN_TYPE,
        HF_DATASET_TOKEN_TYPE,
    )
elif _LEGACY_HF_STORAGE_ACTIVE:
    logger.warning(
        "Legacy HF record storage is using the inference-token fallback "
        "(token_type=%s). Prefer a repo-scoped fine-grained dataset token.",
        HF_TOKEN_TYPE,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Shared HTTP client — lifecycle managed by FastAPI lifespan
# ─────────────────────────────────────────────────────────────────────────────

#: Module-level reference to the shared httpx client.
#: Created with ``timeout=None`` so all timeout control is per-request.
_http_client: httpx.AsyncClient | None = None


def _is_non_root_process() -> bool:
    """Return a coarse least-privilege process fact without exposing the UID."""
    geteuid = getattr(os, "geteuid", None)
    if geteuid is None:  # pragma: no cover - Windows/non-POSIX deployment
        return True
    try:
        return int(geteuid()) != 0
    # defensive platform fallback
    except Exception:  # pragma: no cover # ruff: ignore[blind-except]
        return False


def _deployment_policy_error() -> str:
    """Return one bounded hardening-policy code, or ``""`` when satisfied."""
    if not _DEPLOYMENT_PROFILE_VALID:
        return "DEPLOYMENT_PROFILE_INVALID"
    if REQUIRE_NON_ROOT and not _is_non_root_process():
        return "ROOT_PROCESS_FORBIDDEN"
    if DEPLOYMENT_STRICT and _allowed_origins == ["*"]:
        return "CORS_WILDCARD_FORBIDDEN"
    if DEPLOYMENT_STRICT and SHARE_ALLOW_OPAQUE_ORIGIN_WRITE:
        return "OPAQUE_ORIGIN_WRITE_FORBIDDEN"
    return ""


def _deployment_public_status() -> dict[str, Any]:
    """Expose coarse hardening facts only; never paths, hosts, credentials or UIDs."""
    code = _deployment_policy_error()
    return {
        "profile": DEPLOYMENT_PROFILE if _DEPLOYMENT_PROFILE_VALID else "invalid",
        "strict": DEPLOYMENT_STRICT,
        "non_root": _is_non_root_process(),
        "non_root_required": REQUIRE_NON_ROOT,
        "redis_tls_required": REDIS_REQUIRE_TLS,
        "policy_ready": not bool(code),
    }


@asynccontextmanager
async def _lifespan(  # ruff: ignore[too-many-branches]
    app: FastAPI,
) -> AsyncGenerator[None, None]:
    """
    Create and close the shared HTTP client on application startup / shutdown.

    Parameters
    ----------
    app : FastAPI
        The FastAPI application instance.

    Notes
    -----
    **Developer note** — The client is created with ``timeout=None`` so
    that every request supplies its own :class:`httpx.Timeout` object.
    This allows concurrent Path 2 requests (600 s) and Path 3 requests
    (120 s) to coexist on the same client without either blocking the other.
    """
    global _http_client, _SHARED_RATE_LIMITER_READY, _CONTRIBUTION_LEDGER_READY, _FEEDBACK_REVIEW_LEDGER_READY, _SHARE_STORE_READY, _PROVIDER_ARTIFACT_LIFECYCLE_READY  # noqa: PLW0603
    _deployment_error = _deployment_policy_error()
    if _deployment_error:
        logger.critical(
            "Deployment hardening policy rejected startup: code=%s", _deployment_error
        )
        raise RuntimeError(_deployment_error)
    _http_client = httpx.AsyncClient(follow_redirects=False)
    _STORAGE.set_client(_http_client)
    # Provider capability planning does not grant I/O authority.  Enable only
    # executors explicitly authorized by the deployment's pinned upstream.
    _configure_resource_executors(_http_client)
    try:
        await _PROVIDER_ARTIFACT_LIFECYCLE.initialize()
        _PROVIDER_ARTIFACT_LIFECYCLE_READY = True
    except ProviderArtifactError as exc:
        _PROVIDER_ARTIFACT_LIFECYCLE_READY = False
        logger.error(
            "Provider artifact lifecycle backend unavailable: code=%s", exc.code
        )
    _configure_provider_artifact_outputs(_http_client)
    # Read every live model list before serving; a failure leaves that list empty
    # (fail closed) and its background task keeps trying every TTL. The first
    # reads run together, so one slow provider does not add to another's wait.
    catalogs = _live_catalogs()
    await asyncio.gather(*(c.refresh(_http_client) for c in catalogs.values()))
    for endpoint_id, catalog in catalogs.items():
        logger.info(
            "Model catalog: endpoint=%s state=%s models=%d",
            endpoint_id,
            catalog.state(),
            len(catalog.models()),
        )
    catalog_tasks = [
        asyncio.create_task(c.run(_http_client)) for c in catalogs.values()
    ]
    global _AUDIO_GENERATION_SERVICE  # ruff: ignore[global-statement]
    _AUDIO_GENERATION_SERVICE = AudioGenerationService(
        registry=_PROVIDER_ARTIFACT_OUTPUT_REGISTRY,
        model_allowed=_any_site_model_allowed,
    )
    if _RESOURCE_EXECUTOR_REGISTRY.execution_state("openai") == "enabled":
        logger.info(
            "OpenAI first-class resource executor enabled for the pinned official backend."
        )
    if _RESOURCE_EXECUTOR_REGISTRY.execution_state("anthropic") == "enabled":
        logger.info(
            "Anthropic first-class resource executor enabled for the pinned official backend."
        )
    if _RESOURCE_EXECUTOR_REGISTRY.execution_state("gemini") == "enabled":
        logger.info(
            "Gemini first-class resource executor enabled for the pinned official backend."
        )
    if _RESOURCE_EXECUTOR_REGISTRY.execution_state("huggingface") == "enabled":
        logger.info(
            "Hugging Face task-aware Chat/VLM executor enabled for the official router."
        )
    if (
        RATE_LIMIT_BACKEND == "redis"
        and _SHARED_RATE_LIMITER is not None
        and not _RATE_LIMIT_CONFIG_ERROR
    ):
        try:
            await _SHARED_RATE_LIMITER.initialize()
            _SHARED_RATE_LIMITER_READY = True
        except RateLimitBackendError as exc:
            _SHARED_RATE_LIMITER_READY = False
            logger.error(
                "Shared rate limiter unavailable at startup: code=%s", exc.code
            )
    try:
        await _CONTRIBUTION_LEDGER.initialize()
        _CONTRIBUTION_LEDGER_READY = True
    except ContributionLedgerError as exc:
        _CONTRIBUTION_LEDGER_READY = False
        logger.error("Contribution lifecycle backend unavailable: code=%s", exc.code)
    try:
        await _FEEDBACK_REVIEW_LEDGER.initialize()
        _FEEDBACK_REVIEW_LEDGER_READY = True
    except ContributionLedgerError as exc:
        _FEEDBACK_REVIEW_LEDGER_READY = False
        logger.error("Feedback review lifecycle backend unavailable: code=%s", exc.code)
    try:
        await _SHARE_STORE.initialize()
        _SHARE_STORE_READY = True
    except ShareStoreError as exc:
        _SHARE_STORE_READY = False
        logger.error("Global Share lifecycle backend unavailable: code=%s", exc.code)
    await _STORAGE.initialize()
    for _storage_target in _STORAGE.manifest().get("targets", []):
        _cap = (_storage_target.get("token") or {}).get("write_capability") or "unknown"
        if _cap in {"missing-token", "denied", "denied-read-token"}:
            logger.error(
                "Record storage target unavailable: provider=%s code=%s",
                _storage_target.get("provider") or "unknown",
                _cap,
            )
        elif _cap in {"unverified", "legacy-unverified"}:
            logger.warning(
                "Record storage capability not pre-verified: provider=%s code=%s",
                _storage_target.get("provider") or "unknown",
                _cap,
            )
    _ledger_manifest = _CONTRIBUTION_LEDGER.manifest()
    if _CONTRIBUTION_LEDGER_CONFIG_ERROR:
        logger.error(
            "Contribution lifecycle backend invalid: code=%s",
            _CONTRIBUTION_LEDGER_CONFIG_ERROR,
        )
    if CONTRIBUTION_REQUIRE_DURABLE and not bool(_ledger_manifest.get("durable")):
        logger.error(
            "Contribution intake requires durable lifecycle storage but configured backend is non-durable."
        )
    if CONTRIBUTION_REQUIRE_SHARED and not (
        bool(_ledger_manifest.get("shared"))
        and bool(_ledger_manifest.get("authoritative"))
        and _CONTRIBUTION_LEDGER_READY
    ):
        logger.error(
            "Contribution intake requires shared authoritative lifecycle storage but it is unavailable."
        )
    logger.info(
        "Contribution lifecycle ready: backend=%s durability=%s shared=%s",
        _ledger_manifest.get("backend"),
        _ledger_manifest.get("durability"),
        bool(_ledger_manifest.get("shared")),
    )
    _feedback_review_manifest = _FEEDBACK_REVIEW_LEDGER.manifest()
    if _FEEDBACK_REVIEW_LEDGER_CONFIG_ERROR:
        logger.error(
            "Feedback review lifecycle backend invalid: code=%s",
            _FEEDBACK_REVIEW_LEDGER_CONFIG_ERROR,
        )
    if FEEDBACK_REVIEW_REQUIRE_DURABLE and not bool(
        _feedback_review_manifest.get("durable")
    ):
        logger.error(
            "Feedback review requires durable lifecycle storage but configured backend is non-durable."
        )
    if FEEDBACK_REVIEW_REQUIRE_SHARED and not (
        bool(_feedback_review_manifest.get("shared"))
        and bool(_feedback_review_manifest.get("authoritative"))
        and _FEEDBACK_REVIEW_LEDGER_READY
    ):
        logger.error(
            "Feedback review requires shared authoritative lifecycle storage but it is unavailable."
        )
    logger.info(
        "Feedback review lifecycle ready: mode=%s backend=%s durability=%s shared=%s",
        FEEDBACK_REVIEW_MODE,
        _feedback_review_manifest.get("backend"),
        _feedback_review_manifest.get("durability"),
        bool(_feedback_review_manifest.get("shared")),
    )
    _share_manifest = _SHARE_STORE.manifest()
    if _SHARE_STORE_CONFIG_ERROR:
        logger.error(
            "Global Share lifecycle backend invalid: code=%s", _SHARE_STORE_CONFIG_ERROR
        )
    if SHARE_REQUIRE_DURABLE and not bool(_share_manifest.get("durable")):
        logger.error(
            "Global Share requires durable storage but configured backend is non-durable."
        )
    if SHARE_REQUIRE_SHARED and not (
        bool(_share_manifest.get("shared"))
        and bool(_share_manifest.get("authoritative"))
        and _SHARE_STORE_READY
    ):
        logger.error(
            "Global Share requires shared authoritative storage but it is unavailable."
        )
    logger.info(
        "Global Share lifecycle ready: backend=%s durability=%s shared=%s",
        _share_manifest.get("backend"),
        _share_manifest.get("durability"),
        bool(_share_manifest.get("shared")),
    )
    _artifact_lifecycle_manifest = _PROVIDER_ARTIFACT_LIFECYCLE.manifest()
    if _PROVIDER_ARTIFACT_LIFECYCLE_CONFIG_ERROR:
        logger.error(
            "Provider artifact lifecycle backend invalid: code=%s",
            _PROVIDER_ARTIFACT_LIFECYCLE_CONFIG_ERROR,
        )
    if PROVIDER_ARTIFACT_LIFECYCLE_REQUIRE_SHARED and not (
        bool(_artifact_lifecycle_manifest.get("shared"))
        and bool(_artifact_lifecycle_manifest.get("authoritative"))
        and _PROVIDER_ARTIFACT_LIFECYCLE_READY
    ):
        logger.error(
            "Provider artifact output requires shared lifecycle authority but it is unavailable."
        )
    logger.info(
        "Provider artifact lifecycle ready: backend=%s shared=%s authoritative=%s",
        _artifact_lifecycle_manifest.get("backend"),
        bool(_artifact_lifecycle_manifest.get("shared")),
        bool(_artifact_lifecycle_manifest.get("authoritative")),
    )
    _rl_manifest = (
        _SHARED_RATE_LIMITER.manifest()
        if _SHARED_RATE_LIMITER is not None
        else {
            "backend": "local",
            "shared": False,
            "authoritative": False,
            "consistency_scope": "process_local",
        }
    )
    logger.info(
        "Rate limit control plane: backend=%s shared=%s authoritative=%s ready=%s",
        _rl_manifest.get("backend"),
        bool(_rl_manifest.get("shared")),
        bool(_rl_manifest.get("authoritative")),
        RATE_LIMIT_BACKEND == "local" or _SHARED_RATE_LIMITER_READY,
    )
    logger.info(
        "Proxy v%s started. HTTP client ready (timeout=per-request).",
        PROXY_VERSION,
    )
    logger.info(
        "Contribution review workflow: mode=%s provider=%s canonical_branch=%s",
        CONTRIBUTION_REVIEW_MODE,
        getattr(getattr(_STORAGE, "primary", None), "provider", "none"),
        getattr(getattr(_STORAGE, "primary", None), "branch", "none"),
    )
    logger.info(
        "Routing initialized: backend_configured=%s | model_space_configured=%s | "
        "hf_token_set=%s hf_token_type=%s | dataset_token_set=%s dataset_token_type=%s | "
        "allowed_model_count=%d namespace_count=%d",
        bool(BACKEND_URL),
        bool(HF_SPACES_MODEL_URL),
        bool(HF_TOKEN),
        HF_TOKEN_TYPE,
        bool(HF_DATASET_TOKEN),
        HF_DATASET_TOKEN_TYPE,
        len(ALLOWED_MODELS),
        len(HF_SPACES_MODEL_NAMESPACES),
    )
    logger.info(
        "Timeouts (seconds): path1=%s | path2=%s | path3=%s | "
        "connect=%s | write=%s | pool=%s",
        _proxy_timeout_secs,
        _path2_timeout_secs,
        _path3_timeout_secs,
        _connect_timeout_secs,
        _write_timeout_secs,
        _pool_timeout_secs,
    )
    logger.info(
        "HTTP transport ready: httpx=%s | protocol_retries=%d",
        getattr(httpx, "__version__", "unknown"),
        _protocol_retries,
    )
    try:
        yield
    finally:
        for catalog_task in catalog_tasks:
            catalog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await catalog_task
        await _STORAGE.close()
        await _CONTRIBUTION_LEDGER.close()
        _CONTRIBUTION_LEDGER_READY = False
        await _FEEDBACK_REVIEW_LEDGER.close()
        _FEEDBACK_REVIEW_LEDGER_READY = False
        await _SHARE_STORE.close()
        _SHARE_STORE_READY = False
        if _SHARED_RATE_LIMITER is not None:
            await _SHARED_RATE_LIMITER.close()
        _SHARED_RATE_LIMITER_READY = False
        _RESOURCE_EXECUTOR_REGISTRY.unregister("openai")
        _RESOURCE_EXECUTOR_REGISTRY.unregister("anthropic")
        _RESOURCE_EXECUTOR_REGISTRY.unregister("gemini")
        _RESOURCE_EXECUTOR_REGISTRY.unregister("huggingface")
        _PROVIDER_ARTIFACT_OUTPUT_REGISTRY.clear()
        await _PROVIDER_ARTIFACT_LIFECYCLE.close()
        _PROVIDER_ARTIFACT_LIFECYCLE_READY = False
        await _http_client.aclose()
        _STORAGE.set_client(None)
        _http_client = None
        logger.info("Proxy shutdown. HTTP client closed.")


# ─────────────────────────────────────────────────────────────────────────────
# Application
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="sphinx-ai-assistant proxy",
    description=(
        "Server-authoritative chat proxy for sphinx-ai-assistant. "
        "Routes to HF Serverless Inference API, a custom ai-model Space, "
        "or an explicit backend URL based on the model namespace."
    ),
    version=PROXY_VERSION,
    lifespan=_lifespan,
    docs_url=None,
    redoc_url=None,
    # No reader: the README documents the routes, and a schema would list
    # every route, owner ones included, to anyone.
    openapi_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_allowed_origins,
    allow_methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    # Authorization added for write endpoints (POST /v1/feedback, POST /v1/contribute)
    # that validate a Bearer token.  Without this the browser preflight rejects
    # requests containing Authorization headers before the handler runs.
    # HEAD added so the JS _pingUrl health-check and the HF Space internal health
    # monitor can send cross-origin HEAD / and HEAD /health without a CORS error.
    # PATCH added for PATCH /v1/share/{uuid} (content update, URL preserved).
    allow_headers=[
        "Content-Type",
        "Authorization",
        "X-Share-Edit-Token",
        "X-Contribution-Delete-Token",
        "X-Feedback-Review-Token",
        "X-AI-Operation-Id",
        "X-AI-Resource-Id",
        "X-AI-Management-Token-Hash",
        "X-AI-Operation-Created-At",
        "Idempotency-Key",
        "X-Generation-Capability",
        "X-Artifact-Capability",
        PROVIDER_HEADER,
        KEY_HEADER,
    ],
    expose_headers=[
        "Content-Disposition",
        "X-AI-Artifact-Contract",
        "X-AI-Artifact-Receipt",
        "X-AI-Artifact-SHA256",
        "X-AI-Answered-By",
        "Retry-After",
    ],
    allow_credentials=False,
)


@app.middleware("http")
async def _browser_origin_guard(request: Request, call_next):
    """Reject disallowed browser origins before handlers perform work/writes."""
    if not _origin_allowed(request):
        raw_origin = request.headers.get("origin", "").strip()
        if raw_origin == "null":
            mode = _opaque_share_request_mode(request)
            detail = (
                "Opaque browser origin not allowed. Read-only local-file Share "
                "compatibility requires SHARE_ALLOW_OPAQUE_ORIGIN=true. "
                + (
                    "Opaque-origin mutation additionally requires the high-risk "
                    "SHARE_ALLOW_OPAQUE_ORIGIN_WRITE=true opt-in, which strict deployments forbid."
                    if mode == "write"
                    else "This compatibility also admits sandboxed opaque documents, so keep it off unless required."
                )
            )
        else:
            detail = (
                "Origin not allowed. Official Scikit-Plots documentation origins are built in. "
                "For local browser development, add the exact loopback origin to LOCAL_DEV_ORIGINS "
                "(for example http://127.0.0.1:8000); for other sites use ALLOWED_ORIGINS."
            )
        return JSONResponse(
            {"detail": detail},
            status_code=403,
            headers={"Cache-Control": "no-store"},
        )
    return await call_next(request)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _live_catalogs() -> dict[str, BackendModelCatalog]:
    """Return every live model list this deployment keeps, by endpoint id."""
    catalogs = {
        endpoint_id: endpoint.catalog
        for endpoint_id, endpoint in DECLARED_ENDPOINTS.items()
        if endpoint.catalog is not None
    }
    if _BACKEND_MODELS is not None:
        catalogs["backend"] = _BACKEND_MODELS
    if _HF_MODELS is not None:
        catalogs["huggingface"] = _HF_MODELS
    return catalogs


def _any_site_model_allowed(model: str) -> bool:
    """Return whether any site of this deployment may name *model*.

    The audio job service has no request to read a site from; its route checks
    the calling site first (:func:`_resource_model_allowed`).
    """
    endpoints, plain = narrow(
        (*DECLARED_ENDPOINTS.values(), *_builtin_endpoints().values()), model
    )
    return _resource_model_allowed(plain, endpoints)


def _make_timeout(read_s: float) -> httpx.Timeout:
    """
    Build a per-request :class:`httpx.Timeout` with the given read timeout.

    Parameters
    ----------
    read_s : float
        Read timeout in seconds for this specific request.

    Returns
    -------
    httpx.Timeout
        Fully specified timeout with connect, read, write, and pool phases.

    Notes
    -----
    **Developer note** — connect, write, and pool timeouts are shared
    across all paths because they do not vary by inference speed.  Only
    the read timeout varies: long (600 s) for CPU inference (Path 2),
    short (120 s) for GPU inference (Path 3).
    """
    return httpx.Timeout(
        connect=_connect_timeout_secs,
        read=read_s,
        write=_write_timeout_secs,
        pool=_pool_timeout_secs,
    )


async def _validated_body(request: Request) -> bytes:
    """
    FastAPI dependency: read and validate the request body size.

    Parameters
    ----------
    request : Request
        The incoming FastAPI request.

    Returns
    -------
    bytes
        The raw request body.

    Raises
    ------
    HTTPException
        HTTP 413 when the body exceeds :data:`MAX_BODY_BYTES`.
    """
    return await _read_limited_body(request, MAX_BODY_BYTES, "Request")


def _local_protocol_reason(exc: BaseException) -> str:
    """Map a HTTPX local protocol exception to a privacy-safe fixed reason.

    HTTP protocol exception messages may contain a rejected header value, so
    callers must never log the raw exception text.  This helper inspects it
    only to return one of a small fixed set of diagnostic labels.
    """
    text = str(exc).lower()
    if "illegal header value" in text:
        return "illegal-header"
    if "content-length" in text and "too much data" in text:
        return "content-length-overrun"
    if "content-length" in text and "too little data" in text:
        return "content-length-underrun"
    if "host" in text and ("mandatory" in text or "missing" in text):
        return "missing-host"
    if "request line" in text:
        return "request-line"
    return "unspecified"


def _stub_mirror_context(
    body: bytes, endpoints: Sequence[ModelEndpoint]
) -> dict[str, Any]:
    """Return raw-wire identity plus the server-derived effective AI payload.

    ``stub/mirror`` is a chain-of-custody inspector.  The raw body proves what
    crossed browser→proxy.  For ``scikitplot-chat-v1`` we additionally run the
    *same* trusted contract transformation used by real requests and expose the
    resulting provider payload to the stub renderer, but we stop before any
    upstream HTTP call.  This lets maintainers inspect both boundaries without
    granting client data system/developer authority.
    """
    context: dict[str, Any] = {
        "wire_body_bytes": len(body),
        "wire_body_sha256": hashlib.sha256(body).hexdigest(),
    }
    try:
        raw = json.loads(body)
    except (json.JSONDecodeError, TypeError, ValueError):
        return context
    if not isinstance(raw, dict) or raw.get("contract") not in SUPPORTED_CHAT_CONTRACTS:
        return context
    try:
        req = parse_chat_request(
            body,
            allowed_models=(*accepted_models(endpoints), "stub/mirror"),
            allowed_namespaces=accepted_namespaces(endpoints),
        )
        effective = build_upstream_payload(
            req,
            reasoning_enabled=REASONING_ENABLED,
            effort_param=REASONING_EFFORT_PARAM if REASONING_ENABLED else "",
            thinking_param=REASONING_THINKING_PARAM if REASONING_ENABLED else "",
            thinking_mode=REASONING_THINKING_MODE,
            budget_min=REASONING_BUDGET_MIN,
            budget_max=REASONING_BUDGET_MAX,
        )
    except ChatContractError as exc:
        context["effective_payload_error"] = _chat_contract_error_code(exc)
        return context
    context["effective_upstream_payload"] = effective
    encoded = json.dumps(effective, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    context["effective_upstream_bytes"] = len(encoded)
    context["effective_upstream_sha256"] = hashlib.sha256(encoded).hexdigest()
    return context


async def _stub_intercept(
    body: bytes,
    headers: Any,
    *,
    resources: list[dict[str, Any]] | None = None,
    wire_stats: dict[str, Any] | None = None,
) -> Response | None:
    """Answer a reserved ``stub/*`` request locally, or return ``None``.

    ``stub/*`` is a fail-closed namespace: once a request selects it, the
    request is never forwarded to any real inference provider.  When the test
    rig is disabled we return HTTP 503 locally.  This prevents a disabled stub
    from accidentally entering Path 3 and turning a diagnostic request into an
    upstream request.

    The slow-stub delay uses :func:`asyncio.sleep` so one diagnostic request
    cannot block every other request on the FastAPI event loop.
    """
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or not is_stub_model(payload.get("model")):
        return None

    if not STUB_ENABLED:
        logger.warning("AI proxy [STUB_DISABLED]: reserved stub model requested.")
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "type": "stub_disabled",
                    "code": "stub_disabled",
                    "message": (
                        "The deterministic stub responder is disabled on this proxy."
                    ),
                }
            },
            headers={"X-Stub-Model": "disabled"},
        )

    model = payload.get("model")
    mode, _arg = parse_stub_mode(model)
    # Do not log the model/request body; mode is a fixed registry value and the
    # body size is sufficient for diagnostics without exposing user content.
    logger.info("stub request: mode=%s bytes=%d", mode, len(body))

    mode_context: dict[str, Any] | None = None
    if mode == "mirror":
        mode_context = _stub_mirror_context(body, _site_endpoints(headers))
        if wire_stats:
            mode_context.update(
                {
                    "wire_body_bytes": int(
                        wire_stats.get("wire_body_bytes") or len(body)
                    ),
                    "wire_body_sha256": str(
                        wire_stats.get("wire_body_sha256")
                        or hashlib.sha256(body).hexdigest()
                    ),
                    "wire_multipart": bool(wire_stats.get("multipart")),
                }
            )
        if resources:
            mode_context["resources"] = resources

    delay_ms = stub_delay_ms(model)
    if delay_ms:
        await asyncio.sleep(delay_ms / 1000.0)

    # Error mode exists specifically to exercise the browser's HTTP failure
    # path. A requested SSE transport must not accidentally turn that into a
    # successful 200 stream.
    if mode == "error":
        status, doc = stub_payload(
            model,
            payload,
            headers,
            created=int(_time.time()),
            mode_context=mode_context,
        )
        return JSONResponse(doc, status_code=status, headers={"X-Stub-Model": "true"})

    if payload.get("stream"):
        frames = stub_sse_frames(model, payload, headers, mode_context=mode_context)

        async def _gen() -> AsyncGenerator[bytes, None]:
            for frame in frames:
                yield frame.encode()

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Stub-Model": "true",
            },
        )

    status, doc = stub_payload(
        model, payload, headers, created=int(_time.time()), mode_context=mode_context
    )
    return JSONResponse(doc, status_code=status, headers={"X-Stub-Model": "true"})


def _forwarded_model(body: bytes) -> str:
    """Return the model id of a server-built request, or an empty string."""
    try:
        model = json.loads(body).get("model", "")
    except (ValueError, AttributeError):
        return ""
    return model if isinstance(model, str) else ""


async def _forward(  # ruff: ignore[too-many-branches, too-many-return-statements]
    body: bytes,
    *,
    endpoint: ModelEndpoint,
    structured_body: bytes | None = None,
) -> Response:
    """Forward one OpenAI-compatible request with mode-aware stream bridging.

    Streaming is treated as a negotiated transport, not an assumption.  The
    proxy opens the upstream request *before* returning a downstream 200, then
    inspects the actual upstream ``Content-Type``:

    * true ``text/event-stream`` responses are proxied incrementally;
    * ordinary JSON responses stay ordinary JSON, even when the caller asked
      for streaming (the panel already has a JSON fallback parser);
    * pre-header transport/protocol failures become real HTTP 502/504 responses;
    * mid-stream failures become explicit ``event: error`` SSE frames so the
      panel cannot silently finalize an empty assistant bubble.

    A remote protocol/read failure may be retried a bounded number of times
    before any output is exposed.  Local protocol failures are never retried.
    """
    if _http_client is None:
        raise RuntimeError(
            "HTTP client is not initialised. "
            "FastAPI lifespan may not have started correctly."
        )

    url, headers = endpoint.url, endpoint.headers()
    model = _forwarded_model(body)
    read_timeout_s = endpoint.timeout_s
    req_timeout = _make_timeout(read_timeout_s)

    # Path 2 is another bundled server-authoritative service.  Preserve the
    # typed public contract across that hop so the model Space independently
    # constructs its system policy instead of trusting proxy-authored messages.
    # Path 1 custom backends and Path 3 provider APIs still receive the
    # server-constructed provider body.
    _path2_contract = structured_body is not None and endpoint.relays_contract
    wire_body = structured_body if _path2_contract else body

    stream_requested = False
    try:
        payload: Any = json.loads(wire_body)
        stream_requested = bool(payload.get("stream", False))
    except (json.JSONDecodeError, ValueError, AttributeError, TypeError):
        payload = None

    def _error_response(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse(
            status_code=status,
            content={
                "code": code,
                "error": {"type": "upstream_error", "code": code, "message": message},
            },
            headers={"Cache-Control": "no-store"},
        )

    def _sse_error_frame(status: int, code: str, message: str) -> bytes:
        err_id = uuid.uuid4().hex
        doc = json.dumps(
            {
                "id": f"err-{err_id}",
                "error": {"status": status, "code": code, "message": message},
            },
            separators=(",", ":"),
        )
        return f"event: error\ndata: {doc}\n\n".encode()

    def _body_with_stream(value: bool) -> bytes:
        if not isinstance(payload, dict):
            return wire_body
        clone = dict(payload)
        clone["stream"] = bool(value)
        return json.dumps(clone, ensure_ascii=False, separators=(",", ":")).encode()

    async def _post_buffered(  # ruff: ignore[too-many-return-statements]
        request_body: bytes,
    ) -> Response:
        upstream: httpx.Response | None = None
        try:
            request = _http_client.build_request(
                "POST", url, content=request_body, headers=headers, timeout=req_timeout
            )
            upstream = await _http_client.send(request, stream=True)
            status = upstream.status_code
            if status < 200 or status >= 300:  # ruff: ignore[magic-value-comparison]
                refusal = await _note_refusal(upstream, endpoint, model)
                return _error_response(
                    status,
                    refusal.code,
                    refusal.message,
                )
            _note_answer(endpoint, model)
            media_type = upstream.headers.get("content-type", "application/json")
            content = await _read_upstream_limited(upstream)
        except _UpstreamResponseTooLarge:
            logger.warning(
                "AI proxy [UPSTREAM_RESPONSE_LIMIT]: upstream response exceeded the application byte ceiling"
            )
            return _error_response(
                502,
                "upstream_response_too_large",
                "The upstream response exceeded the proxy safety limit.",
            )
        except httpx.ReadTimeout:
            logger.warning(
                "AI proxy [UPSTREAM_TIMEOUT]: non-streaming request timed out after %.0f s",
                read_timeout_s,
            )
            return _error_response(
                504,
                "upstream_timeout",
                f"Upstream timed out after {read_timeout_s:.0f} s.",
            )
        except httpx.ConnectTimeout:
            logger.warning(
                "AI proxy [UPSTREAM_CONNECT_TIMEOUT]: non-streaming connect timed out"
            )
            return _error_response(
                504,
                "upstream_connect_timeout",
                "Connection to the upstream timed out.",
            )
        except httpx.LocalProtocolError as exc:
            logger.error(
                "AI proxy [UPSTREAM_PROTOCOL_LOCAL]: local HTTP protocol validation failed reason=%s.",
                _local_protocol_reason(exc),
            )
            return _error_response(
                502,
                "upstream_local_protocol_error",
                "The proxy could not construct a valid upstream HTTP request.",
            )
        except httpx.RemoteProtocolError:
            logger.warning(
                "AI proxy [UPSTREAM_PROTOCOL_REMOTE]: upstream returned invalid/incomplete HTTP."
            )
            return _error_response(
                502,
                "upstream_remote_protocol_error",
                "The upstream service returned an invalid or incomplete HTTP response.",
            )
        except httpx.RequestError as exc:
            logger.warning(
                "AI proxy [UPSTREAM_REQUEST_ERROR]: non-streaming upstream request failed (%s)",
                type(exc).__name__,
            )
            return _error_response(
                502,
                "upstream_request_error",
                "Failed to reach the upstream service.",
            )
        finally:
            if upstream is not None and not upstream.is_closed:
                await upstream.aclose()

        return Response(
            content=content,
            status_code=status,
            media_type=media_type,
        )

    if not stream_requested:
        return await _post_buffered(wire_body)

    # Streaming intent is advisory: ask upstream for SSE, but accept a normal
    # JSON completion from a backend that does not implement streaming.
    stream_headers = dict(headers)
    stream_headers.setdefault("Accept", "text/event-stream, application/json")

    upstream: httpx.Response | None = None
    attempt = 0
    while True:
        try:
            request = _http_client.build_request(
                "POST",
                url,
                content=wire_body,
                headers=stream_headers,
                timeout=req_timeout,
            )
            upstream = await _http_client.send(request, stream=True)
            break
        except httpx.ReadTimeout:
            logger.warning(
                "AI proxy [UPSTREAM_TIMEOUT]: streaming request timed out before headers after %.0f s",
                read_timeout_s,
            )
            return _error_response(
                504,
                "upstream_timeout",
                f"Upstream timed out after {read_timeout_s:.0f} s.",
            )
        except httpx.ConnectTimeout:
            logger.warning(
                "AI proxy [UPSTREAM_CONNECT_TIMEOUT]: streaming connect timed out before headers"
            )
            return _error_response(
                504,
                "upstream_connect_timeout",
                "Connection to the upstream timed out.",
            )
        except httpx.LocalProtocolError as exc:
            logger.error(
                "AI proxy [UPSTREAM_PROTOCOL_LOCAL]: local HTTP protocol validation failed before headers reason=%s.",
                _local_protocol_reason(exc),
            )
            return _error_response(
                502,
                "upstream_local_protocol_error",
                "The proxy could not construct a valid upstream HTTP request.",
            )
        except (httpx.RemoteProtocolError, httpx.ReadError) as exc:
            if attempt < _protocol_retries:
                attempt += 1
                logger.warning(
                    "AI proxy [UPSTREAM_PROTOCOL_RETRY]: retrying pre-output upstream stream (%s attempt=%d).",
                    type(exc).__name__,
                    attempt,
                )
                continue
            logger.warning(
                "AI proxy [UPSTREAM_PROTOCOL_REMOTE]: streaming upstream failed before headers (%s).",
                type(exc).__name__,
            )
            return _error_response(
                502,
                "upstream_remote_protocol_error",
                "The upstream service returned an invalid or incomplete HTTP response.",
            )
        except httpx.RequestError as exc:
            logger.warning(
                "AI proxy [UPSTREAM_REQUEST_ERROR]: streaming upstream request failed before headers (%s)",
                type(exc).__name__,
            )
            return _error_response(
                502,
                "upstream_request_error",
                "Failed to reach the upstream service.",
            )

    assert upstream is not None  # ruff: ignore[assert]

    if upstream.status_code != 200:  # noqa: PLR2004
        status = upstream.status_code
        refusal = await _note_refusal(upstream, endpoint, model)
        await upstream.aclose()
        return _error_response(
            status,
            refusal.code,
            refusal.message,
        )
    _note_answer(endpoint, model)

    try:
        _check_upstream_declared_length(upstream)
    except _UpstreamResponseTooLarge:
        await upstream.aclose()
        logger.warning(
            "AI proxy [UPSTREAM_RESPONSE_LIMIT]: declared upstream response exceeded the application byte ceiling"
        )
        return _error_response(
            502,
            "upstream_response_too_large",
            "The upstream response exceeded the proxy safety limit.",
        )

    content_type = (upstream.headers.get("content-type") or "").lower()
    if "text/event-stream" not in content_type:
        # The custom ai-model Space currently returns an ordinary OpenAI JSON
        # response even when ``stream:true`` was requested.  Preserve that mode
        # instead of falsely labelling raw JSON bytes as SSE (which the browser
        # would correctly ignore, producing an empty answer).
        try:
            content = await _read_upstream_limited(upstream)
        except _UpstreamResponseTooLarge:
            await upstream.aclose()
            logger.warning(
                "AI proxy [UPSTREAM_RESPONSE_LIMIT]: buffered JSON fallback exceeded the application byte ceiling"
            )
            return _error_response(
                502,
                "upstream_response_too_large",
                "The upstream response exceeded the proxy safety limit.",
            )
        except httpx.ReadTimeout:
            await upstream.aclose()
            logger.warning(
                "AI proxy [UPSTREAM_TIMEOUT]: buffered JSON fallback timed out after %.0f s",
                read_timeout_s,
            )
            return _error_response(
                504,
                "upstream_timeout",
                "The upstream response timed out before it was complete.",
            )
        except (httpx.RemoteProtocolError, httpx.ReadError) as exc:
            await upstream.aclose()
            logger.warning(
                "AI proxy [UPSTREAM_JSON_STREAM_FALLBACK]: buffered stream read failed (%s); retrying once without streaming.",
                type(exc).__name__,
            )
            # No downstream bytes have been committed yet, so a single
            # non-streaming retry cannot duplicate visible output.
            return await _post_buffered(_body_with_stream(False))
        except httpx.LocalProtocolError as exc:
            await upstream.aclose()
            logger.error(
                "AI proxy [UPSTREAM_PROTOCOL_LOCAL]: local protocol failure while buffering JSON fallback reason=%s.",
                _local_protocol_reason(exc),
            )
            return _error_response(
                502,
                "upstream_local_protocol_error",
                "The proxy could not complete a valid upstream HTTP exchange.",
            )
        finally:
            if not upstream.is_closed:
                await upstream.aclose()

        if not content.strip():
            logger.warning(
                "AI proxy [UPSTREAM_EMPTY_RESPONSE]: upstream returned HTTP 200 with an empty body."
            )
            return _error_response(
                502,
                "upstream_empty_response",
                "The upstream service returned an empty response.",
            )

        # Some reverse proxies buffer a valid SSE response but lose or rewrite
        # its Content-Type.  A bounded prefix sniff lets us recover that format
        # without interpreting arbitrary provider payloads.
        prefix = content.lstrip()[:32].lower()
        if prefix.startswith((b"data:", b"event:")):
            return Response(
                content=content,
                status_code=200,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache, no-transform",
                    "X-Accel-Buffering": "no",
                },
            )

        return Response(
            content=content,
            status_code=200,
            media_type=upstream.headers.get("content-type", "application/json"),
        )

    async def _sse_chunks() -> AsyncGenerator[bytes, None]:
        """Proxy a confirmed SSE upstream and make terminal failures explicit."""
        emitted = False
        saw_data_field = False
        probe_tail = b""
        total_bytes = 0
        try:
            async for chunk in upstream.aiter_bytes():
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > MAX_UPSTREAM_RESPONSE_BYTES:
                    logger.warning(
                        "AI proxy [UPSTREAM_RESPONSE_LIMIT]: SSE response exceeded the application byte ceiling"
                    )
                    yield _sse_error_frame(
                        502,
                        "upstream_response_too_large",
                        "The upstream response exceeded the proxy safety limit.",
                    )
                    return
                emitted = True
                probe = probe_tail + chunk.lower()
                if b"data:" in probe:
                    saw_data_field = True
                probe_tail = probe[-5:]
                yield chunk
            if not saw_data_field:
                logger.warning(
                    "AI proxy [UPSTREAM_EMPTY_STREAM]: SSE upstream ended without a data field."
                )
                yield _sse_error_frame(
                    502,
                    "upstream_empty_stream",
                    "The upstream stream ended without a completion. Please retry.",
                )
        except asyncio.CancelledError:
            logger.info(
                "AI proxy [STREAM_CLOSED]: downstream streaming connection closed; upstream stream cancelled."
            )
            raise
        except (BrokenPipeError, ConnectionResetError):
            logger.warning(
                "AI proxy [STREAM_CLOSED]: downstream pipe closed; stream ended safely."
            )
            return
        except httpx.ReadTimeout:
            logger.warning(
                "AI proxy [UPSTREAM_TIMEOUT]: SSE body timed out after %.0f s",
                read_timeout_s,
            )
            yield _sse_error_frame(
                504,
                "upstream_timeout",
                "The upstream stream timed out. Please retry.",
            )
        except httpx.LocalProtocolError as exc:
            logger.error(
                "AI proxy [UPSTREAM_PROTOCOL_LOCAL]: local protocol failure during SSE body reason=%s.",
                _local_protocol_reason(exc),
            )
            yield _sse_error_frame(
                502,
                "upstream_local_protocol_error",
                "The proxy encountered an HTTP protocol error. Please retry.",
            )
        except (httpx.RemoteProtocolError, httpx.ReadError) as exc:
            logger.warning(
                "AI proxy [UPSTREAM_PROTOCOL_REMOTE]: SSE body ended unexpectedly (%s emitted=%s).",
                type(exc).__name__,
                emitted,
            )
            yield _sse_error_frame(
                502,
                "upstream_remote_protocol_error",
                "The upstream stream closed unexpectedly. Please retry.",
            )
        except httpx.RequestError as exc:
            logger.warning(
                "AI proxy [UPSTREAM_REQUEST_ERROR]: SSE body failed (%s emitted=%s).",
                type(exc).__name__,
                emitted,
            )
            yield _sse_error_frame(
                502,
                "upstream_request_error",
                "The upstream streaming connection failed. Please retry.",
            )
        finally:
            await upstream.aclose()

    return StreamingResponse(
        _sse_chunks(),
        status_code=200,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────


@app.head("/")
async def root_head() -> Response:
    """HEAD probe for ``/`` — returns 200 with no body.

    Notes
    -----
    **Developer note** — FastAPI 0.111 + Starlette 0.37.2 do **not** automatically
    handle HEAD requests for ``@app.get`` routes; the response is 405 unless an
    explicit ``@app.head`` handler is registered.

    Two callers depend on this handler:

    * **HF Space internal health monitor** — probes ``HEAD /`` to determine whether
      the Space is healthy enough to serve traffic.  A 405 causes the Space to be
      marked as unhealthy and removed from the routing pool.
    * **JS ``_pingUrl``** — the configuration panel "Test All Connectivity" button
      sends ``HEAD {base_url}`` (i.e. ``HEAD /``) for every feature whose base URL
      is this proxy.  A 405 produces noisy log lines; a 200 is silent and correct.
    """
    return Response(status_code=200)


@app.head("/health")
async def health_head() -> Response:
    """HEAD probe for ``/health`` — returns 200 with no body.

    Notes
    -----
    **Developer note** — Mirrors the reasoning for :func:`root_head`.
    Container orchestrators and uptime monitors that prefer ``HEAD /health``
    over ``GET /health`` (to avoid parsing the JSON body) receive 200.
    """
    return Response(status_code=200)


def _contribution_pipeline_ready() -> bool:
    """Return coarse contribution readiness without exposing ledger topology."""
    if _CONTRIBUTION_LEDGER_CONFIG_ERROR:
        return False
    ledger = _CONTRIBUTION_LEDGER.manifest()
    if not _CONTRIBUTION_LEDGER_READY:
        return False
    if CONTRIBUTION_REQUIRE_DURABLE and not bool(ledger.get("durable")):
        return False
    if CONTRIBUTION_REQUIRE_SHARED and not (
        bool(ledger.get("shared")) and bool(ledger.get("authoritative"))
    ):
        return False
    return _STORAGE.primary_ready()


def _share_store_public_status() -> dict[str, Any]:
    """Expose only coarse Share lifecycle properties; never connection details."""
    manifest = _SHARE_STORE.manifest()
    ready = bool(_SHARE_STORE_READY and not _SHARE_STORE_CONFIG_ERROR)
    if SHARE_REQUIRE_DURABLE and not bool(manifest.get("durable")):
        ready = False
    if SHARE_REQUIRE_SHARED and not (
        bool(manifest.get("shared")) and bool(manifest.get("authoritative"))
    ):
        ready = False
    return {
        "ready": ready,
        "backend": manifest.get("backend"),
        "durability": manifest.get("durability"),
        "durable": bool(manifest.get("durable")),
        "shared": bool(manifest.get("shared")),
        "authoritative": bool(manifest.get("authoritative")),
        "consistency_scope": manifest.get("consistency_scope"),
        "required_durable": SHARE_REQUIRE_DURABLE,
        "required_shared": SHARE_REQUIRE_SHARED,
    }


def _require_share_store_ready() -> dict[str, Any]:
    status = _share_store_public_status()
    if not status["ready"]:
        raise HTTPException(
            status_code=503,
            detail="Global Share lifecycle storage is unavailable for this deployment.",
        )
    return status


def _sync_share_store_runtime_limits() -> None:
    """Keep backend limits aligned with runtime config/test overrides."""
    if hasattr(_SHARE_STORE, "max_entries"):
        _SHARE_STORE.max_entries = int(SHARE_MAX_ENTRIES)
    if hasattr(_SHARE_STORE, "max_total_bytes"):
        _SHARE_STORE.max_total_bytes = int(SHARE_MAX_TOTAL_BYTES)


def _share_store_http_error(exc: ShareStoreError) -> HTTPException:
    mapping = {
        "NOT_FOUND": (404, "Share not found or expired."),
        "EXPIRED": (410, "Share has expired."),
        "AUTH": (403, "Invalid share edit capability."),
        "DUPLICATE_SHARE": (409, "Share operation already exists."),
        "ENTRY_CAPACITY": (507, "Share storage entry capacity reached."),
        "BYTE_CAPACITY": (507, "Share storage byte capacity reached."),
    }
    status, detail = mapping.get(exc.code, (503, "Share storage unavailable."))
    return HTTPException(status_code=status, detail=detail)


def _operation_envelope(
    request: Request, payload: dict[str, Any], purpose: str, *, max_age_ms: int
) -> tuple[str, str, str] | None:
    """Resolve a create-once envelope without receiving the raw management capability.

    The browser creates the public resource locator and the management token
    before the request, but transmits only ``SHA-256(management_token)``.  The
    server therefore has enough information to authorize later revoke/delete
    operations without ever seeing the create-time bearer capability itself.
    ``purpose`` is retained in the signature to keep call sites explicit.
    """
    del payload, purpose  # operation metadata is header-only; never content JSON
    op_id = request.headers.get("X-AI-Operation-Id")
    resource_id = request.headers.get("X-AI-Resource-Id")
    token_hash = request.headers.get("X-AI-Management-Token-Hash")
    created_raw = request.headers.get("X-AI-Operation-Created-At")
    if (
        op_id is None
        and resource_id is None
        and token_hash is None
        and created_raw is None
    ):
        return None
    if (
        not isinstance(op_id, str)
        or not (16 <= len(op_id) <= 128)  # ruff: ignore[magic-value-comparison]
        or any(
            ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for ch in op_id
        )
    ):
        raise HTTPException(status_code=422, detail="Invalid operationId.")
    if (
        not isinstance(resource_id, str)
        or len(resource_id) != 32  # ruff: ignore[magic-value-comparison]
        or any(ch not in "0123456789abcdefABCDEF" for ch in resource_id)
    ):
        raise HTTPException(
            status_code=422, detail="Invalid operation resource locator."
        )
    if (
        not isinstance(token_hash, str)
        or len(token_hash) != 64  # ruff: ignore[magic-value-comparison]
        or any(ch not in "0123456789abcdefABCDEF" for ch in token_hash)
    ):
        raise HTTPException(
            status_code=422, detail="Invalid management capability digest."
        )
    try:
        created_at = int(created_raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail="Invalid operationCreatedAt."
        ) from exc
    now_ms = int(_time.time() * 1000)
    if (
        created_at > now_ms + 300_000
        or created_at <= 0
        or now_ms - created_at > max(60_000, int(max_age_ms))
    ):
        raise HTTPException(
            status_code=409,
            detail="Operation recovery window has expired; start a new reviewed operation.",
        )
    return resource_id.lower(), token_hash.lower(), op_id


def _canonical_payload_digest(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cors_public_status() -> dict[str, Any]:
    """Return public CORS diagnostics without exposing custom/private origins."""
    wildcard = _allowed_origins == ["*"]
    primary_default = _DEFAULT_ALLOWED_ORIGINS[0]
    return {
        # Backward-compatible singular fields refer to the primary project origin.
        "official_docs_origin": primary_default,
        "official_docs_origin_allowed": wildcard or primary_default in _allowed_origins,
        "default_allowed_origin_count": len(_DEFAULT_ALLOWED_ORIGINS),
        "default_allowed_origins_allowed": (
            wildcard
            or all(origin in _allowed_origins for origin in _DEFAULT_ALLOWED_ORIGINS)
        ),
        "wildcard": wildcard,
        "allowed_origin_count": None if wildcard else len(_allowed_origins),
        "local_dev_origin_count": len(_local_dev_origins),
        "env_semantics": ALLOWED_ORIGINS_MODE,
        "share_opaque_origin_allowed": SHARE_ALLOW_OPAQUE_ORIGIN,
        "share_opaque_origin_write_allowed": bool(
            SHARE_ALLOW_OPAQUE_ORIGIN and SHARE_ALLOW_OPAQUE_ORIGIN_WRITE
        ),
    }


def _page_feedback_public_status() -> dict[str, Any]:
    """
    Return page-feedback readiness without exposing custom site IDs.

    Answers "will this Space accept feedback from each Scikit-Plots site?"
    from a browser (``GET /health``), the check a redeploy or a Space variable
    change needs. Like ``_cors_public_status``, it names only the built-in
    defaults; a deployment's other site IDs are counted, not listed.
    """
    config = PAGE_FEEDBACK_SERVICE_CONFIG
    allowed = tuple(config.allowed_site_ids)
    # Rendered for each route's sample channel at start: providers and counts only,
    # never repositories, paths or URLs.
    probes = [targets for _route_id, targets in config.route_probes]
    primary_providers = sorted(
        {t.provider for targets in probes for t in targets if t.role == "primary"}
    )
    return {
        "enabled": config.routes is not None,
        "primary_provider": (
            primary_providers[0]
            if len(primary_providers) == 1
            else ("mixed" if primary_providers else None)
        ),
        "mirror_count": max(
            (sum(t.role == "mirror" for t in targets) for targets in probes),
            default=0,
        ),
        "route_count": 0 if config.routes is None else len(config.routes.routes),
        "default_site_ids_routed": {
            site_id: config.routes is not None and config.routes.serves(site_id)
            for site_id in _PAGE_FEEDBACK_DEFAULT_SITE_IDS
        },
        "any_site_id": not allowed,
        "default_site_ids_allowed": {
            site_id: (not allowed) or site_id in allowed
            for site_id in _PAGE_FEEDBACK_DEFAULT_SITE_IDS
        },
        "allowed_site_id_count": len(allowed) if allowed else None,
        "page_authority": config.page_authority is not None,
    }


@app.get("/")
async def root(request: Request) -> Response:
    """
    Public status/discovery with privacy-minimized collection capabilities.

    Programs get JSON (``Accept: application/json``, ``*/*`` or none, or
    ``?format=json``); a browser that asks for ``text/html`` gets the same
    facts as a page, with the owner controls (``_utils/_status_page.py``).
    """
    storage_manifest = _STORAGE.manifest()
    storage_targets = (
        storage_manifest.get("targets", [])
        if isinstance(storage_manifest, dict)
        else []
    )
    document = JSONResponse(
        {
            "status": "ok",
            "service": "sphinx-ai-assistant proxy",
            "version": PROXY_VERSION,
            "deployment": _deployment_public_status(),
            "capabilities": _public_capabilities(
                _site_endpoints(request.headers), _model_policy(request.headers)
            ),
            "training": {
                "dataset_repo": None,
                "contribute_ready": _contribution_pipeline_ready(),
                "feedback_review_mode": FEEDBACK_REVIEW_MODE,
                "feedback_review_ready": _feedback_review_pipeline_ready(),
                "feedback_review_consent_version": FEEDBACK_REVIEW_CONSENT_VERSION,
                "feedback_training_consent_version": FEEDBACK_TRAINING_CONSENT_VERSION,
                "feedback_review_updates": True,
                "contribution_review_mode": CONTRIBUTION_REVIEW_MODE,
                "pending_review_updates": True,
                "duplicate_resubmit_policy": "same-receipt-noop-or-update",
                "canonical_branch": getattr(
                    getattr(_STORAGE, "primary", None), "branch", None
                ),
            },
            "tokens": {
                "hf_token_type": "unknown",
                "hf_dataset_token_type": "unknown",
                "hf_write_token_type": "unknown",
                "least_privilege_mode": bool(
                    HF_DATASET_TOKEN_EXPLICIT or HF_WRITE_TOKEN
                ),
            },
            "storage": {
                "configured": bool(storage_targets),
                "target_count": len(storage_targets),
                "primary_ready": _STORAGE.primary_ready(),
            },
            "share": _share_store_public_status(),
            "rate_limit": {
                "backend": RATE_LIMIT_BACKEND,
                "shared": RATE_LIMIT_BACKEND == "redis",
                "authoritative": RATE_LIMIT_BACKEND == "redis",
                "ready": (
                    (RATE_LIMIT_BACKEND == "redis" and _SHARED_RATE_LIMITER_READY)
                    or (RATE_LIMIT_BACKEND == "local" and not RATE_LIMIT_REQUIRE_SHARED)
                ),
                "required_shared": RATE_LIMIT_REQUIRE_SHARED,
                "scope": (
                    "single_redis_consistency_domain"
                    if RATE_LIMIT_BACKEND == "redis"
                    else "process_local"
                ),
            },
            "limits": {"max_upstream_response_bytes": MAX_UPSTREAM_RESPONSE_BYTES},
            "cors": _cors_public_status(),
            "page_feedback": _page_feedback_public_status(),
        },
        headers={"Cache-Control": "no-store"},
    )
    # One URL, two representations: caches must key on Accept.
    document.headers["Vary"] = "Accept"
    if not wants_html(
        request.headers.get("accept", ""), request.query_params.get("format", "")
    ):
        return document
    nonce = secrets.token_urlsafe(18)
    return HTMLResponse(
        render_status_page(json.loads(document.body), nonce=nonce),
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": content_security_policy(nonce),
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Vary": "Accept",
        },
    )


def _reasoning_capability() -> dict:
    """Describe the reasoning parameters this proxy forwards.

    Returned inside ``/health`` so the documentation panel can discover what
    to send instead of relying on a hand-written declaration in the site's
    ``conf.py`` -- which states a fact about this proxy from another
    repository and goes stale the moment this one changes.

    Returns
    -------
    dict
        ``{"reasoning": {...}}``.  ``enabled`` is ``False`` unless
        ``REASONING_ENABLED`` is set, and an explicit ``False`` is a useful
        answer in its own right: it pins the panel's controls to the
        provider's defaults even where the site optimistically enabled them.

    Notes
    -----
    **Developer note** -- The effort map is sent in full for all five panel
    levels.  A partial map would leave the unmapped levels silently sending
    nothing, so the panel rejects one; sending every level keeps this endpoint
    the single place where the mapping is decided.  ``extra`` and ``max``
    collapse onto the top value of the three-value OpenAI-compatible scale.

    **Security note** -- This response is untrusted input from the panel's
    point of view, and the panel validates it accordingly: field names must
    match a strict pattern and miss a reserved list, so nothing declared here
    can override ``model``, ``messages``, or any other field that decides what
    is sent or to whom.  Widening what this returns will not widen what the
    panel accepts.
    """
    if not REASONING_ENABLED:
        return {
            "reasoning": {"enabled": False},
            "chat_request": _chat_request_capability(),
            "stub": _stub_capability(),
        }

    caps: dict = {
        "enabled": True,
        "budget_min": REASONING_BUDGET_MIN,
        "budget_max": REASONING_BUDGET_MAX,
    }
    caps["effort_enabled"] = bool(REASONING_EFFORT_PARAM)
    caps["thinking_enabled"] = bool(REASONING_THINKING_PARAM)
    if REASONING_EFFORT_PARAM:
        caps["effort_param"] = REASONING_EFFORT_PARAM
        caps["effort_values"] = {
            "low": "low",
            "medium": "medium",
            "high": "high",
            "extra": "high",
            "max": "high",
        }
    if REASONING_THINKING_PARAM:
        caps["thinking_param"] = REASONING_THINKING_PARAM
        caps["thinking_mode"] = REASONING_THINKING_MODE
    return {
        "reasoning": caps,
        "chat_request": _chat_request_capability(),
        "stub": _stub_capability(),
    }


def _chat_request_capability() -> dict:
    """Advertise every accepted chat contract plus the history bounds.

    ``contract`` keeps naming the *baseline* v1 envelope so a browser built
    before history existed reads the same value it always read.  Newer clients
    read ``contracts`` and negotiate upward.  The bounds are published because
    a client that cannot see them can only discover them by having a request
    rejected, and a planner that has to guess its own budget will guess wrong.
    """
    return {
        "contract": CHAT_CONTRACT,
        "contracts": list(SUPPORTED_CHAT_CONTRACTS),
        "history": {
            "max_turns": MAX_HISTORY_TURNS,
            "max_turn_chars": MAX_HISTORY_TURN_CHARS,
            "max_total_chars": MAX_HISTORY_TOTAL_CHARS,
            "roles": ["user", "assistant"],
        },
        "working_files": {
            "max_files": MAX_WORKING_FILES,
            "max_file_chars": MAX_WORKING_FILE_CHARS,
            "max_total_chars": MAX_WORKING_FILE_TOTAL_CHARS,
            "digest": "sha256",
        },
    }


def _public_capabilities(
    endpoints: Sequence[ModelEndpoint], policy: ModelPolicy = DEFAULT_MODEL_POLICY
) -> dict:
    """
    Return browser-visible proxy capabilities with no provider credentials.

    Parameters
    ----------
    endpoints : sequence of ModelEndpoint
        The calling site's model endpoints; the model facts describe them.
    policy : ModelPolicy, optional
        How that site chooses among them.
    """
    caps = dict(_reasoning_capability())
    model_routes = {
        model: _resource_capability_doc(model, endpoints)
        for model in accepted_models(endpoints)[:32]
    }
    if STUB_ENABLED:
        model_routes["stub/mirror"] = _resource_capability_doc("stub/mirror", endpoints)
    caps["resource_transport"] = {
        "version": 3,
        "multipart": True,
        "max_files": 256,
        "max_file_bytes": RESOURCE_MAX_FILE_BYTES,
        "max_total_bytes": RESOURCE_MAX_TOTAL_BYTES,
        "modalities": [
            "text",
            "image",
            "animated_image",
            "vector_image",
            "audio",
            "video",
            "document",
            "archive",
            "data",
            "binary",
        ],
        "intents": ["auto", "raw", "extract", "context"],
        "routing": "server-adapter",
        "execution": "enabled",
        "model_capability_endpoint": "/v1/resource-capabilities",
        "models": model_routes,
    }
    _artifact_lifecycle_manifest = _PROVIDER_ARTIFACT_LIFECYCLE.manifest()
    _artifact_lifecycle_usable = (
        not _PROVIDER_ARTIFACT_LIFECYCLE_CONFIG_ERROR
        and bool(_PROVIDER_ARTIFACT_LIFECYCLE_READY)
        and (
            not PROVIDER_ARTIFACT_LIFECYCLE_REQUIRE_SHARED
            or (
                bool(_artifact_lifecycle_manifest.get("shared"))
                and bool(_artifact_lifecycle_manifest.get("authoritative"))
            )
        )
    )
    generators = (
        [
            spec.as_public_dict()
            for spec in _PROVIDER_ARTIFACT_OUTPUT_REGISTRY.public_specs()
        ]
        if _artifact_lifecycle_usable
        else []
    )
    caps["provider_artifact_output"] = {
        "version": 2,
        "contract": PROVIDER_ARTIFACT_CONTRACT,
        "receipt_contract": PROVIDER_ARTIFACT_RECEIPT_CONTRACT,
        "endpoint": "/v1/image",
        "legacy_endpoint": "/v1/artifacts/provider-output",
        "max_request_bytes": PROVIDER_ARTIFACT_MAX_REQUEST_BYTES,
        "max_prompt_chars": PROVIDER_ARTIFACT_MAX_PROMPT_CHARS,
        "max_output_bytes": PROVIDER_ARTIFACT_MAX_OUTPUT_BYTES,
        "lifecycle_contract": PROVIDER_ARTIFACT_LIFECYCLE_CONTRACT,
        "cancel_contract": PROVIDER_ARTIFACT_CANCEL_CONTRACT,
        "cancel_endpoint": "/v1/artifacts/provider-output/cancel",
        "candidate_ttl_seconds": PROVIDER_ARTIFACT_CANDIDATE_TTL_SECONDS,
        "duplicate_window_seconds": PROVIDER_ARTIFACT_DUPLICATE_WINDOW_SECONDS,
        "lifecycle_authority": {
            "backend": _artifact_lifecycle_manifest.get("backend"),
            "shared": bool(_artifact_lifecycle_manifest.get("shared")),
            "authoritative": bool(_artifact_lifecycle_manifest.get("authoritative")),
            "ready": bool(_artifact_lifecycle_usable),
        },
        "generators": generators,
        "chat_text_is_output_authority": False,
        "resource_input_is_output_authority": False,
    }
    video_enabled = (
        not _VIDEO_GENERATION_CONFIG_ERROR
        and VIDEO_GENERATION_MODE in {"stub", "upstream"}
        and (
            VIDEO_GENERATION_MODE != "upstream" or bool(_VIDEO_GENERATION_UPSTREAM_URL)
        )
    )
    caps["video_generation"] = {
        "version": VIDEO_GENERATION_CAPABILITY_VERSION,
        "enabled": bool(video_enabled),
        "mode": VIDEO_GENERATION_MODE if video_enabled else "disabled",
        "test_mode": bool(video_enabled and VIDEO_GENERATION_MODE == "stub"),
        "contract": VIDEO_GENERATION_REQUEST_CONTRACT,
        "job_contract": VIDEO_GENERATION_JOB_CONTRACT,
        "endpoint": "/v1/video",
        "status_endpoint": "/v1/video/{generation_id}",
        # Your Videos is a browser-local receipt library. Collection
        # enumeration is exposed only by the deterministic test backend; the
        # public upstream gateway must not accidentally become a cross-user
        # job index.
        "list_endpoint": (
            "/v1/video" if video_enabled and VIDEO_GENERATION_MODE == "stub" else None
        ),
        "library_scope": "browser-local-receipts",
        "enumeration": (
            "test-only"
            if video_enabled and VIDEO_GENERATION_MODE == "stub"
            else "disabled"
        ),
        "status_access": "opaque-generation-id",
        "actions": list(VIDEO_GENERATION_ACTIONS),
        "idempotency_header": "Idempotency-Key",
        "lifecycle": [
            "draft",
            "submitted",
            "queued",
            "running",
            "ready",
            "failed",
            "cancelled",
            "archived",
        ],
        "result_providers": list(VIDEO_GENERATION_RESULT_PROVIDERS),
        "publish_provider": (
            "youtube"
            if video_enabled and VIDEO_GENERATION_MODE == "upstream"
            else "none"
        ),
        "publishes_media": bool(video_enabled and VIDEO_GENERATION_MODE == "upstream"),
        "model_selection": "requested-provenance",
        "lifecycle_authority": {
            "backend": (
                "memory"
                if VIDEO_GENERATION_MODE == "stub"
                else ("upstream" if video_enabled else "none")
            ),
            "shared": bool(video_enabled and VIDEO_GENERATION_MODE == "upstream"),
            "durable": bool(video_enabled and VIDEO_GENERATION_MODE == "upstream"),
        },
        "reason": (
            "test-backend-enabled"
            if video_enabled and VIDEO_GENERATION_MODE == "stub"
            else (
                "upstream-configured"
                if video_enabled and VIDEO_GENERATION_MODE == "upstream"
                else _VIDEO_GENERATION_CONFIG_ERROR or "disabled-by-operator"
            )
        ),
    }
    audio_specs = [
        spec
        for spec in _PROVIDER_ARTIFACT_OUTPUT_REGISTRY.public_specs()
        if spec.kind == "audio"
    ]
    audio_enabled = bool(audio_specs and _AUDIO_GENERATION_SERVICE is not None)
    caps["audio_generation"] = {
        "version": AUDIO_GENERATION_CAPABILITY_VERSION,
        "enabled": audio_enabled,
        "contract": AUDIO_GENERATION_REQUEST_CONTRACT,
        "job_contract": GENERATION_JOB_CONTRACT,
        "endpoint": "/v1/audio",
        "status_endpoint": "/v1/audio/{generation_id}",
        "artifact_endpoint": "/v1/generated-artifacts/{artifact_id}",
        "idempotency_header": "Idempotency-Key",
        "job_capability_header": "X-Generation-Capability",
        "artifact_capability_header": "X-Artifact-Capability",
        "operation": "speech.synthesize",
        "modes": ["narration"],
        "test_mode": bool(
            audio_enabled and all(spec.diagnostic for spec in audio_specs),
        ),
        "lifecycle": ["queued", "running", "ready", "failed", "cancelled"],
        "job_authority": (
            _AUDIO_GENERATION_SERVICE.manifest()
            if _AUDIO_GENERATION_SERVICE is not None
            else {"backend": "none", "shared": False, "durable": False}
        ),
        "reason": "renderer-configured" if audio_enabled else "no-audio-renderer",
    }
    caps["document_generation"] = {
        "version": DOCUMENT_GENERATION_CAPABILITY_VERSION,
        "enabled": bool(accepted_models(endpoints)),
        "contract": DOCUMENT_GENERATION_REQUEST_CONTRACT,
        "endpoint": "/v1/document",
        "formats": ["markdown", "rst", "text"],
        "execution": "chat-backed",
        "publication": "separate-reviewed-step",
        "model_selection": "requested-or-default",
    }
    caps["zip_edit_artifact"] = {
        "version": 1,
        "contract": ZIP_EDIT_CONTRACT,
        "receipt_contract": ZIP_EDIT_RECEIPT_CONTRACT,
        "endpoint": "/v1/artifacts/zip-edit",
        "multipart": True,
        "max_request_bytes": ZIP_EDIT_MAX_REQUEST_BYTES,
        "max_source_bytes": ZIP_EDIT_MAX_SOURCE_BYTES,
        "max_entry_bytes": ZIP_EDIT_MAX_ENTRY_BYTES,
        "max_replacement_total_bytes": ZIP_EDIT_MAX_REPLACEMENT_TOTAL_BYTES,
        "max_authorized_paths": 4096,
        "max_replacements": 256,
        "tree_authority": "source-archive",
    }
    # One answer per modality, derived from the sections above; added last so
    # it is computed from the finished document.
    caps["model_catalog"] = _model_catalog_status(endpoints)
    caps["spend_guard"] = _spend_guard_status()
    caps["own_key"] = {
        "enabled": OWN_KEY_ENABLED,
        "models_endpoint": "/v1/own-key/models",
        "image_endpoint": "/v1/own-key/image",
        "speech_endpoint": "/v1/own-key/speech",
        "video_endpoint": "/v1/own-key/video",
        "providers": [
            {
                **row,
                "answers": [
                    "text",
                    *(
                        kind
                        for kind, maker in OWN_KEY_MEDIA.items()
                        if row["id"] in maker.providers
                    ),
                ],
            }
            for row in (public_providers() if OWN_KEY_ENABLED else [])
        ],
    }
    caps["generation_catalog"] = {
        **build_generation_catalog(caps, _generation_text_backends(endpoints)),
        "text_choice": _text_choice(endpoints, policy),
    }
    return caps


def _text_choice(
    endpoints: Sequence[ModelEndpoint], policy: ModelPolicy
) -> dict[str, Any]:
    """
    Return every provider of a site with its state, for the reader's choice.

    ``modalities`` answers "what will answer now". This answers "what is
    there": a provider that is out of credit is still listed, with its reason,
    so that it does not seem to have disappeared.

    Parameters
    ----------
    endpoints : sequence of ModelEndpoint
        The calling site's model endpoints, in its order.
    policy : ModelPolicy
        How that site chooses among them.

    Returns
    -------
    dict
        ``default`` (what to offer first: ``model`` or ``model@provider``, or
        None), ``fallback`` and ``providers``: ``{"id", "name", "state",
        "reason", "models"}`` with ``state`` one of ``ready``, ``refused`` and
        ``not-configured``. A model is ``{"id"}``, with a ``reason`` when only
        this model was refused. Empty when the site does not let readers
        choose. No address and no key.
    """
    default = _default_model(endpoints, policy) or None
    out: dict[str, Any] = {
        "default": default,
        "fallback": policy.fallback,
        "providers": [],
    }
    if not policy.reader_chooses_provider:
        return out
    for endpoint in endpoints:
        reason = _REFUSALS.reason(("endpoint", endpoint.id))
        models = endpoint.models() if endpoint.ready else ()
        if endpoint.catalog is not None and not endpoint.static_models:
            models = tuple(sorted(models))
        rows = []
        for model in models[:MAX_CHOICE_MODELS]:
            why = _REFUSALS.reason(("model", endpoint.id, model))
            rows.append({"id": model, **({"reason": why} if why else {})})
        rows += [
            {"id": f"{owner}/*"} for owner in endpoint.namespaces if endpoint.ready
        ]
        state = "ready"
        if not endpoint.ready:
            state, reason = "not-configured", "provider-key-missing"
        elif reason:
            state = "refused"
        out["providers"].append(
            {
                "id": endpoint.id,
                "name": endpoint.name(),
                "state": state,
                "reason": reason,
                "models": rows,
            }
        )
    return out


def _model_catalog_status(endpoints: Sequence[ModelEndpoint]) -> dict[str, Any]:
    """
    Return where the calling site's model list comes from.

    Parameters
    ----------
    endpoints : sequence of ModelEndpoint
        The calling site's model endpoints.

    Returns
    -------
    dict
        The first live list's status, or the static count. No address, key,
        endpoint id or model id.
    """
    for endpoint in endpoints:
        if endpoint.catalog is not None:
            return endpoint.catalog.public_status()
    return {"source": "static", "models": len(accepted_models(endpoints))}


def _generation_text_backends(
    endpoints: Sequence[ModelEndpoint],
) -> list[dict[str, Any]]:
    """Return the chat backends one site can use, for the generation catalog.

    The provider of each row is the endpoint that would answer, never a guess
    from the model's name.

    Parameters
    ----------
    endpoints : sequence of ModelEndpoint
        The calling site's model endpoints.

    Returns
    -------
    list of dict
        ``{"id", "provider", "test", "ready", "rank"}`` rows: each accepted
        model once, under the endpoint that answers for it; one
        ``<namespace>/*`` row per namespace of the model Space; and the
        ``stub/<mode>`` models when the stub rig is enabled. ``rank`` is the
        endpoint's place in the site's order. An endpoint without its key
        adds one row with ``ready: False``.
    """
    rows: list[dict[str, Any]] = []
    for rank, endpoint in enumerate(endpoints):
        models = endpoint.models()
        if endpoint.catalog is not None and not endpoint.static_models:
            # A provider's own order may change between two reads.
            models = tuple(sorted(models))
        served = [m for m in models if _pick_endpoint(endpoints, m) is endpoint]
        if endpoint.relays_contract:
            served += [f"{namespace}/*" for namespace in endpoint.namespaces]
        if not endpoint.ready and not served:
            served = [endpoint.id]
        for model in served:
            refused = _refusal_reason(endpoint, model)
            rows.append(
                {
                    "id": model,
                    "provider": endpoint.provider,
                    "test": False,
                    "ready": endpoint.ready and refused is None,
                    "why": (
                        refused or (None if endpoint.ready else "provider-key-missing")
                    ),
                    "rank": rank,
                }
            )
    if STUB_ENABLED:
        rows += [
            {
                "id": f"stub/{mode}",
                "provider": "stub",
                "test": True,
                "ready": True,
                "rank": len(endpoints),
            }
            for mode in sorted(stub_modes())
        ]
    return rows


def _stub_capability() -> dict:
    """Advertise the stub rig and the modes this deployment actually supports.

    Read from the mode registry rather than a literal list, so a deployment
    that registers an extra mode advertises it without a second edit -- and a
    client can discover the real set instead of assuming one that may be older
    than the server.

    Returns
    -------
    dict
        ``{"enabled": bool, "prefix": "stub/", "modes": {name: summary}}``.
        ``modes`` is omitted when disabled: a disabled rig should not publish
        a menu of scenarios it will not run.
    """
    if not STUB_ENABLED:
        return {"enabled": False}
    return {"enabled": True, "prefix": "stub/", "modes": stub_modes()}


# ─────────────────────────────────────────────────────────────────────────────
# Owner control of billed backends (standby / open window)
# ─────────────────────────────────────────────────────────────────────────────


async def _owner_request(request: Request) -> None:
    """
    Admit one owner-route request or raise.

    Every attempt is rate limited per client address before the token is
    checked; failures also count toward a process-wide lockout, so rotating
    addresses cannot brute-force the token. The token is read only from the
    ``Authorization: Bearer`` header and is never logged or echoed.
    """
    client_ip = _client_ip(request)
    allowed, _count = await _consume_rate_limit(
        _owner_rl,
        _owner_rl_lock,
        client_ip,
        limit=PROXY_ADMIN_RATE_LIMIT_PER_HOUR,
        scope="owner-admin",
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Too many owner requests.",
            headers={"Retry-After": "3600"},
        )
    if not _PAID_ACCESS.owner_configured():
        raise HTTPException(status_code=404, detail="Owner control is not configured.")
    if _PAID_ACCESS.locked():
        raise HTTPException(
            status_code=429,
            detail="Owner control is locked after repeated failures.",
            headers={"Retry-After": "3600"},
        )
    header = request.headers.get("authorization", "")
    scheme, _, presented = header.partition(" ")
    if scheme.lower() != "bearer" or not _PAID_ACCESS.verify(presented.strip()):
        _PAID_ACCESS.note_failure()
        logger.warning(
            json.dumps({"event": "owner.auth_failed", "ip": _mask_ip(client_ip)})
        )
        raise HTTPException(
            status_code=401,
            detail="Owner token required.",
            headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
        )


@app.get("/admin/paid-access")
async def paid_access_status(request: Request) -> Response:
    """Owner view: state, remaining time, per-operation counts, recent events."""
    await _owner_request(request)
    return JSONResponse(
        _PAID_ACCESS.owner_status(), headers={"Cache-Control": "no-store"}
    )


@app.get("/admin/settings-report")
async def settings_report_route(request: Request) -> Response:
    """Owner view: effective settings classified by risk (no secrets, no addresses)."""
    await _owner_request(request)
    report = settings_report(
        {
            "paid_access_mode": _PAID_ACCESS.settings.mode,
            "owner_token_set": _PAID_ACCESS.owner_configured(),
            "paid_requests_per_day": PAID_REQUESTS_PER_DAY,
            "require_origin": PAID_REQUESTS_REQUIRE_ORIGIN,
            "local_dev_origin_count": len(_local_dev_origins),
            "allowed_origins_mode": ALLOWED_ORIGINS_MODE,
            "allowed_origin_count": len(_allowed_origins),
            "allowed_models_count": len(ALLOWED_MODELS),
            "backend_model_catalog": BACKEND_MODEL_CATALOG,
            "billed_backend": bool(
                BACKEND_URL
                or HF_TOKEN
                or PROVIDER_ARTIFACT_OUTPUT_ADAPTERS
                or any(e.ready for e in DECLARED_ENDPOINTS.values())
            ),
            "trust_x_forwarded_for": TRUST_X_FORWARDED_FOR,
            "share_opaque_write": SHARE_ALLOW_OPAQUE_ORIGIN_WRITE,
            "stub_enabled": STUB_ENABLED,
            "rate_limit_backend": RATE_LIMIT_BACKEND,
            "image_allow_private": PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE,
        }
    )
    return JSONResponse({"settings": report}, headers={"Cache-Control": "no-store"})


@app.post("/admin/paid-access")
async def paid_access_open(request: Request) -> Response:
    """Owner action: ``{"minutes": N}`` opens a window of N minutes; 0 returns to standby."""
    await _owner_request(request)
    raw = await _read_limited_body(request, 1024, "Owner request")
    try:
        doc = json.loads(raw)
        minutes = doc["minutes"] if isinstance(doc, dict) else None
        if isinstance(minutes, bool) or not isinstance(minutes, int) or minutes < 0:
            raise ValueError
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        raise HTTPException(
            status_code=422, detail='Body must be {"minutes": <non-negative integer>}.'
        ) from None
    status = _PAID_ACCESS.open(minutes)
    logger.info(
        json.dumps(
            {
                "event": "owner.window",
                "minutes": min(minutes, _PAID_ACCESS.settings.max_minutes),
            }
        )
    )
    return JSONResponse(status, headers={"Cache-Control": "no-store"})


def _read_source_commit(path: Path) -> str | None:
    """
    Return the scikit-plots commit that the deploy has written beside the code.

    Parameters
    ----------
    path : Path
        The file. Only the deploy makes it; it is not in the repository.

    Returns
    -------
    str or None
        The full commit. None when the service was started by hand, and when the
        file holds anything but a commit, because ``/health`` shows it to everybody.
    """
    try:
        commit = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else None


#: The newest commit that changed this service, read once at the start.
SOURCE_COMMIT: str | None = _read_source_commit(
    Path(__file__).resolve().with_name("source_commit")
)


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    """
    Minimal liveness probe for container orchestrators and uptime monitors.

    Returns
    -------
    JSONResponse
        Always HTTP 200 while the process is running.

    Notes
    -----
    **Developer note** -- The deploy (``ci_hf_space_deploy.yml``) is done only
    when ``source_commit`` is the one it has uploaded. An old copy that still
    answers would pass otherwise.
    """
    return JSONResponse(
        {
            "status": "ok",
            "version": PROXY_VERSION,
            "source_commit": SOURCE_COMMIT,
            "deployment": _deployment_public_status(),
            "capabilities": _public_capabilities(
                _site_endpoints(request.headers), _model_policy(request.headers)
            ),
            "share": _share_store_public_status(),
            "rate_limit": {
                "backend": RATE_LIMIT_BACKEND,
                "shared": RATE_LIMIT_BACKEND == "redis",
                "authoritative": RATE_LIMIT_BACKEND == "redis",
                "ready": (
                    (RATE_LIMIT_BACKEND == "redis" and _SHARED_RATE_LIMITER_READY)
                    or (RATE_LIMIT_BACKEND == "local" and not RATE_LIMIT_REQUIRE_SHARED)
                ),
                "required_shared": RATE_LIMIT_REQUIRE_SHARED,
            },
            "limits": {"max_upstream_response_bytes": MAX_UPSTREAM_RESPONSE_BYTES},
            "cors": _cors_public_status(),
            "page_feedback": _page_feedback_public_status(),
        },
        headers={"Cache-Control": "no-store"},
    )


def _chat_contract_error_code(exc: ChatContractError) -> str:
    """Map a local chat-contract rejection to a bounded public reason code."""
    text = str(exc)
    if text == "requested model is not allowed by this proxy" or text.startswith(
        "model "
    ):
        return "PROXY_MODEL_NOT_ALLOWED"
    if text.startswith("context") or "context field" in text:
        return "PROXY_CONTEXT_INVALID"
    if text.startswith("reasoning") or "reasoning field" in text:
        return "PROXY_REASONING_INVALID"
    if text.startswith("user_message"):
        return "PROXY_USER_MESSAGE_INVALID"
    return "PROXY_CHAT_CONTRACT_INVALID"


def _chat_contract_error_response(exc: ChatContractError) -> JSONResponse:
    """Return a privacy-safe machine-readable local 400 response."""
    code = _chat_contract_error_code(exc)
    logger.warning("AI proxy [%s]: chat request rejected locally.", code)
    return JSONResponse(
        status_code=400,
        content={
            "code": code,
            "error": {
                "type": "proxy_request_rejected",
                "code": code,
                "message": (
                    "This model is not available on this site. Choose another model."
                    if code == "PROXY_MODEL_NOT_ALLOWED"
                    else "The AI proxy rejected the request before provider routing."
                ),
            },
        },
        headers={"Cache-Control": "no-store"},
    )


def _server_owned_chat_body(body: bytes, endpoints: Sequence[ModelEndpoint]) -> bytes:
    """Validate the public chat envelope and build the provider request."""
    req = parse_chat_request(
        body,
        allowed_models=accepted_models(endpoints),
        allowed_namespaces=accepted_namespaces(endpoints),
    )
    if req.resources:
        raise ChatContractError("resources require multipart/form-data transport")
    return encode_upstream_payload(
        req,
        reasoning_enabled=REASONING_ENABLED,
        effort_param=REASONING_EFFORT_PARAM if REASONING_ENABLED else "",
        thinking_param=REASONING_THINKING_PARAM if REASONING_ENABLED else "",
        thinking_mode=REASONING_THINKING_MODE,
        budget_min=REASONING_BUDGET_MIN,
        budget_max=REASONING_BUDGET_MAX,
    )


def _resource_transport_error_response(exc: ResourceTransportError) -> JSONResponse:
    """Map multipart/resource failures to a bounded public response."""
    text = str(exc).lower()
    status = (
        413 if ("limit" in text or "too large" in text or "exceeded" in text) else 400
    )
    code = (
        "PROXY_RESOURCE_TOO_LARGE"
        if status == 413  # ruff: ignore[magic-value-comparison]
        else "PROXY_RESOURCE_INVALID"
    )
    logger.warning("AI proxy [%s]: resource request rejected locally.", code)
    return JSONResponse(
        status_code=status,
        content={
            "code": code,
            "error": {
                "type": "proxy_request_rejected",
                "code": code,
                "message": "The AI proxy rejected a resource before provider routing.",
            },
        },
        headers={"Cache-Control": "no-store"},
    )


async def _chat_request_transport(
    request: Request, *, own: ModelEndpoint | None = None
) -> tuple[bytes, Any, tuple[ResourceUpload, ...], dict[str, Any]]:
    """
    Read JSON-only or multipart ``scikitplot-chat-v1`` without flattening files.

    In standby (billed backends paused) the request is bounded by
    :data:`STANDBY_MAX_REQUEST_BYTES` before anything is parsed, so a caller
    cannot make the Space read large uploads that only a stub could answer.
    With the endpoint of a reader's *own* key neither the pause nor the site's
    model list applies; the endpoint itself checks the model.
    """
    endpoints = _site_endpoints(request.headers)
    # The whole namespace: "stub/slow:1500" and "stub/error:503" carry an
    # argument. _stub_intercept answers every one of them here.
    namespaces = (*accepted_namespaces(endpoints), "stub")
    allowed = None if own is not None else _allowed_requests(request.headers)
    standby = own is None and _PAID_ACCESS.state() == "standby"
    cap = STANDBY_MAX_REQUEST_BYTES if standby else None
    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith("multipart/form-data"):
        body, chat, uploads, stats = await parse_resource_chat_request(
            request,
            allowed_models=allowed,
            allowed_namespaces=namespaces,
            max_request_bytes=min(
                RESOURCE_MAX_REQUEST_BYTES, cap or RESOURCE_MAX_REQUEST_BYTES
            ),
            max_file_bytes=min(RESOURCE_MAX_FILE_BYTES, cap or RESOURCE_MAX_FILE_BYTES),
            max_resource_bytes=min(
                RESOURCE_MAX_TOTAL_BYTES, cap or RESOURCE_MAX_TOTAL_BYTES
            ),
        )
        return body, chat, uploads, stats

    if cap is not None and cap < MAX_BODY_BYTES:
        body = await _read_limited_body(request, cap, "Request (real models paused)")
    else:
        body = await _validated_body(request)
    chat = parse_chat_request(
        body,
        allowed_models=allowed,
        allowed_namespaces=namespaces,
    )
    if chat.resources:
        raise ResourceTransportError("declared resources require multipart/form-data")
    return (
        body,
        chat,
        (),
        {
            "multipart": False,
            "wire_body_bytes": len(body),
            "wire_body_sha256": hashlib.sha256(body).hexdigest(),
        },
    )


async def _close_resource_uploads(uploads: tuple[ResourceUpload, ...]) -> None:
    for row in uploads:
        try:  # ruff: ignore[suppressible-exception]
            await row.close()
        except Exception:  # noqa: BLE001  # ruff: ignore[try-except-in-loop]
            pass


def _resource_route_doc(routes: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Return bounded provider-neutral route diagnostics without private handles."""
    return [
        {
            "resource_id": row.resource_id,
            "route": row.route,
            "reason": row.reason,
            "metadata": row.metadata,
        }
        for row in routes
    ]


def _resource_execution_error_response(
    exc: ResourceExecutionError,
    *,
    adapter_name: str,
    routes: tuple[Any, ...],
) -> JSONResponse:
    """Map provider-resource execution failures to a bounded public vocabulary."""
    text = str(exc).lower()
    if "not enabled" in text:
        status = 501
        code = "PROXY_RESOURCE_EXECUTOR_PENDING"
        public_type = "resource_executor_pending"
        message = (
            "Resource routing is planned but this provider executor is not enabled yet."
        )
    elif (
        "50 mib" in text or "limit" in text or "too large" in text or "exceeded" in text
    ):
        status = 413
        code = "PROXY_RESOURCE_TOO_LARGE"
        public_type = "proxy_request_rejected"
        message = "The resource request exceeds the selected provider route limit."
    elif "route" in text or "modality" in text or "unsupported" in text:
        status = 400
        code = "PROXY_RESOURCE_ROUTE_UNSUPPORTED"
        public_type = "proxy_request_rejected"
        message = "The selected provider cannot execute one or more requested resource routes."
    else:
        status = 502
        code = "UPSTREAM_RESOURCE_EXECUTION_FAILED"
        public_type = "upstream_error"
        message = "The upstream AI provider could not execute the resource request."
    logger.warning(
        "AI proxy [%s]: resource execution failed adapter=%s.", code, adapter_name
    )
    return JSONResponse(
        status_code=status,
        content={
            "code": code,
            "error": {"type": public_type, "code": code, "message": message},
            "resource_adapter": adapter_name,
            "resource_routes": _resource_route_doc(routes),
        },
        headers={"Cache-Control": "no-store"},
    )


def _enforce_executor_route_constraints(
    *,
    executor: Any,
    model: str,
    routes: tuple[Any, ...],
    uploads: tuple[ResourceUpload, ...],
) -> None:
    """Enforce executor route limits before provider preparation/I/O."""
    fn = getattr(executor, "route_constraints", None)
    raw = fn(model) if callable(fn) else {}
    if not isinstance(raw, dict):
        return
    by_id = {row.verified.id: row for row in uploads}
    counts: dict[tuple[str, str], int] = {}
    for route in routes:
        upload = by_id.get(route.resource_id)
        if upload is None:
            raise ResourceExecutionError("resource route/upload identity mismatch")
        modality = str(
            route.metadata.get("modality", upload.verified.detected_modality)
        )
        rows = raw.get(modality)
        spec = rows.get(route.route) if isinstance(rows, dict) else None
        if not isinstance(spec, dict):
            continue
        max_bytes = spec.get("max_file_bytes")
        if max_bytes is not None and int(upload.verified.actual_size) > int(max_bytes):
            raise ResourceExecutionError("selected provider route file limit exceeded")
        mimes = spec.get("mime_types")
        if isinstance(mimes, (list, tuple)) and mimes:
            allowed = {str(row).strip().lower() for row in mimes}
            if str(upload.verified.detected_mime or "").lower() not in allowed:
                raise ResourceExecutionError(
                    "selected provider route MIME is unsupported"
                )
        max_files = spec.get("max_files")
        if max_files is not None:
            key = (modality, route.route)
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > int(max_files):
                raise ResourceExecutionError(
                    "selected provider route file-count limit exceeded"
                )


async def _execute_resource_chat(  # ruff: ignore[too-many-return-statements]
    *,
    chat_req: Any,
    uploads: tuple[ResourceUpload, ...],
    endpoint: ModelEndpoint,
) -> Response:
    """Plan, prepare, execute and clean one first-class provider resource chat."""
    adapter_name = endpoint.provider
    adapter = _RESOURCE_PROVIDER_REGISTRY.get(adapter_name)
    routes = tuple(await adapter.route_resources(chat_req.model, uploads))
    executor = _RESOURCE_EXECUTOR_REGISTRY.get(adapter_name)
    if endpoint.executor is None or not bool(getattr(executor, "enabled", False)):
        return _resource_execution_error_response(
            ResourceExecutionError(f"{adapter_name} resource executor is not enabled"),
            adapter_name=adapter_name,
            routes=routes,
        )
    if not all(
        hasattr(executor, name)
        for name in ("open_chat", "buffered_chat_response", "chat_sse")
    ):
        return _resource_execution_error_response(
            ResourceExecutionError(
                "provider resource executor has no chat execution boundary"
            ),
            adapter_name=adapter_name,
            routes=routes,
        )
    executable = (
        executor.executable_routes(chat_req.model)
        if callable(getattr(executor, "executable_routes", None))
        else {}
    )
    for route in routes:
        modality = str(route.metadata.get("modality", ""))
        if route.route not in set(executable.get(modality, ())):
            return _resource_execution_error_response(
                ResourceExecutionError(
                    "selected provider executor cannot perform the planned resource route"
                ),
                adapter_name=adapter_name,
                routes=routes,
            )

    _enforce_executor_route_constraints(
        executor=executor, model=chat_req.model, routes=routes, uploads=uploads
    )

    chat_executor = executor  # runtime-checked ProviderChatExecutor protocol shape
    session = ResourceExecutionSession(
        provider=adapter_name,
        model=chat_req.model,
        executor=executor,
        routes=routes,
    )
    upstream: httpx.Response | None = None
    stream_handed_off = False
    try:
        await session.prepare(uploads)
        upstream = await chat_executor.open_chat(
            chat=chat_req,
            handles=session.private_handles,
        )
        if (
            upstream.status_code < 200  # ruff: ignore[magic-value-comparison]
            or upstream.status_code >= 300  # ruff: ignore[magic-value-comparison]
        ):
            status = upstream.status_code
            refusal = await _note_refusal(upstream, endpoint, chat_req.model)
            await upstream.aclose()
            upstream = None
            return JSONResponse(
                status_code=status,
                content={
                    "code": refusal.code,
                    "error": {
                        "type": "upstream_error",
                        "code": refusal.code,
                        "message": refusal.message,
                    },
                },
                headers={"Cache-Control": "no-store"},
            )
        _note_answer(endpoint, chat_req.model)
        if bool(chat_req.stream) and (
            "text/event-stream" in (upstream.headers.get("content-type") or "").lower()
        ):

            async def _stream() -> AsyncGenerator[bytes, None]:
                bridge = chat_executor.chat_sse(
                    upstream, maximum=MAX_UPSTREAM_RESPONSE_BYTES
                )
                try:
                    async for frame in bridge:
                        yield frame
                finally:
                    # Explicitly close the provider bridge first.  An ``async for``
                    # interrupted by downstream cancellation does not otherwise
                    # guarantee the inner async generator's ``finally`` finishes
                    # before provider-file cleanup begins.
                    aclose = getattr(bridge, "aclose", None)
                    if callable(aclose):
                        await aclose()
                    try:
                        if not upstream.is_closed:
                            await upstream.aclose()
                    finally:
                        await session.close_shielded()

            stream_handed_off = True
            return StreamingResponse(
                _stream(),
                status_code=200,
                media_type="text/event-stream",
                headers={"Cache-Control": "no-store"},
            )

        payload = await chat_executor.buffered_chat_response(
            upstream, maximum=MAX_UPSTREAM_RESPONSE_BYTES
        )
        return JSONResponse(
            status_code=200,
            content=payload,
            headers={"Cache-Control": "no-store"},
        )
    except ResourceExecutionError as exc:
        return _resource_execution_error_response(
            exc, adapter_name=adapter_name, routes=routes
        )
    finally:
        # A StreamingResponse owns provider cleanup until its body terminates or
        # downstream cancellation closes the generator.  All other paths release
        # provider files before returning to the browser.
        if not stream_handed_off:
            if upstream is not None and not upstream.is_closed:
                await upstream.aclose()
            await session.close_shielded()


def _provider_artifact_error_response(  # ruff: ignore[too-many-branches]
    exc: ProviderArtifactError,
) -> JSONResponse:
    """Map generated-artifact failures to bounded public semantics."""
    code = exc.code
    if code == "PROVIDER_ARTIFACT_REQUEST_TOO_LARGE":
        status, public = (
            413,
            "The binary artifact generation request exceeds the configured limit.",
        )
    elif code == "PROVIDER_ARTIFACT_GENERATOR_UNAVAILABLE":
        status, public = (
            404,
            "The requested binary artifact generator is not available on this proxy.",
        )
    elif code == "PROVIDER_ARTIFACT_DUPLICATE":
        status, public = (
            409,
            "An equivalent binary artifact generation is already active or was generated recently; use explicit regeneration to request another candidate.",
        )
    elif code == "PROVIDER_ARTIFACT_REGENERATION_INVALID":
        status, public = (
            409,
            "The requested regeneration lifecycle is unavailable, expired, or incompatible with this generator.",
        )
    elif code in {"PROVIDER_ARTIFACT_CANCELLED", "PROVIDER_ARTIFACT_CANCEL_INVALID"}:
        status, public = (
            409,
            "The binary artifact generation was cancelled or its cancellation capability is no longer valid.",
        )
    elif code == "PROVIDER_ARTIFACT_PROVENANCE_INVALID":
        status, public = (
            409,
            "The provider artifact lifecycle is expired or does not match the replacement bytes.",
        )
    elif code == "PROVIDER_ARTIFACT_LIFECYCLE_BUSY":
        status, public = (
            503,
            "The ephemeral artifact lifecycle registry is temporarily at capacity; retry later.",
        )
    elif code in {
        "PROVIDER_ARTIFACT_LIFECYCLE_UNAVAILABLE",
        "PROVIDER_ARTIFACT_REDIS_UNAVAILABLE",
        "PROVIDER_ARTIFACT_REDIS_OPERATION_FAILED",
        "PROVIDER_ARTIFACT_REDIS_NOT_INITIALIZED",
    }:
        status, public = (
            503,
            "The provider artifact lifecycle authority is temporarily unavailable.",
        )
    elif code in {
        "PROVIDER_ARTIFACT_KIND_UNSUPPORTED",
        "PROVIDER_ARTIFACT_MIME_UNSUPPORTED",
        "PROVIDER_ARTIFACT_CAPABILITY_MISMATCH",
        "PROVIDER_ARTIFACT_REQUEST_INVALID",
    }:
        status, public = (
            422,
            "The binary artifact generation request is outside the advertised generator contract.",
        )
    elif code in {
        "PROVIDER_ARTIFACT_OUTPUT_TOO_LARGE",
        "PROVIDER_ARTIFACT_UPSTREAM_TOO_LARGE",
    }:
        status, public = (
            502,
            "The generated artifact exceeded the proxy output safety limit.",
        )
    elif code in {
        "PROVIDER_ARTIFACT_OUTPUT_INVALID",
        "PROVIDER_ARTIFACT_OUTPUT_TYPE_MISMATCH",
        "PROVIDER_ARTIFACT_RECEIPT_INVALID",
    }:
        status, public = (
            502,
            "The generated artifact failed the proxy verification boundary.",
        )
    elif code == "PROVIDER_ARTIFACT_UPSTREAM_REJECTED":
        status, public = 502, "The configured artifact generator rejected the request."
    elif code == "PROVIDER_ARTIFACT_UPSTREAM_UNAVAILABLE":
        status, public = (
            502,
            "The configured artifact generator is temporarily unavailable.",
        )
    else:
        status, public = 400, "The binary artifact generation request is invalid."
    logger.warning("AI proxy [%s]: provider artifact output rejected.", code)
    return JSONResponse(
        status_code=status,
        content={
            "code": code,
            "error": {
                "type": "provider_artifact_output_error",
                "code": code,
                "message": public,
            },
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/v1/image")
@app.post("/v1/artifacts/provider-output")
async def provider_artifact_output(request: Request) -> Response:
    """Generate one bounded ephemeral binary candidate without ZIP authority."""
    client_ip = _client_ip(request)
    allowed, _count = await _consume_rate_limit(
        _provider_artifact_rl,
        _provider_artifact_rl_lock,
        client_ip,
        limit=PROVIDER_ARTIFACT_RATE_LIMIT_PER_HOUR,
        scope="provider-artifact-output",
    )
    if not allowed:
        logger.warning(
            json.dumps(
                {"event": "provider_artifact.ratelimit", "ip": _mask_ip(client_ip)}
            )
        )
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for provider artifact generation.",
            headers={"Retry-After": "3600"},
        )
    if (
        _PROVIDER_ARTIFACT_LIFECYCLE_CONFIG_ERROR
        or not _PROVIDER_ARTIFACT_LIFECYCLE_READY
        or (
            PROVIDER_ARTIFACT_LIFECYCLE_REQUIRE_SHARED
            and not bool(_PROVIDER_ARTIFACT_LIFECYCLE.manifest().get("shared"))
        )
    ):
        return _provider_artifact_error_response(
            ProviderArtifactError("PROVIDER_ARTIFACT_LIFECYCLE_UNAVAILABLE")
        )
    artifact = None
    lifecycle_id = ""
    generation_task: asyncio.Task | None = None
    try:
        body = await _read_limited_body(
            request, PROVIDER_ARTIFACT_MAX_REQUEST_BYTES, "Provider artifact request"
        )
        parsed = parse_provider_artifact_request(body)
        spec = _PROVIDER_ARTIFACT_OUTPUT_REGISTRY.spec(parsed.generator_id)
        if spec is None:
            raise ProviderArtifactError("PROVIDER_ARTIFACT_GENERATOR_UNAVAILABLE")
        if not spec.diagnostic:
            await _admit_paid_request(request, operation="image")
        lifecycle_id = await _PROVIDER_ARTIFACT_LIFECYCLE.begin(
            parsed, provider=spec.provider, model=spec.model
        )
        generation_task = asyncio.create_task(
            _PROVIDER_ARTIFACT_OUTPUT_REGISTRY.generate(parsed)
        )
        await _PROVIDER_ARTIFACT_LIFECYCLE.attach_task(lifecycle_id, generation_task)
        try:
            artifact = await generation_task
        except asyncio.CancelledError as exc:
            await _PROVIDER_ARTIFACT_LIFECYCLE.fail(lifecycle_id, cancelled=True)
            raise ProviderArtifactError("PROVIDER_ARTIFACT_CANCELLED") from exc
        artifact.file.seek(0, os.SEEK_END)
        output_size = artifact.file.tell()
        artifact.file.seek(0)
        if output_size != artifact.receipt.output_size:
            raise ProviderArtifactError("PROVIDER_ARTIFACT_OUTPUT_INVALID")
        artifact.receipt = await _PROVIDER_ARTIFACT_LIFECYCLE.complete(
            lifecycle_id, artifact.receipt
        )
        receipt_header = encode_provider_artifact_receipt_header(artifact.receipt)
    except ProviderArtifactError as exc:
        if lifecycle_id:
            await _PROVIDER_ARTIFACT_LIFECYCLE.fail(
                lifecycle_id, cancelled=exc.code == "PROVIDER_ARTIFACT_CANCELLED"
            )
        if generation_task is not None and not generation_task.done():
            generation_task.cancel()
        if artifact is not None:
            artifact.close()
        return _provider_artifact_error_response(exc)

    assert artifact is not None  # ruff: ignore[assert]
    delivered = False

    async def _stream_generated() -> AsyncGenerator[bytes, None]:
        nonlocal delivered
        try:
            while True:
                chunk = await asyncio.to_thread(artifact.file.read, 1024 * 1024)
                if not chunk:
                    delivered = True
                    break
                yield chunk
        finally:
            artifact.close()
            if delivered and lifecycle_id:
                await _PROVIDER_ARTIFACT_LIFECYCLE.mark_delivered(lifecycle_id)

    return StreamingResponse(
        _stream_generated(),
        status_code=200,
        media_type=artifact.receipt.mime_type,
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": f'attachment; filename="{artifact.filename}"',
            "Content-Length": str(artifact.receipt.output_size),
            "X-Content-Type-Options": "nosniff",
            "X-AI-Artifact-Contract": PROVIDER_ARTIFACT_RECEIPT_CONTRACT,
            "X-AI-Artifact-Receipt": receipt_header,
            "X-AI-Artifact-SHA256": artifact.receipt.output_sha256,
        },
    )


@app.post("/v1/artifacts/provider-output/cancel")
async def provider_artifact_output_cancel(request: Request) -> Response:
    """Cancel one in-flight generation using an ephemeral browser-held capability."""
    if (
        _PROVIDER_ARTIFACT_LIFECYCLE_CONFIG_ERROR
        or not _PROVIDER_ARTIFACT_LIFECYCLE_READY
    ):
        return _provider_artifact_error_response(
            ProviderArtifactError("PROVIDER_ARTIFACT_LIFECYCLE_UNAVAILABLE")
        )
    try:
        body = await _read_limited_body(request, 2048, "Provider artifact cancellation")
        try:
            doc = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ProviderArtifactError("PROVIDER_ARTIFACT_CANCEL_INVALID") from exc
        if (
            not isinstance(doc, dict)
            or set(doc) != {"contract", "cancel_token"}
            or doc.get("contract") != PROVIDER_ARTIFACT_CANCEL_CONTRACT
            or not isinstance(doc.get("cancel_token"), str)
        ):
            raise ProviderArtifactError("PROVIDER_ARTIFACT_CANCEL_INVALID")
        status = await _PROVIDER_ARTIFACT_LIFECYCLE.cancel(
            doc["cancel_token"].strip().lower()
        )
        return JSONResponse(
            status_code=200, content=dict(status), headers={"Cache-Control": "no-store"}
        )
    except ProviderArtifactError as exc:
        return _provider_artifact_error_response(exc)


def _zip_artifact_error_response(exc: ZipArtifactError) -> JSONResponse:
    """Map ZIP artifact failures to bounded public semantics without file data."""
    code = exc.code
    if code in {"ZIP_EDIT_TOO_LARGE", "ZIP_EDIT_MANIFEST_TOO_LARGE"}:
        status = 413
        public = "ZIP edit request exceeds the configured artifact limits."
    elif code == "ZIP_EDIT_NOT_AUTHORIZED":
        status = 403
        public = "A proposed replacement path was not explicitly authorized."
    elif code == "ZIP_EDIT_SOURCE_MISMATCH":
        status = 409
        public = "The source archive generation no longer matches the edit manifest."
    elif code == "ZIP_EDIT_REPLACEMENT_MISMATCH":
        status = 422
        public = (
            "One or more replacement byte generations do not match the edit manifest."
        )
    elif code == "ZIP_EDIT_WORKSPACE_REJECTED":
        status = 400
        public = "The source archive or requested rewrite is outside the safe ZIP workspace contract."
    elif code == "ZIP_EDIT_VERIFICATION_FAILED":
        status = 500
        public = "The modified ZIP failed the server verification boundary."
    elif code == "ZIP_EDIT_MANIFEST_INVALID":
        status = 422
        public = "The ZIP edit authorization manifest is invalid."
    else:
        status = 400
        public = "The ZIP edit artifact request is invalid."
    logger.warning("AI proxy [%s]: ZIP edit artifact rejected locally.", code)
    return JSONResponse(
        status_code=status,
        content={
            "code": code,
            "error": {
                "type": "zip_edit_artifact_error",
                "code": code,
                "message": public,
            },
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/v1/artifacts/zip-edit")
async def zip_edit_artifact(  # ruff: ignore[too-many-branches]
    request: Request,
) -> Response:
    """Apply explicitly authorized existing-file replacements to a complete ZIP.

    Provider/model output is never an archive authority. The client supplies a
    strict manifest separating authorization paths from proposed replacements;
    the proxy independently binds source/replacement byte generations and then
    delegates the complete-tree rewrite to the server-owned ZIP workspace.
    """
    client_ip = _client_ip(request)
    allowed, _count = await _consume_rate_limit(
        _zip_edit_rl,
        _zip_edit_rl_lock,
        client_ip,
        limit=ZIP_EDIT_RATE_LIMIT_PER_HOUR,
        scope="zip-edit",
    )
    if not allowed:
        logger.warning(
            json.dumps({"event": "zip_edit.ratelimit", "ip": _mask_ip(client_ip)})
        )
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for ZIP edit artifact requests.",
            headers={"Retry-After": "3600"},
        )

    parsed = None
    artifact = None
    provider_artifact_ids: tuple[str, ...] = ()
    provider_reservation_id = ""
    try:
        parsed = await parse_zip_edit_request(request)
        correlations = tuple(
            (replacement.provider_artifact_id, replacement.sha256, replacement.size)
            for replacement in parsed.manifest.replacements
            if replacement.provider_artifact_id
        )
        if correlations and (
            _PROVIDER_ARTIFACT_LIFECYCLE_CONFIG_ERROR
            or not _PROVIDER_ARTIFACT_LIFECYCLE_READY
            or (
                PROVIDER_ARTIFACT_LIFECYCLE_REQUIRE_SHARED
                and not bool(_PROVIDER_ARTIFACT_LIFECYCLE.manifest().get("shared"))
            )
        ):
            raise ProviderArtifactError("PROVIDER_ARTIFACT_LIFECYCLE_UNAVAILABLE")
        (
            provider_reservation_id,
            provider_artifact_ids,
        ) = await _PROVIDER_ARTIFACT_LIFECYCLE.reserve_zip_correlations(correlations)
        # ZIP validation, CRC verification and compression are blocking work.
        # Keep them off the async request loop while preserving server-owned
        # spooled file generations.
        artifact = await asyncio.to_thread(build_zip_edit_artifact, parsed)
        if provider_artifact_ids:
            artifact.receipt = replace(
                artifact.receipt,
                provider_artifact_ids=provider_artifact_ids,
            )
    except ProviderArtifactError as exc:
        if provider_reservation_id:
            await _PROVIDER_ARTIFACT_LIFECYCLE.release_zip_reservation(
                provider_artifact_ids, provider_reservation_id
            )
        return _provider_artifact_error_response(exc)
    except ZipArtifactError as exc:
        if provider_reservation_id:
            await _PROVIDER_ARTIFACT_LIFECYCLE.release_zip_reservation(
                provider_artifact_ids, provider_reservation_id
            )
        return _zip_artifact_error_response(exc)
    except Exception:
        if provider_reservation_id:
            await _PROVIDER_ARTIFACT_LIFECYCLE.release_zip_reservation(
                provider_artifact_ids, provider_reservation_id
            )
        raise
    finally:
        if parsed is not None:
            await parsed.close()

    assert artifact is not None  # ruff: ignore[assert]
    try:
        artifact.file.seek(0, os.SEEK_END)
        output_size = artifact.file.tell()
        artifact.file.seek(0)
        receipt_header = encode_zip_edit_receipt_header(artifact.receipt)
    except Exception:
        artifact.close()
        if provider_reservation_id:
            await _PROVIDER_ARTIFACT_LIFECYCLE.release_zip_reservation(
                provider_artifact_ids, provider_reservation_id
            )
        raise

    zip_delivered = False

    async def _stream_zip() -> AsyncGenerator[bytes, None]:
        nonlocal zip_delivered
        try:
            while True:
                chunk = await asyncio.to_thread(artifact.file.read, 1024 * 1024)
                if not chunk:
                    zip_delivered = True
                    break
                yield chunk
        finally:
            artifact.close()
            # A candidate becomes terminal only after the correlated ZIP body
            # actually reaches the end of the server stream.  Interrupted
            # downloads therefore do not consume provenance authority forever.
            if provider_reservation_id:
                if zip_delivered:
                    await _PROVIDER_ARTIFACT_LIFECYCLE.mark_applied(
                        provider_artifact_ids, provider_reservation_id
                    )
                else:
                    await _PROVIDER_ARTIFACT_LIFECYCLE.release_zip_reservation(
                        provider_artifact_ids, provider_reservation_id
                    )

    return StreamingResponse(
        _stream_zip(),
        status_code=200,
        media_type="application/zip",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": f'attachment; filename="{artifact.filename}"',
            "Content-Length": str(output_size),
            "X-Content-Type-Options": "nosniff",
            "X-AI-Artifact-Contract": ZIP_EDIT_RECEIPT_CONTRACT,
            "X-AI-Artifact-Receipt": receipt_header,
            "X-AI-Artifact-SHA256": artifact.receipt.output_sha256,
        },
    )


_VIDEO_GENERATION_MAX_RESPONSE_BYTES: int = 512 * 1024


def _video_generation_ready() -> bool:
    return (
        not _VIDEO_GENERATION_CONFIG_ERROR
        and VIDEO_GENERATION_MODE in {"stub", "upstream"}
        and (
            VIDEO_GENERATION_MODE != "upstream" or bool(_VIDEO_GENERATION_UPSTREAM_URL)
        )
    )


def _video_generation_error_response(
    exc: VideoGenerationError,
    *,
    status_code: int | None = None,
) -> JSONResponse:
    mapping = {
        "VIDEO_JOB_NOT_FOUND": 404,
        "VIDEO_ACTION_INVALID_STATE": 409,
        "VIDEO_ACTION_UNSUPPORTED": 405,
        "VIDEO_REQUEST_TOO_LARGE": 413,
    }
    status = int(status_code or mapping.get(exc.code, 422))
    logger.warning("AI proxy [%s]: video generation request rejected.", exc.code)
    return JSONResponse(
        status_code=status,
        content={
            "code": exc.code,
            "error": {
                "type": "video_generation_error",
                "code": exc.code,
                "message": exc.message,
            },
        },
        headers={"Cache-Control": "no-store"},
    )


def _video_generation_require_ready() -> None:
    if not _video_generation_ready():
        raise HTTPException(
            status_code=503,
            detail="Video generation is not enabled by this proxy deployment.",
        )


async def _video_generation_upstream(  # ruff: ignore[too-many-branches]
    method: str,
    suffix: str = "",
    *,
    body: bytes | None = None,
    idempotency_key: str = "",
) -> tuple[int, Any]:
    """Delegate one bounded lifecycle call to the configured generation service.

    The browser never receives ``VIDEO_GENERATION_UPSTREAM_TOKEN`` and the proxy
    never forwards arbitrary browser destinations.  ``suffix`` is assembled
    only from locally validated generation ids and fixed lifecycle action names.
    """
    if _http_client is None:
        raise HTTPException(
            status_code=503,
            detail="Video generation transport is unavailable.",
        )
    if not _VIDEO_GENERATION_UPSTREAM_URL:
        raise HTTPException(
            status_code=503,
            detail="Video generation upstream is not configured.",
        )
    url = _VIDEO_GENERATION_UPSTREAM_URL + suffix
    headers: dict[str, str] = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    if VIDEO_GENERATION_UPSTREAM_TOKEN:
        headers["Authorization"] = "Bearer " + VIDEO_GENERATION_UPSTREAM_TOKEN
    response: httpx.Response | None = None
    try:
        timeout = httpx.Timeout(
            connect=min(15.0, VIDEO_GENERATION_TIMEOUT_SECONDS),
            read=VIDEO_GENERATION_TIMEOUT_SECONDS,
            write=min(60.0, VIDEO_GENERATION_TIMEOUT_SECONDS),
            pool=min(15.0, VIDEO_GENERATION_TIMEOUT_SECONDS),
        )
        req = _http_client.build_request(
            method.upper(), url, content=body, headers=headers, timeout=timeout
        )
        response = await _http_client.send(req, stream=True)
        content = await _read_upstream_limited(
            response, _VIDEO_GENERATION_MAX_RESPONSE_BYTES
        )
        if not content:
            payload: Any = {}
        else:
            try:
                payload = json.loads(content.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                logger.warning(
                    "AI proxy [VIDEO_UPSTREAM_RESPONSE_INVALID]: upstream returned non-JSON content."
                )
                raise HTTPException(
                    status_code=502,
                    detail="Video generation upstream returned an invalid response.",
                ) from exc
        return int(response.status_code), payload
    except _UpstreamResponseTooLarge as exc:
        raise HTTPException(
            status_code=502,
            detail="Video generation upstream response exceeded the proxy safety limit.",
        ) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504, detail="Video generation upstream timed out."
        ) from exc
    except httpx.HTTPError as exc:
        logger.warning(
            "AI proxy [VIDEO_UPSTREAM_UNAVAILABLE]: video generation transport failed."
        )
        raise HTTPException(
            status_code=502, detail="Video generation upstream is unavailable."
        ) from exc
    finally:
        if response is not None:
            await response.aclose()


def _video_generation_upstream_error(status: int, payload: Any) -> JSONResponse:
    message = "Video generation upstream rejected the request."
    code = "VIDEO_UPSTREAM_REJECTED"
    if isinstance(payload, dict):
        raw_detail = payload.get("detail")
        raw_error = payload.get("error")
        if isinstance(raw_detail, str) and raw_detail.strip():
            message = raw_detail.strip()[:600]
        elif isinstance(raw_error, dict) and isinstance(raw_error.get("message"), str):
            message = str(raw_error["message"]).strip()[:600] or message
        raw_code = payload.get("code") or (
            raw_error.get("code") if isinstance(raw_error, dict) else ""
        )
        if isinstance(raw_code, str) and re.fullmatch(r"[A-Z0-9_.:-]{1,120}", raw_code):
            code = raw_code
    safe_status = (
        status if 400 <= status <= 599 else 502  # ruff: ignore[magic-value-comparison]
    )
    return JSONResponse(
        status_code=safe_status,
        content={
            "code": code,
            "error": {
                "type": "video_generation_error",
                "code": code,
                "message": message,
            },
        },
        headers={"Cache-Control": "no-store"},
    )


def _audio_generation_error_response(exc: AudioGenerationError) -> JSONResponse:
    code = exc.code
    if code in {"REQUEST_INVALID", "IDEMPOTENCY_INVALID"}:
        status = 422
    elif code == "REQUEST_TOO_LARGE":
        status = 413
    elif code == "IDEMPOTENCY_CONFLICT":
        status = 409
    elif code in {"MODEL_UNKNOWN", "NO_COMPATIBLE_DEPLOYMENT"} or code == "QUEUE_FULL":
        status = 503
    elif code in {"JOB_NOT_ACCESSIBLE", "ARTIFACT_NOT_ACCESSIBLE"}:
        status = 404
    elif code == "JOB_NOT_CANCELLABLE":
        status = 409
    else:
        status = 500
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "type": "generation_error",
                "code": code,
                "layer": "request" if code.startswith("REQUEST") else "lifecycle",
                "message": (
                    exc.message or "Audio generation request could not be completed."
                ),
                "retryable": bool(getattr(exc, "retryable", False)),
            }
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/v1/audio")
async def audio_generation_create(request: Request) -> Response:
    """Create one asynchronous narration job using server-owned renderer policy."""
    if _AUDIO_GENERATION_SERVICE is None:
        return _audio_generation_error_response(
            AudioGenerationError("NO_COMPATIBLE_DEPLOYMENT"),
        )
    client_ip = _client_ip(request)
    # Idempotent replay is resolved by the service before paid execution, but
    # this compatibility route still keeps the same bounded per-IP admission as
    # the other media surfaces.
    body = await _read_limited_body(
        request, AUDIO_GENERATION_MAX_REQUEST_BYTES, "Audio generation request"
    )
    try:
        parsed = parse_audio_generation_request(body)
        idem = str(request.headers.get("Idempotency-Key", "")).strip()
        # Fast replay path: submit() returns the original job when the key/body match.
        # Rate admission remains bounded for genuinely new requests.
        existing = getattr(_AUDIO_GENERATION_SERVICE, "_idempotency", {}).get(idem)
        endpoints, model = _route_of(request.headers, parsed.selected_model)
        if existing is None and not _resource_model_allowed(model, endpoints):
            raise AudioGenerationError("MODEL_UNKNOWN")
        if existing is None and any(
            spec.kind == "audio" and not spec.diagnostic
            for spec in _PROVIDER_ARTIFACT_OUTPUT_REGISTRY.public_specs()
        ):
            await _admit_paid_request(request, operation="audio")
        if existing is None:
            allowed, _count = await _consume_rate_limit(
                _audio_generation_rl,
                _audio_generation_rl_lock,
                client_ip,
                limit=12,
                scope="audio-generation",
            )
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded for audio generation.",
                    headers={"Retry-After": "3600"},
                )
        job = await _AUDIO_GENERATION_SERVICE.submit(parsed, idem)
        current, artifact = await _AUDIO_GENERATION_SERVICE.get(
            job.generation_id, job.capability
        )
        return JSONResponse(
            status_code=202 if current.state in {"queued", "running"} else 200,
            content=current.public(artifact),
            headers={"Cache-Control": "no-store"},
        )
    except AudioGenerationError as exc:
        return _audio_generation_error_response(exc)


@app.get("/v1/audio/{generation_id}")
async def audio_generation_status(generation_id: str, request: Request) -> Response:
    if _AUDIO_GENERATION_SERVICE is None:
        return _audio_generation_error_response(
            AudioGenerationError("NO_COMPATIBLE_DEPLOYMENT"),
        )
    try:
        job, artifact = await _AUDIO_GENERATION_SERVICE.get(
            generation_id, request.headers.get("X-Generation-Capability", "")
        )
        return JSONResponse(
            content=job.public(artifact), headers={"Cache-Control": "no-store"}
        )
    except AudioGenerationError as exc:
        return _audio_generation_error_response(exc)


@app.post("/v1/audio/{generation_id}/cancel")
async def audio_generation_cancel(generation_id: str, request: Request) -> Response:
    if _AUDIO_GENERATION_SERVICE is None:
        return _audio_generation_error_response(
            AudioGenerationError("NO_COMPATIBLE_DEPLOYMENT"),
        )
    try:
        job = await _AUDIO_GENERATION_SERVICE.cancel(
            generation_id, request.headers.get("X-Generation-Capability", "")
        )
        return JSONResponse(content=job.public(), headers={"Cache-Control": "no-store"})
    except AudioGenerationError as exc:
        return _audio_generation_error_response(exc)


@app.get("/v1/generated-artifacts/{artifact_id}")
async def generated_artifact(artifact_id: str, request: Request) -> Response:
    if _AUDIO_GENERATION_SERVICE is None:
        return _audio_generation_error_response(
            AudioGenerationError("ARTIFACT_NOT_ACCESSIBLE"),
        )
    try:
        artifact = await _AUDIO_GENERATION_SERVICE.artifact(
            artifact_id, request.headers.get("X-Artifact-Capability", "")
        )
        return Response(
            content=artifact.data,
            media_type=artifact.mime_type,
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Content-Disposition": "inline",
            },
        )
    except AudioGenerationError as exc:
        return _audio_generation_error_response(exc)


def _document_generation_error_response(exc: DocumentGenerationError) -> JSONResponse:
    status = {
        "REQUEST_INVALID": 422,
        "REQUEST_TOO_LARGE": 413,
        "MODEL_UNKNOWN": 422,
        "UPSTREAM_RESPONSE_INVALID": 502,
        "UPSTREAM_RESPONSE_TOO_LARGE": 502,
    }.get(exc.code, 502)
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "type": "document_generation_error",
                "code": exc.code,
                "message": exc.message or "Document generation could not be completed.",
            }
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/v1/document")
async def document_generation_create(request: Request) -> Response:
    """Generate one bounded text document through the existing chat model authority."""
    client_ip = _client_ip(request)
    allowed, _count = await _consume_rate_limit(
        _document_generation_rl,
        _document_generation_rl_lock,
        client_ip,
        limit=DOCUMENT_GENERATION_RATE_LIMIT_PER_HOUR,
        scope="document-generation",
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for document generation.",
            headers={"Retry-After": "3600"},
        )
    try:
        body = await _read_limited_body(
            request,
            MAX_DOCUMENT_GENERATION_REQUEST_BYTES,
            "Document generation request",
        )
        parsed = parse_document_generation_request(body)
        policy = _model_policy(request.headers)
        requested = parsed.selected_model or _default_model(
            _site_endpoints(request.headers), policy
        )
        endpoints, model = _route_of(request.headers, requested)
        if not _resource_model_allowed(model, endpoints):
            raise DocumentGenerationError(
                "MODEL_UNKNOWN", "selected model is not available"
            )
        public_chat = json.dumps(
            {
                "contract": CHAT_CONTRACT,
                "model": model,
                "user_message": build_document_prompt(parsed),
                "context": {
                    "page_text": "",
                    "page_descriptor": "AI Learn document generation",
                },
                "max_tokens": min(12_000, 32_000),
                "stream": False,
                "reasoning": {},
                "resources": [],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        stubbed = await _stub_intercept(public_chat, request.headers)
        response = stubbed
        if response is None:
            await _admit_paid_request(request, operation="document")
            upstream_body = _server_owned_chat_body(public_chat, endpoints)
            response = await _ask(
                endpoints,
                model,
                lambda endpoint: _forward(
                    upstream_body, endpoint=endpoint, structured_body=public_chat
                ),
                fallback=policy.fallback,
            )
        if response.status_code != 200:  # ruff: ignore[magic-value-comparison]
            # The status and a known reason; never an arbitrary upstream body.
            refusal = refusal_in(getattr(response, "body", None))
            return JSONResponse(
                status_code=(
                    response.status_code  # lint
                    if 400  # ruff: ignore[magic-value-comparison]
                    <= response.status_code
                    <= 599  # ruff: ignore[magic-value-comparison]
                    else 502  # ruff: ignore[magic-value-comparison]
                ),
                content={
                    "error": {
                        "type": "document_generation_error",
                        "code": refusal.code if refusal else "UPSTREAM_REJECTED",
                        "message": (
                            refusal.message
                            if refusal
                            else "The selected model could not generate the document."
                        ),
                    }
                },
                headers={"Cache-Control": "no-store"},
            )
        raw_body = getattr(response, "body", None)
        if not isinstance(raw_body, (bytes, bytearray)):
            raise DocumentGenerationError(
                "UPSTREAM_RESPONSE_INVALID",
                "document generation requires a non-stream JSON response",
            )
        try:
            payload = json.loads(bytes(raw_body))
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise DocumentGenerationError("UPSTREAM_RESPONSE_INVALID") from exc
        content = extract_text_completion(payload)
        return JSONResponse(
            content=build_document_response(
                parsed,
                content,
                selected_model=requested,
                finish_reason=finish_reason_of(payload),
            ),
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )
    except DocumentGenerationError as exc:
        return _document_generation_error_response(exc)
    except ChatContractError as exc:
        return _chat_contract_error_response(exc)


@app.post("/v1/video")
async def create_video_generation(request: Request) -> Response:
    """Create one idempotent video-generation job.

    ``stub`` mode exercises the complete browser lifecycle but never publishes
    media. ``upstream`` mode forwards only the validated canonical envelope to
    the configured server-side generation service.
    """
    _video_generation_require_ready()
    client_ip = _client_ip(request)
    allowed, _count = await _consume_rate_limit(
        _video_generation_rl,
        _video_generation_rl_lock,
        client_ip,
        limit=VIDEO_GENERATION_RATE_LIMIT_PER_HOUR,
        scope="video-generation",
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for video generation.",
            headers={"Retry-After": "3600"},
        )
    try:
        idempotency_key = validate_idempotency_key(
            request.headers.get("Idempotency-Key", "")
        )
        raw = await _read_limited_body(
            request, VIDEO_GENERATION_MAX_BODY_BYTES, "Video generation"
        )
        request_doc = parse_video_generation_request(raw)
    except VideoGenerationError as exc:
        return _video_generation_error_response(exc)

    if VIDEO_GENERATION_MODE == "stub":
        job = _VIDEO_GENERATION_STUB.create(request_doc, idempotency_key)
        return JSONResponse(
            normalize_video_job(job),
            status_code=202,
            headers={
                "Cache-Control": "no-store",
                "X-Video-Generation-Test-Mode": "true",
            },
        )

    await _admit_paid_request(request, operation="video")
    canonical = json.dumps(
        request_doc, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    status, payload = await _video_generation_upstream(
        "POST", body=canonical, idempotency_key=idempotency_key
    )
    if status < 200 or status >= 300:  # ruff: ignore[magic-value-comparison]
        return _video_generation_upstream_error(status, payload)
    try:
        job = normalize_video_job(payload)
    except VideoGenerationError as exc:
        return _video_generation_error_response(exc, status_code=502)
    return JSONResponse(
        job,
        status_code=(
            202 if status == 202 else 200  # ruff: ignore[magic-value-comparison]
        ),
        headers={
            "Cache-Control": "no-store",
        },
    )


@app.get("/v1/video")
async def list_video_generations(request: Request) -> Response:
    """Enumerate only deterministic stub jobs.

    The production Learn UI keeps its private library as browser-local opaque
    receipts and polls individual status URLs.  Forwarding a public collection
    GET to an upstream service could accidentally expose another reader's jobs,
    so upstream enumeration is deliberately closed until an authenticated
    ownership contract exists.
    """
    _video_generation_require_ready()
    if VIDEO_GENERATION_MODE != "stub":
        return JSONResponse(
            status_code=405,
            content={
                "code": "VIDEO_ENUMERATION_DISABLED",
                "error": {
                    "type": "video_generation_error",
                    "code": "VIDEO_ENUMERATION_DISABLED",
                    "message": (
                        "Video job enumeration is not available on the public generation gateway."
                    ),
                },
            },
            headers={"Cache-Control": "no-store", "Allow": "POST"},
        )
    return JSONResponse(
        {
            "contract": VIDEO_GENERATION_JOB_CONTRACT,
            "jobs": _VIDEO_GENERATION_STUB.list(),
        },
        headers={"Cache-Control": "no-store", "X-Video-Generation-Test-Mode": "true"},
    )


@app.get("/v1/video/{generation_id}")
async def get_video_generation(generation_id: str) -> Response:
    _video_generation_require_ready()
    try:
        generation_id = validate_generation_id(generation_id)
        if VIDEO_GENERATION_MODE == "stub":
            return JSONResponse(
                normalize_video_job(_VIDEO_GENERATION_STUB.get(generation_id)),
                headers={
                    "Cache-Control": "no-store",
                    "X-Video-Generation-Test-Mode": "true",
                },
            )
    except VideoGenerationError as exc:
        return _video_generation_error_response(exc)
    status, payload = await _video_generation_upstream("GET", "/" + generation_id)
    if status < 200 or status >= 300:  # ruff: ignore[magic-value-comparison]
        return _video_generation_upstream_error(status, payload)
    try:
        job = normalize_video_job(payload)
    except VideoGenerationError as exc:
        return _video_generation_error_response(exc, status_code=502)
    return JSONResponse(job, headers={"Cache-Control": "no-store"})


async def _video_generation_action(generation_id: str, action: str) -> Response:
    _video_generation_require_ready()
    try:
        generation_id = validate_generation_id(generation_id)
        if action not in VIDEO_GENERATION_ACTIONS:
            raise VideoGenerationError(
                "VIDEO_ACTION_UNSUPPORTED",
                "Unsupported video generation lifecycle action.",
            )
        if VIDEO_GENERATION_MODE == "stub":
            return JSONResponse(
                normalize_video_job(
                    _VIDEO_GENERATION_STUB.action(generation_id, action)
                ),
                headers={
                    "Cache-Control": "no-store",
                    "X-Video-Generation-Test-Mode": "true",
                },
            )
    except VideoGenerationError as exc:
        return _video_generation_error_response(exc)
    status, payload = await _video_generation_upstream(
        "POST", "/" + generation_id + "/" + action
    )
    if status < 200 or status >= 300:  # ruff: ignore[magic-value-comparison]
        return _video_generation_upstream_error(status, payload)
    if status == 204 or payload in ({}, None):  # ruff: ignore[magic-value-comparison]
        return Response(status_code=204, headers={"Cache-Control": "no-store"})
    try:
        job = normalize_video_job(payload)
    except VideoGenerationError as exc:
        return _video_generation_error_response(exc, status_code=502)
    return JSONResponse(job, headers={"Cache-Control": "no-store"})


@app.post("/v1/video/{generation_id}/cancel")
async def cancel_video_generation(generation_id: str) -> Response:
    return await _video_generation_action(generation_id, "cancel")


@app.post("/v1/video/{generation_id}/retry")
async def retry_video_generation(generation_id: str) -> Response:
    return await _video_generation_action(generation_id, "retry")


@app.post("/v1/video/{generation_id}/archive")
async def archive_video_generation(generation_id: str) -> Response:
    return await _video_generation_action(generation_id, "archive")


@app.post("/v1/video/{generation_id}/restore")
async def restore_video_generation(generation_id: str) -> Response:
    return await _video_generation_action(generation_id, "restore")


def _learn_publication_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2026-03-10",
        "User-Agent": "scikit-plots-ai-learn-publication",
    }
    if AI_LEARN_GITHUB_TOKEN:
        headers["Authorization"] = "Bearer " + AI_LEARN_GITHUB_TOKEN
    return headers


def _learn_publication_workflow_api_url(policy: LearnPublicationPolicy) -> str:
    return (
        f"https://api.github.com/repos/{policy.repository}"
        f"/actions/workflows/{policy.workflow}"
    )


def _learn_site(request: Request) -> tuple[str | None, LearnPublicationPolicy | None]:
    """
    Return the calling site and its publication policy.

    Parameters
    ----------
    request : Request
        The incoming request; only its ``Origin`` header is read.

    Returns
    -------
    tuple
        ``(site_id, policy)``: ``(None, None)`` when the origin matches no
        site profile, ``(site_id, None)`` when that site does not publish.

    Notes
    -----
    The Origin header selects a destination; it does not authenticate. A
    forged Origin can only pick among configured targets, and every target
    turns a request into a reviewed pull request.
    """
    profile = SITE_REGISTRY.profile_for_origin(request.headers.get("origin", ""))
    if profile is None:
        return None, None
    return profile.site_id, AI_LEARN_SITE_POLICIES.get(profile.site_id)


def _learn_publication_capability(
    site_id: str | None, policy: LearnPublicationPolicy | None
) -> dict[str, Any]:
    if policy is None:
        reason = "site-not-configured" if site_id is None else "site-publication-off"
        return unavailable_capability(site_id, reason)
    document = _learn_publication_capability_document(
        policy,
        credential_ready=bool(AI_LEARN_GITHUB_TOKEN),
    )
    refused = _REFUSALS.reason(("publication", policy.repository))
    if refused is not None and policy.mode == "github":
        document["ready"] = False
        document["reason"] = refused
    return document


def _note_publication_refusal(policy: LearnPublicationPolicy, status: int) -> str:
    """
    Remember that GitHub refused to start a site's workflow, and explain it.

    Parameters
    ----------
    policy : LearnPublicationPolicy
        The calling site's publication policy.
    status : int
        GitHub's HTTP status.

    Returns
    -------
    str
        A message for the reader that also says who can fix it. It names the
        repository (already public in ``GET /v1/learn``), never the key or the
        variable that holds it.

    Notes
    -----
    **Developer notes.** The log is for the owner. It names the variable whose
    key was sent, because one key may serve several repositories and the other
    variable may not exist. GitHub answers 401 to a key that it does not accept,
    mostly an expired one, which no permission can fix; 403 and 404 mean that
    the key may not do this there, or that the workflow is missing.
    """
    if status not in {401, 403, 404}:
        logger.warning(
            "AI proxy [LEARN_DISPATCH_FAILED]: repository=%s status=%d",
            policy.repository,
            status,
        )
        return f"GitHub could not start the publication workflow ({status})."
    _REFUSALS.note(("publication", policy.repository), "destination-refused")
    if status == 401:  # ruff: ignore[magic-value-comparison]
        logger.error(
            "AI proxy [LEARN_DISPATCH_REFUSED]: GitHub answered 401 for %s: it does "
            "not accept the key in %s. The key has expired, was revoked or is not "
            "complete; put a new one in that secret.",
            policy.repository,
            AI_LEARN_GITHUB_TOKEN_ENV,
        )
        return (
            "GitHub does not accept the site's publishing key for "
            f"{policy.repository} (GitHub answered 401). The site's owner can "
            "fix this; your draft is unchanged."
        )
    logger.error(
        "AI proxy [LEARN_DISPATCH_REFUSED]: GitHub answered %d for %s. "
        "The key in %s needs access to that repository with the "
        "permission Actions: read and write, and the workflow %s must exist "
        "on %s.",
        status,
        policy.repository,
        AI_LEARN_GITHUB_TOKEN_ENV,
        policy.workflow,
        policy.default_branch,
    )
    return (
        f"The site's publishing key is not allowed to start the workflow in "
        f"{policy.repository} (GitHub answered {status}). The site's owner can "
        "fix this; your draft is unchanged."
    )


@app.get("/v1/learn")
async def learn_publication_capability(request: Request) -> JSONResponse:
    """Return the calling site's public, non-secret publication capability."""
    return JSONResponse(
        _learn_publication_capability(*_learn_site(request)),
        # The answer depends on the caller's Origin: never cached.
        headers={"Cache-Control": "no-store"},
    )


async def _learn_publication_test_github(  # ruff: ignore[too-many-return-statements]
    policy: LearnPublicationPolicy,
) -> dict[str, Any]:
    """Exercise the site's workflow-dispatch permission without repository writes."""
    if policy.mode == "disabled":
        return {
            "ok": False,
            "state": "disabled",
            "message": "AI Learn publication is disabled on this proxy.",
        }
    if policy.mode == "stub":
        return {
            "ok": True,
            "state": "stub-ready",
            "message": (
                "Stub publication is ready. No GitHub call or repository write occurred."
            ),
        }
    if not AI_LEARN_GITHUB_TOKEN:
        return {
            "ok": False,
            "state": "credential-missing",
            "message": "GitHub publication credential is not configured.",
        }
    if _http_client is None:
        raise HTTPException(
            status_code=503,
            detail="Publication transport unavailable.",
        )
    payload = {
        "ref": policy.default_branch,
        "inputs": {"operation": "test"},
    }
    try:
        response = await _http_client.post(
            _learn_publication_workflow_api_url(policy) + "/dispatches",
            headers={
                **_learn_publication_headers(),
                "Content-Type": "application/json",
            },
            content=json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8"),
            timeout=_make_timeout(30.0),
        )
        content = await _read_upstream_limited(response, 64 * 1024)
    except httpx.TimeoutException:
        return {
            "ok": False,
            "state": "github-timeout",
            "message": "GitHub publication dry-run dispatch timed out.",
        }
    except (httpx.HTTPError, _UpstreamResponseTooLarge):
        return {
            "ok": False,
            "state": "github-unreachable",
            "message": "GitHub publication dry-run dispatch failed.",
        }
    if response.status_code not in {200, 204}:
        return {
            "ok": False,
            "state": "github-rejected",
            "status": int(response.status_code),
            "message": _note_publication_refusal(policy, response.status_code),
        }
    _REFUSALS.forget(("publication", policy.repository))
    doc: dict[str, Any] = {}
    if content:
        try:
            loaded = json.loads(content.decode("utf-8"))
            if isinstance(loaded, dict):
                doc = loaded
        except (UnicodeDecodeError, json.JSONDecodeError):
            doc = {}
    result: dict[str, Any] = {
        "ok": True,
        "state": "github-ready",
        "message": (
            "GitHub publication workflow dry-run was dispatched. No branch, commit, or pull request is created by test mode."
        ),
    }
    run_id = doc.get("workflow_run_id")
    html_url = doc.get("html_url")
    if isinstance(run_id, int) and run_id > 0:
        result["workflow_run_id"] = run_id
    if isinstance(html_url, str) and html_url.startswith(
        "https://github.com/" + policy.repository + "/actions/runs/"
    ):
        result["workflow_url"] = html_url
    return result


def _learn_publication_rate_identity(request: Request, *, scope: str) -> str:
    """Return a scope-limited, non-public abuse-gate identity.

    This value is not feedback metadata, is never included in request hashing,
    receipts, GitHub workflow inputs, branches, commits, pull requests, or
    canonical JSON. Local mode stores only a process-secret HMAC scoped to this
    abuse gate; stale entries are discarded with the limiter window. Shared
    Redis mode first derives a publication/scope-specific pseudonym from the
    deployment secret, then the generic Redis limiter HMACs that value again.
    """
    identity = _client_ip(request)
    # Domain-separate publication abuse identities from every other limiter
    # scope.  Local mode uses an ephemeral process-only secret; shared Redis
    # mode derives from the deployment's existing server-only rate-limit
    # secret so replicas agree without making the pseudonym cross-scope
    # linkable in Redis keys.  Redis then HMACs this scoped pseudonym again.
    secret = (
        _learn_publication_local_identity_secret
        if RATE_LIMIT_BACKEND == "local"
        else RATE_LIMIT_IDENTITY_SECRET.encode("utf-8")
    )
    message = f"ai-learn-publication:{scope}\0{identity}".encode(
        "utf-8", errors="replace"
    )
    return hmac.new(secret, message, hashlib.sha256).hexdigest()


def _page_feedback_rate_identity(request: Request, *, scope: str = "submit") -> str:
    """Return a domain-separated abuse identity that is never feedback data."""
    identity = _client_ip(request)
    secret = (
        _page_feedback_local_identity_secret
        if RATE_LIMIT_BACKEND == "local"
        else RATE_LIMIT_IDENTITY_SECRET.encode("utf-8")
    )
    message = f"page-feedback:v1:{scope}\0{identity}".encode(
        "utf-8",
        errors="replace",
    )
    return hmac.new(secret, message, hashlib.sha256).hexdigest()


async def _consume_page_feedback_rate(
    request: Request, *, request_hash: str
) -> tuple[bool, int]:
    """Preserve a bounded exact retry allowance after new-event admission.

    The durable event remains anonymous. This short-lived control-plane cache stores
    only the scoped HMAC abuse identity and canonical request commitment. It prevents
    a lost success response from making an idempotent retry consume another new-event
    quota slot. In shared-Redis deployments the new-event quota remains Redis-
    authoritative; the retry acceleration is intentionally process-local and cannot
    weaken that shared quota.
    """
    global _page_feedback_retry_last_prune  # ruff: ignore[global-statement]
    identity = _page_feedback_rate_identity(request)
    now = _time.monotonic()
    retry_key = (identity, request_hash)
    async with _page_feedback_retry_rl_lock:
        retry = _page_feedback_retry_rl.get(retry_key)
        if retry is not None and now - retry[1] >= _PAGE_FEEDBACK_RETRY_WINDOW_SECONDS:
            _page_feedback_retry_rl.pop(retry_key, None)
            retry = None
        should_prune = (
            now - _page_feedback_retry_last_prune
            >= _PAGE_FEEDBACK_RETRY_PRUNE_INTERVAL_SECONDS
            or len(_page_feedback_retry_rl) >= _PAGE_FEEDBACK_MAX_RETRY_KEYS
        )
        if should_prune:
            cutoff = now - _PAGE_FEEDBACK_RETRY_WINDOW_SECONDS
            stale = [
                key
                for key, (_count, started) in _page_feedback_retry_rl.items()
                if started <= cutoff
            ]
            for key in stale:
                _page_feedback_retry_rl.pop(key, None)
            _page_feedback_retry_last_prune = now
        if retry is None:
            retry = _page_feedback_retry_rl.get(retry_key)
        if retry is not None:
            retry_count, started = retry
            if retry_count >= _PAGE_FEEDBACK_SAME_REQUEST_RETRIES:
                return False, retry_count + 1
            _page_feedback_retry_rl[retry_key] = (retry_count + 1, started)
            return True, retry_count + 1

    allowed, count = await _consume_rate_limit(
        _page_feedback_rl,
        _page_feedback_rl_lock,
        identity,
        limit=PAGE_FEEDBACK_RATE_LIMIT_PER_HOUR,
        scope="page-feedback",
    )
    if not allowed:
        return False, count
    async with _page_feedback_retry_rl_lock:
        if retry_key not in _page_feedback_retry_rl:
            if len(_page_feedback_retry_rl) >= _PAGE_FEEDBACK_MAX_RETRY_KEYS:
                # Keep the authoritative quota decision, but omit retry acceleration
                # rather than growing attacker-controlled process memory.
                return True, count
            _page_feedback_retry_rl[retry_key] = (0, now)
    return True, count


def _learn_receipt_destination(policy: LearnPublicationPolicy) -> dict[str, Any]:
    """Return the destination fields every publication receipt carries."""
    return {
        "site_id": policy.site_id,
        "target": policy.target_id,
        "repository": policy.repository,
        "default_branch": policy.default_branch,
        "canonical_prefix": policy.canonical_prefix,
        "workflow": policy.workflow,
        "draft_pull_requests": policy.draft_pull_requests,
    }


@app.post("/v1/learn")
async def learn_publication_dispatch(  # ruff: ignore[too-many-branches]
    request: Request,
) -> JSONResponse:
    """Validate a reviewed draft handoff and optionally dispatch GitHub Actions.

    The browser never supplies repository identity, branch names, file paths,
    workflow names or GitHub credentials: the calling site's policy does
    (:func:`_learn_site`), and a site without one is refused before the body
    is read. Canonical JSON projection is repeated by the repository-local
    workflow after checkout of the configured branch.
    """
    site_id, policy = _learn_site(request)
    if policy is None:
        raise HTTPException(
            status_code=403,
            detail=(
                "AI Learn publication is not enabled for this site."
                if site_id is not None
                else "AI Learn publication needs a request from a configured site."
            ),
        )
    raw = await _read_limited_body(
        request,
        policy.max_request_bytes,
        "AI Learn publication",
    )
    try:
        parsed = parse_publication_request(raw, policy)
    except LearnPublicationCredentialError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LearnPublicationTransportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if parsed["action"] == "test":
        if policy.mode == "github":
            allowed, _count = await _consume_rate_limit(
                _learn_publication_rl,
                _learn_publication_rl_lock,
                _learn_publication_rate_identity(
                    request, scope="learn-publication-test"
                ),
                limit=AI_LEARN_PUBLICATION_RATE_LIMIT_PER_HOUR,
                scope="learn-publication-test",
            )
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded for AI Learn publication tests.",
                )
        result = await _learn_publication_test_github(policy)
        return JSONResponse(
            {
                "contract": PUBLICATION_RECEIPT_CONTRACT,
                "action": "test",
                **_learn_publication_capability(site_id, policy),
                **result,
            },
            headers={"Cache-Control": "no-store"},
        )

    if policy.mode == "disabled":
        raise HTTPException(status_code=503, detail="AI Learn publication is disabled.")

    allowed, _count = await _consume_rate_limit(
        _learn_publication_rl,
        _learn_publication_rl_lock,
        _learn_publication_rate_identity(request, scope="learn-publication"),
        limit=AI_LEARN_PUBLICATION_RATE_LIMIT_PER_HOUR,
        scope="learn-publication",
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for AI Learn publication requests.",
        )

    request_id = publication_request_id(parsed)
    if policy.mode == "stub":
        action_label = parsed["action"]
        return JSONResponse(
            {
                "contract": PUBLICATION_RECEIPT_CONTRACT,
                "action": action_label,
                "mode": "stub",
                "state": "simulated",
                "request_id": request_id,
                **_learn_receipt_destination(policy),
                "message": (
                    "Reviewed feedback request validated in stub mode. No GitHub write occurred."
                    if action_label == "feedback"
                    else "Reviewed publication request validated in stub mode. No GitHub write occurred."
                ),
            },
            headers={
                "Cache-Control": "no-store",
                "X-AI-Learn-Publication-Test-Mode": "true",
            },
        )

    if not AI_LEARN_GITHUB_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="GitHub publication credential is not configured.",
        )
    if _http_client is None:
        raise HTTPException(
            status_code=503,
            detail="Publication transport unavailable.",
        )

    try:
        request_id, dispatch = workflow_dispatch_body(policy, parsed)
    except LearnPublicationTransportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    url = _learn_publication_workflow_api_url(policy) + "/dispatches"
    try:
        response = await _http_client.post(
            url,
            headers={
                **_learn_publication_headers(),
                "Content-Type": "application/json",
            },
            content=json.dumps(
                dispatch, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8"),
            timeout=_make_timeout(30.0),
        )
        content = await _read_upstream_limited(response, 64 * 1024)
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="GitHub workflow dispatch timed out.",
        ) from exc
    except (httpx.HTTPError, _UpstreamResponseTooLarge) as exc:
        raise HTTPException(
            status_code=502,
            detail="GitHub workflow dispatch failed.",
        ) from exc
    if response.status_code not in {200, 204}:
        raise HTTPException(
            status_code=502,
            detail=_note_publication_refusal(policy, response.status_code),
        )
    _REFUSALS.forget(("publication", policy.repository))
    doc: dict[str, Any] = {}
    if content:
        try:
            loaded = json.loads(content.decode("utf-8"))
            if isinstance(loaded, dict):
                doc = loaded
        except (UnicodeDecodeError, json.JSONDecodeError):
            doc = {}
    receipt: dict[str, Any] = {
        "contract": PUBLICATION_RECEIPT_CONTRACT,
        "action": parsed["action"],
        "mode": "github",
        "state": "queued",
        "request_id": request_id,
        **_learn_receipt_destination(policy),
        "message": (
            "Reviewed feedback request queued for repository validation and pull-request creation."
            if parsed["action"] == "feedback"
            else "Reviewed publication request queued for repository validation and pull-request creation."
        ),
    }
    run_id = doc.get("workflow_run_id")
    html_url = doc.get("html_url")
    if isinstance(run_id, int) and run_id > 0:
        receipt["workflow_run_id"] = run_id
    if isinstance(html_url, str) and html_url.startswith(
        "https://github.com/" + policy.repository + "/actions/runs/"
    ):
        receipt["workflow_url"] = html_url
    return JSONResponse(receipt, headers={"Cache-Control": "no-store"})


@app.get("/v1/resource-capabilities")
async def resource_capabilities(request: Request) -> Response:
    """Return bounded, credential-free resource capability data for one model.

    The endpoint avoids making ``/health`` scale linearly with arbitrarily large
    ALLOWED_MODELS deployments.  It exposes only route names and adapter identity;
    no provider token, provider file id, upstream URL, or credential state is
    included.
    """
    requested = str(request.query_params.get("model", "")).strip()
    endpoints, model = _route_of(request.headers, requested)
    if not _resource_model_allowed(model, endpoints):
        return JSONResponse(
            status_code=404,
            content={"code": "RESOURCE_MODEL_NOT_AVAILABLE"},
            headers={"Cache-Control": "no-store"},
        )
    return JSONResponse(
        content={
            "model": requested,
            "capability": _resource_capability_doc(model, endpoints),
        },
        headers={"Cache-Control": "no-store"},
    )


def _with_model(body: bytes, model: str) -> bytes:
    """Return a validated JSON request with another model id."""
    return json.dumps(
        {**json.loads(body), "model": model}, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


@app.post("/v1/chat/completions")
async def chat_completions(  # ruff: ignore[undocumented-param]
    request: Request,
) -> Response:
    """
    Primary proxy endpoint using the ``scikitplot-chat-v1`` client contract.

    Parameters
    ----------
    body : bytes
        ``scikitplot-chat-v1`` request body, pre-validated for size by :func:`_validated_body`.

    Returns
    -------
    fastapi.Response
        Upstream response.  SSE streaming preserved when ``"stream": true``.

    Notes
    -----
    **User note** — Set ``endpoint`` in ``conf.py`` to::

        "https://scikit-plots-ai.hf.space/v1/chat/completions"

    **User note** — Model routing:

    * ``scikit-plots/Qwen2.5-Coder-7B-Instruct`` → ai-model Space (Path 2,
      CPU inference, up to 5 minutes per response).
    * ``openai/gpt-oss-20b``, ``Qwen/Qwen2.5-Coder-7B-Instruct`` →
      HF Serverless Inference API (Path 3, GPU, typically 30-90 s).
    """
    client_ip = _client_ip(request)
    allowed, _count = await _consume_rate_limit(
        _chat_rl,
        _chat_rl_lock,
        client_ip,
        limit=CHAT_RATE_LIMIT_PER_HOUR,
        scope="chat",
    )
    if not allowed:
        logger.warning(
            json.dumps({"event": "chat.ratelimit", "ip": _mask_ip(client_ip)})
        )
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for chat requests.",
            headers={"Retry-After": "3600"},
        )
    uploads: tuple[ResourceUpload, ...] = ()
    try:
        own = _own_endpoint(request)
        body, chat_req, uploads, wire_stats = await _chat_request_transport(
            request, own=own
        )
        summaries = resource_summary(row.verified for row in uploads)
        stubbed = await _stub_intercept(
            body, request.headers, resources=summaries, wire_stats=wire_stats
        )
        if stubbed is not None:
            return stubbed
        if own is not None:
            endpoints, model = (own,), chat_req.model
        else:
            await _admit_paid_request(request, operation="chat")
            endpoints, model = _route_of(request.headers, chat_req.model)
        if model != chat_req.model:
            # The provider, and a proxy behind this one, know the plain id only.
            chat_req = replace(chat_req, model=model)
            body = _with_model(body, model)
        upstream_body = encode_upstream_payload(
            chat_req,
            reasoning_enabled=REASONING_ENABLED,
            effort_param=REASONING_EFFORT_PARAM if REASONING_ENABLED else "",
            thinking_param=REASONING_THINKING_PARAM if REASONING_ENABLED else "",
            thinking_mode=REASONING_THINKING_MODE,
            budget_min=REASONING_BUDGET_MIN,
            budget_max=REASONING_BUDGET_MAX,
        )

        if own is not None:
            upstream_body = own_payload(upstream_body, own)

        async def send(endpoint: ModelEndpoint) -> Response:
            if uploads or _executor_state(endpoint) == "enabled":
                return await _execute_resource_chat(
                    chat_req=chat_req, uploads=uploads, endpoint=endpoint
                )
            return await _forward(
                upstream_body, endpoint=endpoint, structured_body=body
            )

        return await _ask(
            endpoints,
            model,
            send,
            # Files belong to the first provider's rules; they are not resent.
            fallback=_model_policy(request.headers).fallback and not uploads,
        )
    except ResourceTransportError as exc:
        return _resource_transport_error_response(exc)
    except ChatContractError as exc:
        return _chat_contract_error_response(exc)
    finally:
        await _close_resource_uploads(uploads)


def _own_endpoint(request: Request) -> ModelEndpoint | None:
    """Return the endpoint of the reader's own key, or None without one."""
    try:
        own = own_endpoint(request.headers, timeout_s=_proxy_timeout_secs)
    except OwnKeyError as exc:
        raise HTTPException(
            status_code=400, detail=str(exc), headers={"Cache-Control": "no-store"}
        ) from None
    if own is None:
        return None
    if not OWN_KEY_ENABLED:
        raise HTTPException(
            status_code=403,
            detail="This proxy does not take keys of readers.",
            headers={"Cache-Control": "no-store"},
        )
    _require_browser_origin(request, operation="own-key")
    return own


def _own_key_caller(request: Request, allowed: bool) -> ModelEndpoint:
    """Return whom a counted request with an own key is for."""
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for requests with an own key.",
            headers={"Retry-After": "3600"},
        )
    own = _own_endpoint(request)
    if own is None:
        raise HTTPException(status_code=400, detail="No provider and key were sent.")
    return own


async def _own_key_request(request: Request) -> ModelEndpoint:
    """Count a request with an own key as a question."""
    allowed, _count = await _consume_rate_limit(
        _chat_rl,
        _chat_rl_lock,
        _client_ip(request),
        limit=CHAT_RATE_LIMIT_PER_HOUR,
        scope="chat",
    )
    return _own_key_caller(request, allowed)


async def _own_key_job_request(request: Request) -> ModelEndpoint:
    """Count a look at a job, which is no question."""
    allowed, _count = await _consume_rate_limit(
        _own_key_job_rl,
        _own_key_job_rl_lock,
        _client_ip(request),
        limit=OWN_KEY_JOB_CHECKS_PER_HOUR,
        scope="own-key-job",
    )
    return _own_key_caller(request, allowed)


def _own_key_answer(status: int, content: dict[str, Any]) -> JSONResponse:
    """Answer without a trace in a cache."""
    return JSONResponse(
        status_code=status, content=content, headers={"Cache-Control": "no-store"}
    )


def _own_key_refused(status: int, refusal: Refusal) -> JSONResponse:
    """Answer with a refusal in the reader's terms."""
    return _own_key_answer(status, {"code": refusal.code, "message": refusal.message})


def _own_key_unreadable(exc: Exception) -> JSONResponse:
    """Answer for something a provider sent that is not what was asked for."""
    if isinstance(exc, httpx.TimeoutException):
        return _own_key_refused(504, Refusal("OWN_KEY_MEDIA_TIMEOUT"))
    # The type only: a message may quote the request.
    logger.warning("AI proxy: a file for an own key failed (%s).", type(exc).__name__)
    return _own_key_refused(502, Refusal("OWN_KEY_MEDIA_UNREADABLE"))


_OWN_KEY_UNREADABLE = (
    httpx.HTTPError,
    _UpstreamResponseTooLarge,
    ValueError,
    TypeError,
)


async def _own_key_ask(
    request: Request, maker: MediaMaker, max_answer_bytes: int
) -> tuple[ModelEndpoint, bytes] | JSONResponse:
    """
    Send a reader's wish to the provider.

    Parameters
    ----------
    request : fastapi.Request
        The provider and the key in its headers, the wish in its JSON body.
    maker : MediaMaker
        What is made.
    max_answer_bytes : int
        Largest answer that is read.

    Returns
    -------
    tuple of (ModelEndpoint, bytes) or JSONResponse
        The provider and its answer, or a refusal.

    Notes
    -----
    **Developer note** -- A failed request is never repeated here: the provider
    may have made, and billed, the file all the same.
    """
    own = await _own_key_request(request)
    try:
        asked = maker.parse(
            await _read_limited_body(request, maker.max_request_bytes, "Request")
        )
        url, headers, body = maker.request(own, asked)
    except OwnKeyMediaError as exc:
        return _own_key_answer(
            400, {"code": "OWN_KEY_MEDIA_REQUEST", "message": str(exc)}
        )
    try:
        async with _http_client.stream(
            "POST",
            url,
            headers=headers,
            json=body,
            timeout=_make_timeout(OWN_KEY_MEDIA_TIMEOUT_SECONDS),
            follow_redirects=False,
        ) as upstream:
            if upstream.status_code not in {200, 201, 202}:
                return _own_key_refused(
                    502, await _note_refusal(upstream, own, asked.model, media_refusal)
                )
            return own, await _read_upstream_limited(upstream, max_answer_bytes)
    except _OWN_KEY_UNREADABLE as exc:
        return _own_key_unreadable(exc)


async def _own_key_file(own: ModelEndpoint, maker: MediaMaker, raw: bytes) -> Response:
    """Answer with the file in *raw*, or say that there is none."""
    try:
        made = await asyncio.to_thread(maker.file, own.provider, raw)
    except (ValueError, TypeError) as exc:
        return _own_key_unreadable(exc)
    if made is None:
        return _own_key_refused(422, Refusal("OWN_KEY_NO_MEDIA"))
    data, kind = made
    return Response(
        data,
        media_type=kind,
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


async def _own_key_media(request: Request, maker: MediaMaker) -> Response:
    """Make one file on the reader's account and answer with it."""
    got = await _own_key_ask(request, maker, MAX_ANSWER_BYTES)
    return (
        got
        if isinstance(got, JSONResponse)
        else await _own_key_file(got[0], maker, got[1])
    )


@app.post("/v1/own-key/image")
async def own_key_image(request: Request) -> Response:
    """
    Make or change one image: ``model``, ``prompt`` and optionally ``image``.

    Parameters
    ----------
    request : fastapi.Request
        See :func:`_own_key_media`.

    Returns
    -------
    Response
        PNG, JPEG or WebP, or a refusal.
    """
    return await _own_key_media(request, IMAGES)


@app.post("/v1/own-key/speech")
async def own_key_speech(request: Request) -> Response:
    """
    Speak one text: ``model``, ``text`` and optionally ``voice``.

    Parameters
    ----------
    request : fastapi.Request
        See :func:`_own_key_media`.

    Returns
    -------
    Response
        WAV or MP3, or a refusal.
    """
    return await _own_key_media(request, SPEECH)


@app.post("/v1/own-key/video")
async def own_key_video(request: Request) -> JSONResponse:
    """
    Start one video: ``model``, ``prompt`` and optionally ``image``.

    Parameters
    ----------
    request : fastapi.Request
        See :func:`_own_key_ask`.

    Returns
    -------
    JSONResponse
        202 with ``{"job": name}``, or a refusal.
    """
    got = await _own_key_ask(request, VIDEOS, MAX_REFUSAL_BODY_BYTES * 16)
    if isinstance(got, JSONResponse):
        return got
    try:
        return _own_key_answer(202, {"job": job_name(got[1])})
    except ValueError as exc:
        return _own_key_unreadable(exc)


async def _own_key_job(
    request: Request, job: str
) -> tuple[ModelEndpoint, JobInterface, str, dict[str, str]]:
    """Return whose job this is, how it is asked for, its address and the key."""
    own = await _own_key_job_request(request)
    interface = VIDEOS.providers.get(own.provider)
    if not isinstance(interface, JobInterface) or not JOB_ID.fullmatch(job):
        raise HTTPException(status_code=404, detail="There is no such job.")
    headers = (
        {"x-goog-api-key": own.token}
        if own.provider == "gemini"
        else {"Authorization": f"Bearer {own.token}"}
    )
    return own, interface, f"{interface.url}/{job}", headers


async def _own_key_job_read(
    own: ModelEndpoint, url: str, headers: dict[str, str]
) -> bytes | JSONResponse:
    """
    Read one address of a job.

    Notes
    -----
    **Developer note** -- A provider may send on to its storage. That is followed
    once, and without the key.
    """
    for _hop in range(2):
        async with _http_client.stream(
            "GET",
            url,
            headers=headers,
            timeout=_make_timeout(OWN_KEY_MEDIA_TIMEOUT_SECONDS),
            follow_redirects=False,
        ) as upstream:
            if upstream.status_code == 200:  # ruff: ignore[magic-value-comparison]
                return await _read_upstream_limited(upstream, MAX_VIDEO_ANSWER_BYTES)
            target = (
                storage_url(upstream.headers.get("location"))
                if upstream.is_redirect and headers
                else None
            )
            if target is None:
                if upstream.status_code in {404, 410}:
                    return _own_key_refused(410, Refusal("OWN_KEY_JOB_GONE"))
                return _own_key_refused(
                    502, await _note_refusal(upstream, own, "", media_refusal)
                )
            url, headers = target, {}
    raise ValueError("sent on twice")


@app.get("/v1/own-key/video/{job}")
async def own_key_video_get(request: Request, job: str) -> Response:
    """
    Fetch a video, or learn that it is not done.

    Parameters
    ----------
    request : fastapi.Request
        The provider and the key in its headers.
    job : str
        From :func:`own_key_video`.

    Returns
    -------
    Response
        202 while it is made, then MP4 or WebM, or a refusal. A video can be
        fetched again as long as the provider has it.
    """
    own, interface, url, headers = await _own_key_job(request, job)
    async with _OWN_KEY_JOB_READS:
        try:
            raw = await _own_key_job_read(own, url, headers)
            if isinstance(raw, JSONResponse):
                return raw
            state = await asyncio.to_thread(job_state, raw)
            if state == "running":
                return _own_key_answer(202, {"state": state})
            if state == "failed":
                return _own_key_refused(422, Refusal("OWN_KEY_NO_MEDIA"))
            if interface.content_path:
                raw = await _own_key_job_read(
                    own, url + interface.content_path, headers
                )
                if isinstance(raw, JSONResponse):
                    return raw
        except _OWN_KEY_UNREADABLE as exc:
            return _own_key_unreadable(exc)
        return await _own_key_file(own, VIDEOS, raw)


@app.delete("/v1/own-key/video/{job}")
async def own_key_video_delete(request: Request, job: str) -> JSONResponse:
    """
    Stop a job and have the provider delete what it keeps of it.

    Parameters
    ----------
    request : fastapi.Request
        The provider and the key in its headers.
    job : str
        From :func:`own_key_video`.

    Returns
    -------
    JSONResponse
        ``{"removed": ...}``: False where the provider cannot do that, or did
        not.
    """
    _own, interface, url, headers = await _own_key_job(request, job)
    removed = False
    if interface.removable:
        try:
            # A job that is done cannot be stopped; that is no failure.
            for method, address in (("POST", f"{url}/cancel"), ("DELETE", url)):
                answer = await _http_client.request(
                    method,
                    address,
                    headers=headers,
                    timeout=_make_timeout(30.0),
                    follow_redirects=False,
                )
                removed = answer.status_code in {200, 202, 204, 404}
        except httpx.HTTPError as exc:
            logger.warning("AI proxy: a job was not removed (%s).", type(exc).__name__)
            removed = False
    return _own_key_answer(200, {"removed": removed})


@app.get("/v1/own-key/models")
async def own_key_models(request: Request) -> JSONResponse:
    """
    List the models that the reader's own key may use.

    Parameters
    ----------
    request : fastapi.Request
        With the provider and the key in its headers, never in the address:
        addresses are logged. ``?answers=image``, ``speech`` or ``video`` asks
        for models that make those.

    Returns
    -------
    JSONResponse
        ``{"provider": ..., "models": [...]}``, or the provider's refusal. For
        speech also ``voices``: names by model, ``*`` for every model.
    """
    own = await _own_key_request(request)
    url, headers, params = models_request(own)
    maker = OWN_KEY_MEDIA.get(request.query_params.get("answers", ""))
    if maker is not None:
        url = maker.models_url(own.provider) or url
    answer = _own_key_answer

    try:
        async with _http_client.stream(
            "GET",
            url,
            headers=headers,
            params=params,
            timeout=_make_timeout(30.0),
            follow_redirects=False,
        ) as upstream:
            if upstream.status_code != 200:  # ruff: ignore[magic-value-comparison]
                refusal = await _note_refusal(upstream, own, "")
                return answer(502, {"code": refusal.code, "message": refusal.message})
            offered = json.loads(await _read_upstream_limited(upstream))
            found = {"models": (maker.models if maker else own_models)(offered)}
            if maker is not None and maker.voices is not None:
                found["voices"] = maker.voices(own.provider, offered)
    except (httpx.HTTPError, _UpstreamResponseTooLarge, ValueError, TypeError) as exc:
        # The type only: a message may quote the request.
        logger.warning(
            "AI proxy: model list for an own key failed (%s).", type(exc).__name__
        )
        return answer(
            502,
            {
                "code": "OWN_KEY_LIST_FAILED",
                "message": (
                    "The provider's model list could not be read. Type the model's name."
                ),
            },
        )
    return answer(200, {"provider": own.provider, **found})


def _contribution_ledger_http_error(  # ruff: ignore[too-many-return-statements]
    exc: ContributionLedgerError,
) -> HTTPException:
    """Map private ledger state codes to bounded public lifecycle semantics."""
    code = exc.code
    if code == "NOT_FOUND":
        return HTTPException(status_code=404, detail="Contribution receipt not found.")
    if code == "EXPIRED":
        return HTTPException(status_code=410, detail="Pending contribution expired.")
    if code in {"PROMOTION_IN_PROGRESS", "WITHDRAWAL_IN_PROGRESS", "BUSY"}:
        return HTTPException(
            status_code=409,
            detail="Contribution lifecycle operation already in progress.",
        )
    if code in {"RECONCILIATION_REQUIRED", "STALE_CLAIM"}:
        return HTTPException(
            status_code=409,
            detail="Contribution lifecycle outcome requires reconciliation.",
        )
    if code in {"PENDING_CAPACITY", "PENDING_BYTE_CAPACITY", "RECEIPT_CAPACITY"}:
        return HTTPException(
            status_code=507, detail="Contribution lifecycle capacity reached."
        )
    if code in {"NOT_PENDING", "NOT_ELIGIBLE", "PROMOTION_STATE", "WITHDRAWAL_STATE"}:
        return HTTPException(
            status_code=409,
            detail="Contribution is not in the required lifecycle state.",
        )
    return HTTPException(
        status_code=503, detail="Contribution lifecycle control plane unavailable."
    )


def _storage_receipt_metadata(receipt: Any) -> dict[str, Any]:
    """Return only non-secret provider control metadata for the receipt ledger."""
    return {
        "recordId": str(getattr(receipt, "record_id", "") or ""),
        "primary": getattr(receipt, "primary", None),
        "mirrors": dict(getattr(receipt, "mirrors", {}) or {}),
        "paths": dict(getattr(receipt, "paths", {}) or {}),
    }


def _contribution_review_reference(
    entry: dict[str, Any], review: Any | None = None
) -> dict[str, Any]:
    """Return non-secret review locator metadata safe for participant support.

    This intentionally excludes provider URLs, repository tokens, management
    capabilities, and raw contribution content.  The reference is useful when
    a participant no longer has a working management capability and needs a
    maintainer to locate the native PR/MR or its stable review file.
    """
    storage = entry.get("storage") if isinstance(entry.get("storage"), dict) else {}
    raw_review = (
        storage.get("review") if isinstance(storage.get("review"), dict) else {}
    )
    paths = storage.get("paths") if isinstance(storage.get("paths"), dict) else {}

    provider = str(getattr(review, "provider", "") or raw_review.get("provider") or "")[
        :32
    ]
    review_id = str(
        getattr(review, "review_id", "") or raw_review.get("reviewId") or ""
    )[:32]
    path = str(getattr(review, "path", "") or "")
    if not path:
        target_id = str(raw_review.get("targetId") or "")
        if target_id and target_id in paths:
            path = str(paths.get(target_id) or "")
        elif len(paths) == 1:
            path = str(next(iter(paths.values())) or "")
    # Storage paths are validated before entering the ledger.  Re-bound here so
    # malformed legacy metadata cannot turn a support reference into log/markup
    # injection material.
    path = path.replace("\\", "/").replace("\r", "").replace("\n", "")[:512]
    if not path or path.startswith("/") or ".." in path.split("/"):
        path = ""

    out: dict[str, Any] = {}
    if provider:
        out["reviewProvider"] = provider
    if review_id and review_id.isdigit():
        out["reviewId"] = review_id
    if path:
        out["reviewPath"] = path
    return out


def _contribution_status_payload(entry: dict[str, Any]) -> dict[str, Any]:
    state = str(entry.get("state") or "unknown")
    return {
        "status": state,
        "trainingEligible": state == "eligible",
        "trainingWithdrawn": state == "withdrawn",
        "lifecycleUncertain": state in {"promotion_uncertain", "withdrawal_uncertain"},
        "reconciliationRequired": (
            state in {"promotion_uncertain", "withdrawal_uncertain"}
        ),
        "pendingPhysicalDeleteAvailable": state == "quarantined",
        # Even a mutable-store deletion is not represented as forensic/global
        # physical erasure: database pages/WAL, filesystem snapshots, backups,
        # or provider history may exist.  What we can prove is removal of the
        # active pending payload from this lifecycle ledger.
        "contentRemovedFromActiveLedger": (
            state in {"deleted", "expired", "eligible", "withdrawn"}
            or (
                state in {"withdrawing", "withdrawal_uncertain"}
                and not bool(entry.get("records"))
            )
        ),
        "physicalErasureGuaranteed": False,
        "physicalErasureScope": "not-guaranteed",
        "reviewRevision": max(
            1, int((entry.get("operation") or {}).get("reviewRevision") or 1)
        ),
        "expiresAt": (
            int(float(entry.get("expiresAt") or 0) * 1000)
            if entry.get("expiresAt")
            else None
        ),
        "promotedAt": (
            int(float(entry.get("promotedAt") or 0) * 1000)
            if entry.get("promotedAt")
            else None
        ),
        "withdrawnAt": (
            int(float(entry.get("withdrawnAt") or 0) * 1000)
            if entry.get("withdrawnAt")
            else None
        ),
    }


async def _persist_contribution_withdrawal(
    dedup_keys: list[str],
    *,
    commit_message: str,
    server_ts_ms: int | None = None,
    path_timestamp: float | None = None,
):
    """Persist privacy-minimal withdrawal tombstones to authoritative storage.

    A caller may supply receipt-stable time values so crash/retry replays produce
    byte-identical tombstones at the same provider path instead of accumulating
    multiple logical withdrawal files.
    """
    server_ts_ms = int(
        server_ts_ms if server_ts_ms is not None else _time.time() * 1000
    )
    rows = [
        normalize_contribution_withdrawal_record(key, server_ts_ms=server_ts_ms)
        for key in dedup_keys
        if isinstance(key, str) and key
    ]
    if not rows:
        raise StorageWriteError("WITHDRAWAL_KEYS")
    content = ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows)).encode(
        "utf-8"
    )
    return await _persist_storage_record(
        kind="contributions",
        content=content,
        commit_message=commit_message,
        path_timestamp=path_timestamp,
    )


def _provider_review_enabled() -> bool:
    return CONTRIBUTION_REVIEW_MODE == "provider-pr"


def _provider_review_content(entry: dict[str, Any]) -> bytes:
    """Render the exact future-main bytes for a quarantined contribution."""
    reviewed: list[dict[str, Any]] = []
    for row in entry.get("records", []):
        if not isinstance(row, dict):
            continue
        promoted = dict(row)
        promoted["trainingStatus"] = "eligible"
        reviewed.append(promoted)
    if not reviewed:
        raise StorageWriteError("EMPTY_REVIEW")
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in reviewed)).encode(
        "utf-8"
    )


#: One request at a time for each contribution. Without it a text could be
#: opened for review while a newer one is being stored.
_CONTRIBUTION_LOCKS: weakref.WeakValueDictionary[str, asyncio.Lock] = (
    weakref.WeakValueDictionary()
)


def _contribution_lock(receipt_id: str) -> asyncio.Lock:
    """Return the lock of one contribution. It is gone when nobody holds it."""
    return _CONTRIBUTION_LOCKS.setdefault(receipt_id.lower(), asyncio.Lock())


def _review_path_timestamp(entry: dict[str, Any]) -> float:
    """
    Return the time that dates the file of a contribution in its review.

    Notes
    -----
    **Developer note** -- The path holds the day. The time at which the browser
    made the identity is the same for every request of it, also after a restart
    has lost the receipt, so a text that is sent again replaces its own file.
    """
    operation = entry.get("operation")
    made_at = operation.get("createdAt") if isinstance(operation, dict) else None
    return float(made_at or entry.get("receivedAt") or _time.time())


def _unconfirmed(entry: dict[str, Any]) -> str:
    """Return what was begun at the review and not confirmed: see :func:`_begin`."""
    storage = entry.get("storage")
    return str(storage.get("unconfirmed") or "") if isinstance(storage, dict) else ""


async def _keep_storage(entry: dict[str, Any], storage: dict[str, Any]) -> None:
    """Keep in the ledger what is known about the review of a pending receipt."""
    try:
        kept = await _CONTRIBUTION_LEDGER.set_pending_storage(
            str(entry.get("receiptId") or ""), storage=storage
        )
    except ContributionLedgerError as exc:
        raise StorageWriteError("REVIEW_BIND_LEDGER", transient=True) from exc
    entry["storage"] = kept.get("storage") or storage


async def _begin(entry: dict[str, Any], what: str) -> None:
    """
    Remember that a ``"change"`` or a ``"withdrawal"`` begins at the review.

    Notes
    -----
    **Developer note** -- This is written before the provider is asked, because its
    answer may never come. Until the end is confirmed the ledger cannot tell which
    text the review holds, or whether the branch is gone. A new text that is stored,
    or the end of the receipt, clears it.
    """
    await _keep_storage(entry, {**(entry.get("storage") or {}), "unconfirmed": what})


async def _bind_provider_review(entry: dict[str, Any], review: Any) -> None:
    """Remember in the ledger which review belongs to a pending receipt."""
    if str(entry.get("state") or "") != "quarantined":
        return
    storage, what = review.storage_metadata(), _unconfirmed(entry)
    await _keep_storage(entry, {**storage, "unconfirmed": what} if what else storage)


async def _find_provider_review(entry: dict[str, Any]) -> Any | None:
    """
    Look for the native review of a receipt. This never opens one.

    Parameters
    ----------
    entry : dict
        Entry of the contribution ledger; a review that was found is bound to it.

    Returns
    -------
    ReviewReceipt or None
        ``None`` when the receipt has no review yet.

    Raises
    ------
    StorageWriteError
        When the provider does not answer, or a review that was there is gone.
    """
    if not _provider_review_enabled():
        return None
    if _STORAGE.primary is None:
        raise StorageWriteError("NO_PRIMARY_TARGET")
    hint = entry.get("storage") if isinstance(entry.get("storage"), dict) else {}
    known = isinstance(hint.get("review"), dict)
    review = await _STORAGE.get_contribution_review(
        str(entry.get("receiptId") or ""),
        review_hint=hint,
        path_timestamp=_review_path_timestamp(entry),
    )
    if review is None and known:
        raise StorageWriteError("REVIEW_NOT_FOUND")
    if review is not None and not known:
        await _bind_provider_review(entry, review)
    return review


async def _ensure_provider_review(entry: dict[str, Any]):
    """
    Return the native review of a receipt, and open it when there is none.

    Notes
    -----
    **Developer note** -- Opening makes the text of ``entry`` public. Only a
    request that brought this very text may do it, or the owner who promotes it.
    Whoever only looks, checks or withdraws asks :func:`_find_provider_review`.
    """
    if not _provider_review_enabled():
        return None
    if isinstance(entry.get("storage"), dict) and isinstance(
        entry["storage"].get("review"), dict
    ):
        return await _find_provider_review(entry)
    if _STORAGE.primary is None:
        raise StorageWriteError("NO_PRIMARY_TARGET")
    review = await _STORAGE.open_contribution_review(
        receipt_id=str(entry.get("receiptId") or ""),
        content=_provider_review_content(entry),
        commit_message=(
            "Automated dataset contribution review. "
            "Merge to make this record training-eligible; close/decline to reject it."
        ),
        path_timestamp=_review_path_timestamp(entry),
    )
    await _bind_provider_review(entry, review)
    return review


async def _open_provider_review(entry: dict[str, Any], detail: str) -> Any | None:
    """
    Answer a request that brought the text of *entry* with its review.

    Raises
    ------
    fastapi.HTTPException
        409 when the review has ended, else 503 with *detail*. The text stays in
        quarantine, so sending it again tries once more.
    """
    try:
        return await _ensure_provider_review(entry)
    except StorageWriteError as exc:
        logger.error(
            json.dumps({"event": "contribute.review_open_fail", "code": exc.code})
        )
        if exc.code in {"REVIEW_CLOSED", "REVIEW_MERGED"}:
            raise HTTPException(
                status_code=409,
                detail="The existing repository review is no longer open for updates.",
            ) from exc
        raise HTTPException(status_code=503, detail=detail) from exc


async def _sync_provider_review_merge(
    entry: dict[str, Any],
) -> tuple[dict[str, Any], Any | None]:
    """Observe manual provider-UI merges and ratchet the local lifecycle forward."""
    if not _provider_review_enabled() or str(entry.get("state") or "") != "quarantined":
        return entry, None
    review = await _find_provider_review(entry)
    if review is None or review.status != "merged":
        return entry, review
    try:
        claimed = await _CONTRIBUTION_LEDGER.begin_promotion(
            str(entry.get("receiptId") or "")
        )
        claim = str(claimed.get("operationClaim") or "") or None
        storage = review.storage_metadata()
        if _unconfirmed(entry) == "withdrawal":
            # The merge came first, and the reader still wants it withdrawn.
            storage["unconfirmed"] = "withdrawal"
        promoted = await _CONTRIBUTION_LEDGER.mark_promoted(
            str(entry.get("receiptId") or ""), storage=storage, claim_token=claim
        )
        logger.info(
            json.dumps(
                {"event": "contribute.review_merged", "provider": review.provider}
            )
        )
        return promoted, review
    except ContributionLedgerError as exc:
        # Another replica/request may have observed the same merge first. Re-read
        # rather than interpreting an already-ratcheted state as a merge failure.
        current = await _CONTRIBUTION_LEDGER.get(str(entry.get("receiptId") or ""))
        if current is not None and str(current.get("state") or "") == "eligible":
            return current, review
        raise _contribution_ledger_http_error(exc) from exc


def _validate_feedback_lineage_fields(  # ruff: ignore[too-many-branches]
    container: dict[str, Any],
    *,
    label: str,
) -> None:
    """Validate the current schema-v5 feedback ancestry contract.

    A lineage-bearing record is self-contained: current writers must provide
    the stable root ``feedbackChainId``, immediate ``prevFeedbackId``, ordered
    ``prevFeedbackIds`` ancestry vector, and matching ``editCount``. Retired
    scalar-only/alias forms are rejected rather than silently upgraded.
    """
    if "sessionId" in container or "prevSessionId" in container:
        raise HTTPException(
            status_code=422,
            detail=f"{label} uses retired feedback lineage aliases; use feedbackId/prevFeedbackId.",
        )

    feedback_id = container.get("feedbackId")
    chain_id = container.get("feedbackChainId")
    prev_id = container.get("prevFeedbackId")
    prev_ids = container.get("prevFeedbackIds")
    edit_count = container.get("editCount", 0)

    for field, value in (
        ("feedbackId", feedback_id),
        ("feedbackChainId", chain_id),
        ("prevFeedbackId", prev_id),
    ):
        if value is not None and (
            not isinstance(value, str) or not value or _is_above_thr(value, 256)
        ):
            raise HTTPException(status_code=422, detail=f"{label}.{field} is invalid.")
    if (
        not isinstance(edit_count, int)
        or isinstance(edit_count, bool)
        or edit_count < 0
        or edit_count > MAX_FEEDBACK_LINEAGE_IDS
    ):
        raise HTTPException(status_code=422, detail=f"{label}.editCount is invalid.")

    # A record with no rating lineage at all is valid for contribution content
    # whose Ratings & feedback option is disabled. Once feedbackId is present,
    # the complete current lineage shape is mandatory.
    if feedback_id is None:
        if (
            chain_id is not None
            or prev_id is not None
            or prev_ids not in (None, [])
            or edit_count != 0
        ):
            raise HTTPException(
                status_code=422,
                detail=f"{label} has lineage metadata without feedbackId.",
            )
        return

    if not isinstance(prev_ids, list) or len(prev_ids) > MAX_FEEDBACK_LINEAGE_IDS:
        raise HTTPException(
            status_code=422,
            detail=f"{label}.prevFeedbackIds is required and must be a bounded list.",
        )
    if chain_id is None:
        raise HTTPException(
            status_code=422,
            detail=f"{label}.feedbackChainId is required when feedbackId is present.",
        )
    if any(
        not isinstance(item, str) or not item or _is_above_thr(item, 256)
        for item in prev_ids
    ):
        raise HTTPException(
            status_code=422,
            detail=f"{label}.prevFeedbackIds contains an invalid identifier.",
        )
    if len(set(prev_ids)) != len(prev_ids):
        raise HTTPException(
            status_code=422,
            detail=f"{label}.prevFeedbackIds contains a duplicate/cycle.",
        )
    if feedback_id in prev_ids:
        raise HTTPException(
            status_code=422, detail=f"{label}.feedbackId appears in its own ancestry."
        )
    if prev_ids:
        if prev_id != prev_ids[-1]:
            raise HTTPException(
                status_code=422,
                detail=f"{label}.prevFeedbackId must match the newest ancestry entry.",
            )
        if chain_id != prev_ids[0]:
            raise HTTPException(
                status_code=422,
                detail=f"{label}.feedbackChainId must match the oldest ancestry entry.",
            )
        if edit_count != len(prev_ids):
            raise HTTPException(
                status_code=422,
                detail=f"{label}.editCount must match the ancestry length.",
            )
    else:
        if prev_id is not None or edit_count != 0:
            raise HTTPException(
                status_code=422, detail=f"{label} first-rating lineage is inconsistent."
            )
        if chain_id != feedback_id:
            raise HTTPException(
                status_code=422,
                detail=f"{label}.feedbackChainId must equal feedbackId for the first rating.",
            )


def _contribution_model_attribution(raw: Any) -> dict[str, Any] | None:
    """Return only the model identity needed by contribution review.

    Transport endpoints, info links, descriptions, labels and default/custom UI
    state are deliberately not contribution content.  This prevents a custom
    model configuration from becoming an accidental metadata-exfiltration lane.
    """
    if not isinstance(raw, dict):
        return None
    provider = raw.get("provider")
    model = raw.get("model")
    if (
        not isinstance(provider, str)  # lint
        or not provider.strip()  # lint
        or len(provider) > 128  # ruff: ignore[magic-value-comparison]
    ):
        return None
    if (
        not isinstance(model, str)  # lint
        or not model.strip()  # lint
        or len(model) > 512  # ruff: ignore[magic-value-comparison]
    ):
        return None
    if any(
        ord(ch) < 32  # ruff: ignore[magic-value-comparison]
        or ord(ch) == 127  # ruff: ignore[magic-value-comparison]
        for ch in provider + model
    ):
        return None
    raw_id = raw.get("id")
    model_id = raw_id[:256] if isinstance(raw_id, str) and raw_id else None
    if model_id is not None and any(
        ord(ch) < 32  # ruff: ignore[magic-value-comparison]
        or ord(ch) == 127  # ruff: ignore[magic-value-comparison]
        for ch in model_id
    ):
        model_id = None
    return {
        "id": model_id,
        "provider": provider.strip(),
        "model": model.strip(),
    }


def _canonicalize_contribution_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Minimize contribution metadata before digesting or normalizing it.

    Current browser payloads already apply this boundary.  The server repeats it
    so legacy or hostile clients cannot smuggle model transport configuration or
    URL credentials/query/fragment data into provider review records.
    """
    clean = json.loads(json.dumps(payload))
    page = clean.get("page", "")
    if page is not None and not isinstance(page, str):
        raise HTTPException(status_code=422, detail="Contribution page is invalid.")
    clean["page"] = sanitize_share_page_url(page or "")
    clean["model"] = _contribution_model_attribution(clean.get("model"))
    records = clean.get("records")
    if isinstance(records, list):
        for rec in records:
            if not isinstance(rec, dict):
                continue
            if rec.get("recordType") != "conversation":
                # A page from before 2027 sends no such field, and its text
                # keeps the digest that it has.
                if "model" in rec:
                    rec["model"] = _contribution_model_attribution(rec["model"])
                continue
            messages = rec.get("messages")
            if not isinstance(messages, list):
                continue
            for message in messages:
                if not isinstance(message, dict) or message.get("role") != "assistant":
                    continue
                message["model"] = _contribution_model_attribution(message.get("model"))
    return clean


def _refuse_credentials(content: Any) -> None:
    """Answer 422 when text that would be published holds a key or a token."""
    reason = credential_refusal(content)
    if reason:
        raise HTTPException(status_code=422, detail=reason)


def _strict_current_contribution_records(  # ruff: ignore[too-many-branches]
    records: list[Any],
) -> None:
    """Reject schema-v4 reviewed content that normalization would truncate/drop.

    Content with a key or a token is refused too: the review of a contribution
    is a pull request.
    """
    _refuse_credentials(records)
    for index, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise HTTPException(
                status_code=422, detail=f"records[{index}] must be an object."
            )
        record_type = rec.get("recordType")
        if record_type not in {"qa", "conversation"}:
            raise HTTPException(
                status_code=422,
                detail=f"records[{index}].recordType must be qa or conversation.",
            )
        note = rec.get("message", "")
        if note is not None and not isinstance(note, str):
            raise HTTPException(
                status_code=422, detail=f"records[{index}].message must be text."
            )
        if isinstance(note, str) and len(note) > MAX_CONTRIBUTION_NOTE_CHARS:
            raise HTTPException(
                status_code=422,
                detail=f"records[{index}].message exceeds {MAX_CONTRIBUTION_NOTE_CHARS} characters.",
            )
        if record_type == "qa":
            for field in ("query", "answer"):
                value = rec.get(field, "")
                if not isinstance(value, str):
                    raise HTTPException(
                        status_code=422,
                        detail=f"records[{index}].{field} must be text.",
                    )
                if len(value) > MAX_CONVERSATION_MESSAGE_CHARS:
                    raise HTTPException(
                        status_code=422,
                        detail=f"records[{index}].{field} exceeds {MAX_CONVERSATION_MESSAGE_CHARS} characters.",
                    )
            if not rec.get("query") and not rec.get("answer"):
                raise HTTPException(
                    status_code=422, detail=f"records[{index}] contains no Q&A content."
                )
            _validate_feedback_lineage_fields(rec, label=f"records[{index}]")
            continue
        messages = rec.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(
                status_code=422,
                detail=f"records[{index}].messages must be a non-empty list.",
            )
        if len(messages) > MAX_CONVERSATION_MESSAGES:
            raise HTTPException(
                status_code=422,
                detail=f"records[{index}].messages exceeds {MAX_CONVERSATION_MESSAGES} messages.",
            )
        for msg_index, message in enumerate(messages):
            if not isinstance(message, dict):
                # Legacy/current normalization deliberately ignores non-object
                # rows. They are not retained, so they cannot be silently
                # truncated retained content.
                continue
            role = message.get("role")
            if role not in {"user", "assistant"}:
                # error/tool/system rows are a documented non-training family
                # and remain filtered for Run-17 compatibility.
                continue
            content = message.get("content")
            if not isinstance(content, str) or not content:
                # Empty retained-role rows are filtered by the canonical
                # normalizer; if all rows are filtered the existing
                # "No valid contribution records" error remains authoritative.
                continue
            if len(content) > MAX_CONVERSATION_MESSAGE_CHARS:
                raise HTTPException(
                    status_code=422,
                    detail=f"records[{index}].messages[{msg_index}].content exceeds {MAX_CONVERSATION_MESSAGE_CHARS} characters.",
                )
            feedback = message.get("feedback")
            if feedback is not None:
                if not isinstance(feedback, dict):
                    raise HTTPException(
                        status_code=422,
                        detail=f"records[{index}].messages[{msg_index}].feedback must be an object.",
                    )
                fb_note = feedback.get("note", "")
                if not isinstance(fb_note, str):
                    raise HTTPException(
                        status_code=422,
                        detail=f"records[{index}].messages[{msg_index}].feedback.note must be text.",
                    )
                if len(fb_note) > MAX_CONTRIBUTION_NOTE_CHARS:
                    raise HTTPException(
                        status_code=422,
                        detail=f"records[{index}].messages[{msg_index}].feedback.note exceeds {MAX_CONTRIBUTION_NOTE_CHARS} characters.",
                    )
                _validate_feedback_lineage_fields(
                    feedback,
                    label=f"records[{index}].messages[{msg_index}].feedback",
                )


def _contribution_replay_response(
    entry: dict[str, Any],
    *,
    receipt_id: str,
    delete_token: str,
    ledger_manifest: dict[str, Any],
    replay: bool,
    review: Any | None = None,
    review_update: str = "",
) -> JSONResponse:
    body = {
        "accepted": True,
        "status": str(entry.get("state") or "quarantined"),
        "rows": int(entry.get("rowCount") or len(entry.get("records") or [])),
        "receiptId": receipt_id,
        "expiresAt": int(float(entry.get("expiresAt") or 0) * 1000),
        "consentVersion": RESERVED_CONSENT_VERSION,
        "receiptDurability": ledger_manifest.get("durability"),
        "idempotentReplay": bool(replay),
        "reviewMode": CONTRIBUTION_REVIEW_MODE,
        "trainingEligible": str(entry.get("state") or "") == "eligible",
        "reviewRevision": max(
            1, int((entry.get("operation") or {}).get("reviewRevision") or 1)
        ),
    }
    if review_update:
        body["reviewUpdate"] = review_update
    if review is not None:
        body["reviewProvider"] = str(getattr(review, "provider", "") or "")
        body["reviewStatus"] = str(getattr(review, "status", "") or "")
    elif _provider_review_enabled() and _STORAGE.primary is not None:
        body["reviewProvider"] = _STORAGE.primary.provider
    body.update(_contribution_review_reference(entry, review))
    # Legacy/non-envelope API clients need the generated capability once.
    # Current browser clients already hold it locally, so never echo it.
    if delete_token:
        body["deleteToken"] = delete_token
    return JSONResponse(body, headers={"Cache-Control": "no-store"})


@app.post("/v1/contribute")
async def contribute(  # ruff: ignore[too-many-branches]
    request: Request,
) -> JSONResponse:
    """Accept explicit content into quarantine with create-once recovery.

    Schema-v4 intake validates the exact reviewed content before normalization;
    it rejects, rather than silently truncates, records/messages that exceed the
    canonical limits. Current browser clients also send a pre-request operation
    envelope so a lost response can be retried without duplicating or orphaning
    a receipt.
    """
    ledger_manifest = _CONTRIBUTION_LEDGER.manifest()
    if _CONTRIBUTION_LEDGER_CONFIG_ERROR:
        raise HTTPException(
            status_code=503, detail="Contribution lifecycle storage is misconfigured."
        )
    if not _CONTRIBUTION_LEDGER_READY:
        raise HTTPException(
            status_code=503, detail="Contribution lifecycle storage is unavailable."
        )
    if CONTRIBUTION_REQUIRE_DURABLE and not bool(ledger_manifest.get("durable")):
        raise HTTPException(
            status_code=503,
            detail="Durable contribution lifecycle storage is required.",
        )
    if CONTRIBUTION_REQUIRE_SHARED and not (
        bool(ledger_manifest.get("shared"))
        and bool(ledger_manifest.get("authoritative"))
    ):
        raise HTTPException(
            status_code=503,
            detail="Shared contribution lifecycle authority is required.",
        )

    raw = await _read_limited_body(request, CONTRIBUTION_MAX_BODY_BYTES, "Contribution")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=422, detail="Contribution body must be a JSON object."
        )
    if payload.get("consentFlag") is not True:
        raise HTTPException(
            status_code=422, detail="Explicit contribution consent is required."
        )
    schema_version = payload.get("schemaVersion")
    if schema_version != 4:  # ruff: ignore[magic-value-comparison]
        raise HTTPException(
            status_code=422, detail="Contribution schemaVersion must be 4."
        )
    consent_version = payload.get("consentVersion")
    if consent_version != RESERVED_CONSENT_VERSION:
        raise HTTPException(
            status_code=422,
            detail="Consent text changed or is missing. Reload the page and review consent again.",
        )
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise HTTPException(status_code=422, detail="records must be a non-empty list.")
    if len(records) > MAX_CONTRIBUTION_RECORDS:
        raise HTTPException(
            status_code=422,
            detail=f"Too many records. Maximum {MAX_CONTRIBUTION_RECORDS} per request.",
        )
    _strict_current_contribution_records(records)

    payload = _canonicalize_contribution_payload(payload)
    records = payload["records"]

    envelope = _operation_envelope(
        request,
        payload,
        "contribution",
        max_age_ms=min(
            CONTRIBUTION_QUARANTINE_TTL_SECONDS,
            CONTRIBUTION_LEDGER_TERMINAL_RETENTION_SECONDS,
        )
        * 1000,
    )
    if envelope:
        receipt_id, delete_hash, operation_id = envelope
        delete_token = ""  # raw capability never crosses the create request boundary
    else:
        receipt_id, delete_token, operation_id = (
            uuid.uuid4().hex,
            generate_edit_token(),
            "",
        )
        delete_hash = hash_edit_token(delete_token)
    payload_digest = _canonical_payload_digest(payload)

    async def _replay_if_same() -> JSONResponse | None:
        if not envelope:
            return None
        try:
            existing = await _CONTRIBUTION_LEDGER.get(receipt_id)
        except ContributionLedgerError as exc:
            raise _contribution_ledger_http_error(exc) from exc
        if existing is None:
            return None
        operation = (
            existing.get("operation")
            if isinstance(existing.get("operation"), dict)
            else {}
        )
        if (
            not secrets.compare_digest(
                str(operation.get("payloadDigest") or ""), payload_digest
            )
            or not secrets.compare_digest(
                str(operation.get("operationId") or ""), operation_id
            )
            or not secrets.compare_digest(
                str(existing.get("deleteTokenHash") or ""), delete_hash
            )
        ):
            raise HTTPException(
                status_code=409,
                detail="Operation identity was already used with different contribution content.",
            )
        review = None
        if (
            _provider_review_enabled()
            and str(existing.get("state") or "") == "quarantined"
        ):
            if _unconfirmed(existing) == "withdrawal":
                # A copy of the first request that comes late, not a new wish.
                raise HTTPException(
                    status_code=409, detail="This contribution is being withdrawn."
                )
            review = await _open_provider_review(
                existing, "Contribution review could not be recovered."
            )
        return _contribution_replay_response(
            existing,
            receipt_id=receipt_id,
            delete_token=delete_token,
            ledger_manifest=ledger_manifest,
            replay=True,
            review=review,
        )

    async with _contribution_lock(receipt_id):
        replay = await _replay_if_same()
    if replay is not None:
        logger.info(json.dumps({"event": "contribute.create_replay"}))
        return replay

    client_ip = _client_ip(request)
    allowed, _count = await _consume_rate_limit(
        _contrib_rl,
        _contrib_rl_lock,
        client_ip,
        limit=CONTRIBUTION_RATE_LIMIT_PER_HOUR,
        scope="contribution",
    )
    if not allowed:
        logger.warning(
            json.dumps({"event": "contribute.ratelimit", "ip": _mask_ip(client_ip)})
        )
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded.",
            headers={"Retry-After": "3600"},
        )

    server_ts_ms = int(_time.time() * 1000)
    normalized = [
        normalize_contribution_record(
            rec,
            envelope=payload,
            server_ts_ms=server_ts_ms,
            training_status="quarantined",
            submission_id=receipt_id,
        )
        for rec in records
    ]
    normalized = [
        row
        for row in normalized
        if row.get("recordType") != "conversation" or bool(row.get("messages"))
    ]
    if not normalized:
        raise HTTPException(
            status_code=422, detail="No valid contribution records were supplied."
        )
    encoded = ("\n".join(json.dumps(r, ensure_ascii=False) for r in normalized)).encode(
        "utf-8"
    )
    expires_at = _time.time() + CONTRIBUTION_QUARANTINE_TTL_SECONDS
    entry = {
        "receiptId": receipt_id,
        "state": "quarantined",
        "records": normalized,
        "bytes": len(encoded),
        "deleteTokenHash": delete_hash,
        "expiresAt": expires_at,
        "receivedAt": _time.time(),
        "dedupKeys": [
            str(row.get("_dedup_key") or "")
            for row in normalized
            if row.get("_dedup_key")
        ],
        "storage": {},
        "withdrawalStorage": {},
        "currentViewRemoval": {},
        "lastError": "",
        "operation": {
            "payloadDigest": payload_digest,
            "operationId": operation_id if envelope else "",
            "reviewRevision": 1,
        },
        "rowCount": len(normalized),
    }
    if envelope:
        # Checked by _operation_envelope.
        entry["operation"]["createdAt"] = (
            int(request.headers["X-AI-Operation-Created-At"]) / 1000
        )
    async with _contribution_lock(receipt_id):
        try:
            await _CONTRIBUTION_LEDGER.create(entry)
        except ContributionLedgerError as exc:
            if envelope and exc.code == "DUPLICATE_RECEIPT":
                replay = await _replay_if_same()
                if replay is not None:
                    return replay
            raise _contribution_ledger_http_error(exc) from exc

        review = None
        if _provider_review_enabled():
            # The receipt stays in quarantine when this fails, for a bounded time:
            # the submission was taken, and sending it again tries once more.
            review = await _open_provider_review(
                entry,
                "Contribution was quarantined but its provider review could not be opened. Retry the same submission.",
            )

    logger.info(
        json.dumps(
            {
                "event": "contribute.quarantined",
                "rows": len(normalized),
                "idempotent": bool(envelope),
                "review_mode": CONTRIBUTION_REVIEW_MODE,
                "review_provider": (
                    getattr(review, "provider", None) if review is not None else None
                ),
            }
        )
    )
    return _contribution_replay_response(
        entry,
        receipt_id=receipt_id,
        delete_token=delete_token,
        ledger_manifest=ledger_manifest,
        replay=False,
        review=review,
    )


def _validate_contribution_update_payload(payload: Any) -> list[Any]:
    """Validate the same public contribution contract used by intake."""
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=422, detail="Contribution body must be a JSON object."
        )
    if payload.get("consentFlag") is not True:
        raise HTTPException(
            status_code=422, detail="Explicit contribution consent is required."
        )
    schema_version = payload.get("schemaVersion")
    if schema_version != 4:  # ruff: ignore[magic-value-comparison]
        raise HTTPException(
            status_code=422, detail="Contribution schemaVersion must be 4."
        )
    consent_version = payload.get("consentVersion")
    if consent_version != RESERVED_CONSENT_VERSION:
        raise HTTPException(
            status_code=422,
            detail="Consent text changed or is missing. Reload the page and review consent again.",
        )
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise HTTPException(status_code=422, detail="records must be a non-empty list.")
    if len(records) > MAX_CONTRIBUTION_RECORDS:
        raise HTTPException(
            status_code=422,
            detail=f"Too many records. Maximum {MAX_CONTRIBUTION_RECORDS} per request.",
        )
    _strict_current_contribution_records(records)
    return records


@app.put("/v1/contribute/{receipt_id}")
async def update_pending_contribution(
    receipt_id: str, request: Request
) -> JSONResponse:
    """Replace a pending review instead of opening a duplicate PR/MR."""
    ledger_manifest = _CONTRIBUTION_LEDGER.manifest()
    # Who may not change it gets the answer before the text is read, and a slow
    # text does not hold the lock.
    await _authorized_contribution_entry(receipt_id, request)
    raw = await _read_limited_body(request, CONTRIBUTION_MAX_BODY_BYTES, "Contribution")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body.") from exc
    records = _validate_contribution_update_payload(payload)
    payload = _canonicalize_contribution_payload(payload)
    records = payload["records"]
    payload_digest = _canonical_payload_digest(payload)
    async with _contribution_lock(receipt_id):
        return await _replace_pending_contribution(
            receipt_id, request, payload, payload_digest, ledger_manifest
        )


async def _replace_pending_contribution(  # ruff: ignore[too-many-branches]
    receipt_id: str,
    request: Request,
    payload: dict[str, Any],
    payload_digest: str,
    ledger_manifest: dict[str, Any],
) -> JSONResponse:
    """
    Put *payload* in the place of the pending text, in the ledger and in the review.

    Notes
    -----
    **Developer note** -- The caller holds the lock of the receipt. A receipt
    without a review gets its new text first, and its review is opened with that:
    the text before it may be one that the reader has corrected.
    """
    records = payload["records"]
    entry = await _authorized_contribution_entry(receipt_id, request)
    current_review = None
    if _provider_review_enabled():
        try:
            entry, current_review = await _sync_provider_review_merge(entry)
            if _withdrawal_is_open(entry, current_review):
                entry = await _withdraw_pending(entry)
            elif _merged_withdrawal_is_open(entry):
                entry = await _withdraw_merged(receipt_id)
        except StorageWriteError as exc:
            logger.warning(
                json.dumps(
                    {"event": "contribute.review_update_status_fail", "code": exc.code}
                )
            )
            raise HTTPException(
                status_code=503,
                detail="Contribution review status could not be verified.",
            ) from exc
    if str(entry.get("state") or "") != "quarantined":
        raise HTTPException(
            status_code=409, detail="Only a pending contribution review can be updated."
        )
    operation = (
        entry.get("operation") if isinstance(entry.get("operation"), dict) else {}
    )
    current_digest = str(operation.get("payloadDigest") or "")

    # The digest says what the review holds only when nothing is unconfirmed there.
    if (
        current_digest
        and not _unconfirmed(entry)
        and secrets.compare_digest(current_digest, payload_digest)
    ):
        review = current_review
        opens = review is None and _provider_review_enabled()
        if opens:
            review = await _open_provider_review(
                entry, "Contribution review could not be recovered."
            )
        logger.info(json.dumps({"event": "contribute.review_duplicate_suppressed"}))
        return _contribution_replay_response(
            entry,
            receipt_id=receipt_id,
            delete_token="",
            ledger_manifest=ledger_manifest,
            replay=True,
            review=review,
            review_update="" if opens else "unchanged",
        )

    server_ts_ms = int(_time.time() * 1000)
    normalized = [
        normalize_contribution_record(
            rec,
            envelope=payload,
            server_ts_ms=server_ts_ms,
            training_status="quarantined",
            submission_id=receipt_id,
        )
        for rec in records
    ]
    normalized = [
        row
        for row in normalized
        if row.get("recordType") != "conversation" or bool(row.get("messages"))
    ]
    if not normalized:
        raise HTTPException(
            status_code=422, detail="No valid contribution records were supplied."
        )
    encoded = ("\n".join(json.dumps(r, ensure_ascii=False) for r in normalized)).encode(
        "utf-8"
    )
    next_revision = _next_review_revision(operation)
    allowed, _count = await _consume_rate_limit(
        _contrib_update_rl,
        _contrib_update_rl_lock,
        _client_ip(request),
        limit=CONTRIBUTION_UPDATE_RATE_LIMIT_PER_HOUR,
        scope="contribution-update",
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded.",
            headers={"Retry-After": "3600"},
        )
    review = current_review
    opens = review is None and _provider_review_enabled()
    if review is not None:
        eligible_bytes = _provider_review_content({"records": normalized})
        try:
            await _begin(entry, "change")
            review = await _STORAGE.update_contribution_review(
                receipt_id=receipt_id,
                content=eligible_bytes,
                commit_message=f"Update dataset contribution review (revision {next_revision})",
                path_timestamp=_review_path_timestamp(entry),
                review_hint=entry["storage"],
            )
        except StorageWriteError as exc:
            if exc.code in {"REVIEW_CLOSED", "REVIEW_MERGED", "REVIEW_NOT_FOUND"}:
                raise HTTPException(
                    status_code=409,
                    detail="The existing repository review is no longer open for updates.",
                ) from exc
            logger.error(
                json.dumps({"event": "contribute.review_update_fail", "code": exc.code})
            )
            raise HTTPException(
                status_code=503,
                detail="The existing repository review could not be updated safely.",
            ) from exc

    try:
        updated = await _CONTRIBUTION_LEDGER.replace_pending_payload(
            receipt_id,
            records=normalized,
            byte_count=len(encoded),
            dedup_keys=[
                str(row.get("_dedup_key") or "")
                for row in normalized
                if row.get("_dedup_key")
            ],
            payload_digest=payload_digest,
            row_count=len(normalized),
            storage=(
                review.storage_metadata()
                if review is not None
                else {
                    key: value
                    for key, value in (entry.get("storage") or {}).items()
                    if key != "unconfirmed"
                }
            ),
        )
    except ContributionLedgerError as exc:
        logger.error(
            json.dumps(
                {"event": "contribute.review_update_ledger_fail", "code": exc.code}
            )
        )
        raise _contribution_ledger_http_error(exc) from exc
    if opens:
        review = await _open_provider_review(
            updated,
            "The new text was quarantined but its provider review could not be opened. Send it again.",
        )

    logger.info(
        json.dumps(
            {
                "event": "contribute.review_updated",
                "rows": len(normalized),
                "revision": int(
                    (updated.get("operation") or {}).get("reviewRevision")
                    or next_revision
                ),
                "review_provider": (
                    getattr(review, "provider", None) if review else None
                ),
            }
        )
    )
    return _contribution_replay_response(
        updated,
        receipt_id=receipt_id,
        delete_token="",
        ledger_manifest=ledger_manifest,
        replay=False,
        review=review,
        review_update="" if opens else "updated",
    )


async def _withdraw_pending(entry: dict[str, Any]) -> dict[str, Any]:
    """
    Close the review of a pending receipt, remove its branch, and then its text here.

    Returns
    -------
    dict
        The ledger entry, now ``deleted``.

    Raises
    ------
    StorageWriteError
        When the provider did not confirm that the branch is gone, or the review was
        merged meanwhile. The receipt stays then, so that the reader can try again.
    fastapi.HTTPException
        When the ledger refuses.
    """
    receipt_id = str(entry.get("receiptId") or "")
    if _provider_review_enabled():
        await _begin(entry, "withdrawal")
        close_result = await _STORAGE.close_contribution_review(
            receipt_id, review_hint=entry["storage"]
        )
        logger.info(
            json.dumps({"event": "contribute.review_closed", "result": close_result})
        )
        if close_result == "already-merged":
            # It was merged just now: the next try withdraws it from the training data.
            raise StorageWriteError("REVIEW_MERGED")
    try:
        deleted = await _CONTRIBUTION_LEDGER.delete_pending(receipt_id)
    except ContributionLedgerError as exc:
        raise _contribution_ledger_http_error(exc) from exc
    logger.info(json.dumps({"event": "contribute.pending_deleted"}))
    return deleted


async def _withdraw_merged(receipt_id: str) -> dict[str, Any]:
    """
    Withdraw a contribution that was merged, and take its text out of the repository.

    Returns
    -------
    dict
        The ledger entry, now ``withdrawn``.

    Raises
    ------
    StorageWriteError
        When the provider did not confirm all of it. The receipt stays then, so
        that the reader can try again.
    fastapi.HTTPException
        When the ledger refuses.

    Notes
    -----
    **Developer note** -- The withdrawal itself is written first, because it keeps
    the text out of the training data also when the rest fails. Every step can be
    done once more: the withdrawal has the same place and the same words each time,
    and what is gone already counts as gone. A mirror holds nothing up:
    ``currentViewRemoval`` tells what became of it.
    """
    try:
        claimed = await _CONTRIBUTION_LEDGER.begin_withdrawal(receipt_id)
    except ContributionLedgerError as exc:
        raise _contribution_ledger_http_error(exc) from exc
    claim = str(claimed.get("operationClaim") or "") or None
    keys = [str(v) for v in claimed.get("dedupKeys", []) if isinstance(v, str) and v]
    promoted_at = float(
        claimed.get("promotedAt") or claimed.get("receivedAt") or _time.time()
    )
    storage = claimed.get("storage")
    storage = storage if isinstance(storage, dict) else {}
    try:
        receipt = await _persist_contribution_withdrawal(
            keys,
            commit_message=f"Withdraw reviewed contribution receipt ({len(keys)} record(s))",
            server_ts_ms=int(promoted_at * 1000) + 1,
            path_timestamp=promoted_at,
        )
        removal = await _STORAGE.remove_current_view(
            dict(storage.get("paths") or {}),
            record_id=str(storage.get("recordId") or "") or None,
        )
        if storage.get("review"):
            await _STORAGE.remove_contribution_branch(receipt_id)
        if removal.get(getattr(_STORAGE.primary, "id", "")) == "degraded":
            raise StorageWriteError("CURRENT_VIEW_DELETE", transient=True)
    except StorageWriteError as exc:
        await _CONTRIBUTION_LEDGER.withdrawal_failed(
            receipt_id, exc.code, claim_token=claim
        )
        logger.error(
            json.dumps({"event": "contribute.withdraw_fail", "code": exc.code})
        )
        raise
    try:
        withdrawn = await _CONTRIBUTION_LEDGER.mark_withdrawn(
            receipt_id,
            withdrawal_storage=_storage_receipt_metadata(receipt),
            current_view_removal=removal,
            claim_token=claim,
        )
    except ContributionLedgerError as exc:
        # The authoritative training withdrawal already exists. Do not retry the
        # eligible write or falsely report erasure; surface control-plane failure.
        logger.error(
            json.dumps({"event": "contribute.withdraw_ledger_fail", "code": exc.code})
        )
        raise HTTPException(
            status_code=503,
            detail="Training withdrawal persisted but lifecycle confirmation failed.",
        ) from exc
    logger.info(json.dumps({"event": "contribute.withdrawn", "rows": len(keys)}))
    return withdrawn


def _withdrawal_is_open(entry: dict[str, Any], review: Any | None) -> bool:
    """
    Whether a withdrawal closed the review, and the rest of it is not confirmed.

    Notes
    -----
    **Developer note** -- A page drops the receipt when it hears that the review has
    ended, and nobody could remove the branch after that. So whoever would say it
    finishes the withdrawal first.
    """
    return (
        str(entry.get("state") or "") == "quarantined"
        and _unconfirmed(entry) == "withdrawal"
        and review is not None
        and review.status in {"closed", "rejected"}
    )


def _merged_withdrawal_is_open(entry: dict[str, Any]) -> bool:
    """
    Whether the reader withdrew a merged contribution, and not all of it is confirmed.

    Notes
    -----
    **Developer note** -- A merge clears ``lastError``, so an error of an eligible
    receipt is always that of its withdrawal. A page drops the receipt of an
    accepted contribution, so whoever would say "accepted" finishes the withdrawal
    first.
    """
    state = str(entry.get("state") or "")
    return state == "withdrawal_uncertain" or (
        state == "eligible"
        and (bool(entry.get("lastError")) or _unconfirmed(entry) == "withdrawal")
    )


async def _authorized_contribution_entry(
    receipt_id: str, request: Request
) -> dict[str, Any]:
    try:
        entry = await _CONTRIBUTION_LEDGER.get(receipt_id)
    except ContributionLedgerError as exc:
        raise _contribution_ledger_http_error(exc) from exc
    if entry is None:
        raise HTTPException(status_code=404, detail="Contribution receipt not found.")
    supplied = request.headers.get("X-Contribution-Delete-Token", "")
    if not supplied or not verify_edit_token(
        supplied, str(entry.get("deleteTokenHash") or "")
    ):
        raise HTTPException(
            status_code=403, detail="Invalid contribution management capability."
        )
    return entry


@app.get("/v1/contribute/{receipt_id}")
async def contribution_status(receipt_id: str, request: Request) -> JSONResponse:
    """Return capability-protected lifecycle status without returning content."""
    entry = await _authorized_contribution_entry(receipt_id, request)
    review, review_status = None, ""
    if _provider_review_enabled() and str(entry.get("state") or "") == "quarantined":
        try:
            entry, review = await _sync_provider_review_merge(entry)
            # Looking opens nothing: the text may be one that was corrected since.
            review_status = "" if review is not None else "not-open"
            if _withdrawal_is_open(entry, review):
                async with _contribution_lock(receipt_id):
                    entry = await _authorized_contribution_entry(receipt_id, request)
                    if _withdrawal_is_open(entry, review):
                        entry = await _withdraw_pending(entry)
                # The reader ended it, not a maintainer.
                review = None
        except StorageWriteError as exc:
            review, review_status = None, "unknown"
            logger.warning(
                json.dumps({"event": "contribute.review_status_fail", "code": exc.code})
            )
    if _merged_withdrawal_is_open(entry):
        # The reader ended it, so "merged" is not the end of it.
        review = None
        try:
            async with _contribution_lock(receipt_id):
                entry = await _authorized_contribution_entry(receipt_id, request)
                if _merged_withdrawal_is_open(entry):
                    entry = await _withdraw_merged(receipt_id)
        except StorageWriteError:
            # Not "eligible": the page would drop the receipt.
            entry = {**entry, "state": "withdrawal_uncertain"}
    body = _contribution_status_payload(entry)
    body["reviewMode"] = CONTRIBUTION_REVIEW_MODE
    if review is not None:
        body["reviewProvider"], review_status = review.provider, review.status
    if review_status:
        body["reviewStatus"] = review_status
    body.update(_contribution_review_reference(entry, review))
    return JSONResponse(body, headers={"Cache-Control": "no-store"})


@app.delete("/v1/contribute/{receipt_id}")
async def delete_or_withdraw_contribution(
    receipt_id: str, request: Request
) -> JSONResponse:
    """Delete pending data or withdraw a promoted one, one request at a time."""
    async with _contribution_lock(receipt_id):
        return await _delete_or_withdraw(receipt_id, request)


async def _delete_or_withdraw(  # ruff: ignore[too-many-branches]
    receipt_id: str, request: Request
) -> JSONResponse:
    """
    Delete pending data or withdraw a previously promoted contribution.

    Pending deletion removes content from the active mutable ledger before it
    leaves for training storage.  It is not represented as forensic filesystem
    erasure. After promotion the same capability means *withdraw
    from training*: a privacy-minimal tombstone is durably written and the
    current provider branch view is removed best-effort.  Versioned provider/Git
    history is explicitly not represented as physically erased.
    """
    entry = await _authorized_contribution_entry(receipt_id, request)
    state = str(entry.get("state") or "")

    if state == "quarantined":
        try:
            entry, _review = await _sync_provider_review_merge(entry)
            state = str(entry.get("state") or "")
            if state == "quarantined":
                entry = await _withdraw_pending(entry)
                state = str(entry.get("state") or "")
        except StorageWriteError as exc:
            logger.error(
                json.dumps({"event": "contribute.review_close_fail", "code": exc.code})
            )
            raise HTTPException(
                status_code=503,
                detail="Contribution review could not be closed safely.",
            ) from exc

    if state == "deleted":
        return JSONResponse({"deleted": True, **_contribution_status_payload(entry)})
    if state == "expired":
        raise HTTPException(status_code=410, detail="Pending contribution expired.")
    if state in {"promoting", "withdrawing"}:
        raise HTTPException(
            status_code=409,
            detail="Contribution lifecycle operation already in progress.",
        )
    if state == "withdrawn":
        return JSONResponse(
            {
                "withdrawn": True,
                **_contribution_status_payload(entry),
                "currentViewRemoval": entry.get("currentViewRemoval") or {},
            }
        )
    if state not in {"eligible", "promotion_uncertain", "withdrawal_uncertain"}:
        raise HTTPException(
            status_code=409,
            detail="Contribution cannot be managed in its current state.",
        )

    try:
        withdrawn = await _withdraw_merged(receipt_id)
    except StorageWriteError as exc:
        raise HTTPException(
            status_code=503,
            detail="The contribution could not be withdrawn everywhere. Try again.",
        ) from exc
    return JSONResponse(
        {
            "withdrawn": True,
            **_contribution_status_payload(withdrawn),
            "currentViewRemoval": withdrawn.get("currentViewRemoval") or {},
            "trainingWithdrawalRecordId": (
                (withdrawn.get("withdrawalStorage") or {}).get("recordId")
            ),
        },
        status_code=202,
    )


@app.post("/v1/contribute/{receipt_id}/promote")
async def promote_contribution(  # ruff: ignore[too-many-branches]
    receipt_id: str,
    request: Request,
) -> JSONResponse:
    """Atomically claim review, then promote only once to training-eligible storage."""
    auth = request.headers.get("Authorization", "")
    token = auth[7:] if auth.lower().startswith("bearer ") else ""
    if not CONTRIBUTION_REVIEW_TOKEN or not secrets.compare_digest(
        token, CONTRIBUTION_REVIEW_TOKEN
    ):
        raise HTTPException(
            status_code=401, detail="Contribution review authorization required."
        )
    if _STORAGE.primary is None:
        raise HTTPException(
            status_code=503, detail="Training storage is not configured."
        )
    try:
        entry = await _CONTRIBUTION_LEDGER.begin_promotion(receipt_id)
        operation_claim = str(entry.get("operationClaim") or "") or None
    except ContributionLedgerError as exc:
        raise _contribution_ledger_http_error(exc) from exc

    reviewed = []
    for row in entry.get("records", []):
        if not isinstance(row, dict):
            continue
        promoted = dict(row)
        promoted["trainingStatus"] = "eligible"
        reviewed.append(promoted)
    if not reviewed:
        await _CONTRIBUTION_LEDGER.promotion_failed(
            receipt_id, "EMPTY_REVIEW", claim_token=operation_claim
        )
        raise HTTPException(
            status_code=409, detail="Contribution contains no reviewable records."
        )

    content = ("\n".join(json.dumps(r, ensure_ascii=False) for r in reviewed)).encode(
        "utf-8"
    )
    try:
        if _provider_review_enabled():
            # The native provider review already contains these exact eligible
            # bytes. Merge the PR/MR instead of creating a second direct commit.
            prepared_review = await _find_provider_review(
                entry
            ) or await _ensure_provider_review(entry)
            merged_review = await _STORAGE.merge_contribution_review(
                receipt_id,
                review_hint=(
                    entry.get("storage")
                    if isinstance(entry.get("storage"), dict)
                    else None
                ),
            )
            if prepared_review is None:
                raise StorageWriteError("REVIEW_NOT_FOUND")
            receipt = replace(prepared_review, status=merged_review.status)
        else:
            receipt = await _persist_storage_record(
                kind="contributions",
                content=content,
                commit_message=f"Promote {len(reviewed)} reviewed contribution record(s)",
                path_timestamp=float(entry.get("receivedAt") or _time.time()),
            )
    except StorageWriteError as exc:
        if bool(getattr(exc, "transient", False)):
            try:
                await _CONTRIBUTION_LEDGER.mark_promotion_uncertain(
                    receipt_id, exc.code, claim_token=operation_claim
                )
            except ContributionLedgerError as ledger_exc:
                logger.error(
                    json.dumps(
                        {
                            "event": "contribute.promote_uncertain_ledger_fail",
                            "code": ledger_exc.code,
                        }
                    )
                )
            logger.error(
                json.dumps(
                    {"event": "contribute.promote_outcome_uncertain", "code": exc.code}
                )
            )
            raise HTTPException(
                status_code=503,
                detail="Training storage outcome is uncertain; re-promotion is blocked. Use the contribution management capability to withdraw it or reconcile operationally.",
            ) from exc
        await _CONTRIBUTION_LEDGER.promotion_failed(
            receipt_id, exc.code, claim_token=operation_claim
        )
        logger.error(json.dumps({"event": "contribute.promote_fail", "code": exc.code}))
        raise HTTPException(
            status_code=503, detail="Failed to store reviewed contribution."
        ) from exc

    storage_meta = (
        receipt.storage_metadata()
        if _provider_review_enabled()
        else _storage_receipt_metadata(receipt)
    )
    try:
        await _CONTRIBUTION_LEDGER.mark_promoted(
            receipt_id, storage=storage_meta, claim_token=operation_claim
        )
    except ContributionLedgerError as exc:
        # Durable eligible bytes now exist but the mutable ledger could not
        # confirm them. Fail safe by writing withdrawal tombstones immediately;
        # never reopen the receipt for a second promotion race.
        dedup_keys = [
            str(v) for v in entry.get("dedupKeys", []) if isinstance(v, str) and v
        ]
        compensation = "not-attempted"
        try:
            compensation_ts = (
                max(
                    [
                        int(r.get("_ts") or 0)
                        for r in entry.get("records", [])
                        if isinstance(r, dict)
                    ]
                    or [0]
                )
                + 1
            )
            received_at = float(entry.get("receivedAt") or _time.time())
            await _persist_contribution_withdrawal(
                dedup_keys,
                commit_message="Compensate unconfirmed contribution promotion",
                server_ts_ms=compensation_ts,
                path_timestamp=received_at,
            )
            compensation = "withdrawal-persisted"
            await _STORAGE.remove_current_view(
                dict(storage_meta.get("paths") or {}),
                record_id=str(storage_meta.get("recordId") or "") or None,
            )
        except StorageWriteError:
            compensation = "withdrawal-failed"
        logger.error(
            json.dumps(
                {
                    "event": "contribute.promote_ledger_fail",
                    "code": exc.code,
                    "compensation": compensation,
                }
            )
        )
        raise HTTPException(
            status_code=503, detail="Promotion could not be safely finalized."
        ) from exc

    logger.info(json.dumps({"event": "contribute.promoted", "rows": len(reviewed)}))
    return JSONResponse(
        {
            "promoted": True,
            "status": "eligible",
            "rows": len(reviewed),
            "recordId": receipt.record_id,
            "primary": (
                receipt.review_url if _provider_review_enabled() else receipt.primary
            ),
            "mirrors": {} if _provider_review_enabled() else receipt.mirrors,
            "reviewMode": CONTRIBUTION_REVIEW_MODE,
        }
    )


@app.post("/v1/share")
async def share(  # ruff: ignore[too-many-branches]
    request: Request,
) -> JSONResponse:
    """Create a Global Share with optional create-once recovery semantics.

    Current browser clients create the public locator and revoke capability
    before the request, then send only ``operationId``, the locator, and
    ``SHA-256(revoke_capability)``. If the response is lost, retrying the *same*
    reviewed payload resolves to the same object instead of creating an orphan.
    The raw management capability never crosses the create-request boundary.
    """
    store_status = _require_share_store_ready()
    raw = await _read_limited_body(request, SHARE_MAX_BODY_BYTES, "Share")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Share body must be an object.")

    if SHARE_WRITE_TOKEN:
        auth = request.headers.get("authorization", "")
        provided = auth[7:] if auth.lower().startswith("bearer ") else ""
        if not provided or not secrets.compare_digest(provided, SHARE_WRITE_TOKEN):
            logger.warning(json.dumps({"event": "share.auth_fail"}))
            raise HTTPException(
                status_code=401, detail="Not authorized to create shares."
            )

    try:
        snapshot = canonicalize_share_snapshot(payload.get("snapshot"))
        fmt = validate_share_format(payload.get("format"))
    except ShareValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    ttl_days = max(1, min(_safe_int(payload.get("ttlDays"), 30), 365))
    canonical_bytes = len(
        json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )
    if canonical_bytes > SHARE_MAX_BODY_BYTES:
        raise HTTPException(
            status_code=413, detail="Canonical share payload too large."
        )

    envelope = _operation_envelope(
        request, payload, "share", max_age_ms=ttl_days * 86400 * 1000
    )
    if envelope:
        share_id, edit_hash, operation_id = envelope
        edit_token = ""  # raw revoke capability remains browser-only on create
    else:
        share_id, edit_token, operation_id = uuid.uuid4().hex, generate_edit_token(), ""
        edit_hash = hash_edit_token(edit_token)
    payload_digest = _canonical_payload_digest(
        {"snapshot": snapshot, "format": fmt, "ttlDays": ttl_days}
    )
    base_url = _share_public_base(request)

    async def _replay_if_same() -> JSONResponse | None:
        if not envelope:
            return None
        try:
            existing = await _SHARE_STORE.get(share_id)
        except ShareStoreError as exc:
            if exc.code == "EXPIRED":
                raise _share_store_http_error(exc) from exc
            raise _share_store_http_error(exc) from exc
        if existing is None:
            return None
        if (
            not secrets.compare_digest(
                str(existing.get("operation_payload_digest") or ""), payload_digest
            )
            or not secrets.compare_digest(
                str(existing.get("operation_id") or ""), operation_id
            )
            or not secrets.compare_digest(
                str(existing.get("edit_hash") or ""), edit_hash
            )
        ):
            raise HTTPException(
                status_code=409,
                detail="Operation identity was already used with different Share content.",
            )
        body = {
            "uuid": share_id,
            "url": f"{base_url}/v1/share#share={share_id}",
            "expiresAt": existing.get("expiresAt"),
            "idempotentReplay": True,
            "storage": store_status,
        }
        if edit_token:
            body["editToken"] = edit_token
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    replay = await _replay_if_same()
    if replay is not None:
        logger.info(json.dumps({"event": "share.create_replay", "format": fmt}))
        return replay

    client_ip = _client_ip(request)
    allowed, _count = await _consume_rate_limit(
        _share_rl,
        _share_rl_lock,
        client_ip,
        limit=SHARE_RATE_LIMIT_PER_HOUR,
        scope="share",
    )
    if not allowed:
        logger.warning(
            json.dumps({"event": "share.ratelimit", "ip": _mask_ip(client_ip)})
        )
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for Global Share writes.",
            headers={"Retry-After": "3600"},
        )

    now_ts = _time.time()
    expires_ts = now_ts + ttl_days * 86400
    expires_iso = _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime(expires_ts))
    entry = {
        "snapshot": snapshot,
        "format": fmt,
        "edit_hash": edit_hash,
        "bytes": canonical_bytes,
        "expiresAt_ts": expires_ts,
        "expiresAt": expires_iso,
        "transport_version": SHARE_TRANSPORT_VERSION,
        "operation_payload_digest": payload_digest if envelope else "",
        "operation_id": operation_id if envelope else "",
    }
    _sync_share_store_runtime_limits()
    try:
        await _SHARE_STORE.create(share_id, entry)
    except ShareStoreError as exc:
        # Concurrent safe retries race on the same deterministic locator. Re-read
        # and return the existing object when the reviewed payload is identical.
        if envelope and exc.code == "DUPLICATE_SHARE":
            replay = await _replay_if_same()
            if replay is not None:
                return replay
        raise _share_store_http_error(exc) from exc

    logger.info(
        json.dumps(
            {
                "event": "share.create",
                "ip": _mask_ip(client_ip),
                "bytes": canonical_bytes,
                "format": fmt,
                "ttl_days": ttl_days,
                "idempotent": bool(envelope),
            }
        )
    )
    body = {
        "uuid": share_id,
        "url": f"{base_url}/v1/share#share={share_id}",
        "expiresAt": expires_iso,
        "idempotentReplay": False,
        "storage": store_status,
    }
    if edit_token:
        body["editToken"] = edit_token
    return JSONResponse(body, headers={"Cache-Control": "no-store"})


_SHARE_LOCATOR_BODY_BYTES = 4096


def _parse_share_locator_payload(raw: bytes) -> str:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Share body must be an object.")
    share_id = payload.get("shareId")
    if not isinstance(share_id, str) or not valid_share_id(share_id):
        raise HTTPException(status_code=404, detail="Share not found or expired.")
    return share_id


async def _share_lookup_live(share_id: str) -> dict[str, Any]:
    _require_share_store_ready()
    try:
        entry = await _SHARE_STORE.get(share_id)
    except ShareStoreError as exc:
        raise _share_store_http_error(exc) from exc
    if entry is None:
        raise HTTPException(status_code=404, detail="Share not found or expired.")
    return entry


def _legacy_share_entry_allowed(entry: dict[str, Any]) -> bool:
    """Allow capability-bearing paths only for genuinely pre-generation entries.

    Missing generation metadata is the compatibility marker for objects created
    before Run 14. Unknown/tampered values fail closed. New or fixed-path-updated
    entries are generation 2 and cannot be read, probed, updated or revoked via
    ``/v1/share/{id}``.
    """
    version = entry.get("transport_version")
    return version is None or version == 1


def _require_legacy_share_entry(entry: dict[str, Any]) -> None:
    if not _legacy_share_entry_allowed(entry):
        raise HTTPException(status_code=404, detail="Share not found or expired.")


def _legacy_share_headers(entry: dict[str, Any]) -> dict[str, str]:
    expires_ts = float(entry.get("expiresAt_ts") or 0)
    sunset = (
        _time.strftime("%a, %d %b %Y %H:%M:%S GMT", _time.gmtime(expires_ts))
        if expires_ts > 0
        else ""
    )
    headers = {
        # RFC 9745 Structured Field Date: Run 14 deprecation effective
        # 2026-08-29T00:00:00Z.
        "Deprecation": "@1787961600",
        "Link": '</v1/share>; rel="successor-version"',
    }
    if sunset:
        headers["Sunset"] = sunset
    return headers


@app.get("/v1/share")
async def share_viewer() -> Response:
    """Serve a fixed-path viewer whose public capability stays in URL fragment."""
    return Response(
        content=render_share_viewer_shell("/v1/share/read"),
        status_code=200,
        media_type="text/html",
        headers={
            "Cache-Control": "private, no-store",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": (
                "camera=(), microphone=(), geolocation=(), payment=(), usb=(), browsing-topics=()"
            ),
            "X-Robots-Tag": "noindex, nofollow, noarchive",
            "Content-Security-Policy": (
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
            ),
        },
    )


@app.post("/v1/share/read")
async def share_read_fixed(request: Request) -> JSONResponse:
    """Resolve a public Share from a fixed path with its locator in the body."""
    raw = await _read_limited_body(request, _SHARE_LOCATOR_BODY_BYTES, "Share locator")
    share_id = _parse_share_locator_payload(raw)
    try:
        entry = await _share_lookup_live(share_id)
    except HTTPException as exc:
        if exc.status_code == 404:  # ruff: ignore[magic-value-comparison]
            logger.info(json.dumps({"event": "share.miss"}))
        raise
    try:
        content, _mime_type, _ext = render_share(entry["snapshot"], entry["format"])
    except ShareValidationError as exc:
        logger.error(json.dumps({"event": "share.corrupt_entry"}))
        raise HTTPException(status_code=500, detail="Stored share is invalid.") from exc
    logger.info(json.dumps({"event": "share.read", "format": entry["format"]}))
    payload: dict[str, Any] = {
        "format": entry["format"],
        "expiresAt": entry["expiresAt"],
        "filename": share_artifact_filename(entry["format"]),
        "mimeType": _mime_type,
    }
    if entry["format"] == "html":
        payload["snapshot"] = entry["snapshot"]
    else:
        payload["content"] = content
    return JSONResponse(
        payload,
        headers={
            "Cache-Control": "private, no-store",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "X-Robots-Tag": "noindex, nofollow, noarchive",
        },
    )


@app.post("/v1/share/download")
async def share_download_fixed(request: Request) -> Response:
    """Download one canonical Global Share artifact from the fixed capability-safe path."""
    raw = await _read_limited_body(request, _SHARE_LOCATOR_BODY_BYTES, "Share locator")
    share_id = _parse_share_locator_payload(raw)
    try:
        entry = await _share_lookup_live(share_id)
    except HTTPException as exc:
        if exc.status_code == 404:  # ruff: ignore[magic-value-comparison]
            logger.info(json.dumps({"event": "share.miss"}))
        raise
    try:
        content, mime_type, ext = render_share(entry["snapshot"], entry["format"])
    except ShareValidationError as exc:
        logger.error(json.dumps({"event": "share.corrupt_entry"}))
        raise HTTPException(status_code=500, detail="Stored share is invalid.") from exc
    filename = share_artifact_filename(entry["format"])
    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "Cache-Control": "private, no-store",
        "Pragma": "no-cache",
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Permissions-Policy": (
            "camera=(), microphone=(), geolocation=(), payment=(), usb=(), browsing-topics=()"
        ),
        "X-Robots-Tag": "noindex, nofollow, noarchive",
    }
    if ext == ".html":
        headers["Content-Security-Policy"] = (
            "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        )
    logger.info(json.dumps({"event": "share.download", "format": entry["format"]}))
    return Response(
        content=content, status_code=200, media_type=mime_type, headers=headers
    )


@app.post("/v1/share/status")
async def share_status_fixed(request: Request) -> Response:
    """Probe lifecycle without putting the read capability in the request path."""
    raw = await _read_limited_body(request, _SHARE_LOCATOR_BODY_BYTES, "Share locator")
    share_id = _parse_share_locator_payload(raw)
    entry = await _share_lookup_live(share_id)
    logger.info(json.dumps({"event": "share.status", "format": entry["format"]}))
    return Response(
        status_code=200,
        headers={
            "Cache-Control": "private, no-store",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "X-Robots-Tag": "noindex, nofollow, noarchive",
        },
    )


@app.post("/v1/share/update")
async def share_update_fixed(request: Request) -> JSONResponse:
    """Replace a Share using a fixed request path and private edit capability."""
    raw = await _read_limited_body(
        request, SHARE_MAX_BODY_BYTES + _SHARE_LOCATOR_BODY_BYTES, "Share"
    )
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Share body must be an object.")
    share_id = payload.get("shareId")
    if not isinstance(share_id, str) or not valid_share_id(share_id):
        raise HTTPException(status_code=404, detail="Share not found or expired.")
    entry = await _share_lookup_live(share_id)
    edit_token = request.headers.get("x-share-edit-token", "")
    if not verify_edit_token(edit_token, entry.get("edit_hash", "")):
        logger.warning(json.dumps({"event": "share.edit_auth_fail"}))
        raise HTTPException(status_code=403, detail="Invalid share edit capability.")
    try:
        snapshot = canonicalize_share_snapshot(payload.get("snapshot"))
        fmt = validate_share_format(payload.get("format"))
    except ShareValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    ttl_days = max(1, min(_safe_int(payload.get("ttlDays"), 30), 365))
    canonical_bytes = len(
        json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )
    if canonical_bytes > SHARE_MAX_BODY_BYTES:
        raise HTTPException(
            status_code=413, detail="Canonical share payload too large."
        )
    client_ip = _client_ip(request)
    allowed, _count = await _consume_rate_limit(
        _share_rl,
        _share_rl_lock,
        client_ip,
        limit=SHARE_RATE_LIMIT_PER_HOUR,
        scope="share",
    )
    if not allowed:
        logger.warning(
            json.dumps({"event": "share.ratelimit", "ip": _mask_ip(client_ip)})
        )
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for Global Share writes.",
            headers={"Retry-After": "3600"},
        )
    now_ts = _time.time()
    expires_ts = now_ts + ttl_days * 86400
    expires_iso = _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime(expires_ts))
    next_entry = {
        "snapshot": snapshot,
        "format": fmt,
        "edit_hash": entry["edit_hash"],
        "bytes": canonical_bytes,
        "expiresAt_ts": expires_ts,
        "expiresAt": expires_iso,
        "transport_version": SHARE_TRANSPORT_VERSION,
        # Updating the object consumes the create-operation digest; a later
        # replay of the original create must not silently overwrite edits.
        "operation_payload_digest": "",
    }
    try:
        await _SHARE_STORE.replace_authorized(
            share_id, hash_edit_token(edit_token), next_entry
        )
    except ShareStoreError as exc:
        raise _share_store_http_error(exc) from exc
    logger.info(
        json.dumps(
            {
                "event": "share.update",
                "ip": _mask_ip(client_ip),
                "bytes": canonical_bytes,
                "format": fmt,
                "ttl_days": ttl_days,
            }
        )
    )
    base_url = _share_public_base(request)
    return JSONResponse(
        {
            "uuid": share_id,
            "url": f"{base_url}/v1/share#share={share_id}",
            "expiresAt": expires_iso,
        }
    )


@app.post("/v1/share/revoke")
async def share_revoke_fixed(request: Request) -> JSONResponse:
    """Revoke a Share using a fixed request path and memory-only edit token."""
    raw = await _read_limited_body(request, _SHARE_LOCATOR_BODY_BYTES, "Share locator")
    share_id = _parse_share_locator_payload(raw)
    entry = await _share_lookup_live(share_id)
    edit_token = request.headers.get("x-share-edit-token", "")
    if not verify_edit_token(edit_token, entry.get("edit_hash", "")):
        logger.warning(json.dumps({"event": "share.edit_auth_fail"}))
        raise HTTPException(status_code=403, detail="Invalid share edit capability.")
    try:
        await _SHARE_STORE.delete_authorized(share_id, hash_edit_token(edit_token))
    except ShareStoreError as exc:
        raise _share_store_http_error(exc) from exc
    logger.info(json.dumps({"event": "share.revoke"}))
    return JSONResponse({"revoked": True}, headers={"Cache-Control": "no-store"})


@app.head("/v1/share/{share_id}")
async def share_head(share_id: str) -> Response:
    """Deprecate lifecycle probe for pre-generation Share objects only."""
    if not valid_share_id(share_id):
        raise HTTPException(status_code=404, detail="Share not found or expired.")
    entry = await _share_lookup_live(share_id)
    _require_legacy_share_entry(entry)
    logger.info(
        json.dumps(
            {
                "event": "share.status",
                "format": entry["format"],
                "legacy_transport": True,
            }
        )
    )
    return Response(
        status_code=200,
        headers={
            "Cache-Control": "private, no-store",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "X-Robots-Tag": "noindex, nofollow, noarchive",
            **_legacy_share_headers(entry),
        },
    )


@app.get("/v1/share/{share_id}")
async def share_get(share_id: str) -> Response:
    """Deprecate direct renderer for pre-generation Share objects only."""
    if not valid_share_id(share_id):
        raise HTTPException(status_code=404, detail="Share not found or expired.")
    try:
        entry = await _share_lookup_live(share_id)
    except HTTPException as exc:
        if exc.status_code == 404:  # ruff: ignore[magic-value-comparison]
            logger.info(json.dumps({"event": "share.miss"}))
        raise
    _require_legacy_share_entry(entry)

    try:
        content, mime_type, _ext = render_share(entry["snapshot"], entry["format"])
    except ShareValidationError as exc:
        logger.error(json.dumps({"event": "share.corrupt_entry"}))
        raise HTTPException(status_code=500, detail="Stored share is invalid.") from exc

    headers = {
        "Content-Disposition": (
            f'inline; filename="{share_artifact_filename(entry["format"])}"'
        ),
        "Cache-Control": "private, no-store",
        "Pragma": "no-cache",
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Permissions-Policy": (
            "camera=(), microphone=(), geolocation=(), payment=(), usb=(), browsing-topics=()"
        ),
        "X-Robots-Tag": "noindex, nofollow, noarchive",
        **_legacy_share_headers(entry),
    }
    if entry["format"] == "html":
        headers["Content-Security-Policy"] = (
            "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        )
    logger.info(json.dumps({"event": "share.read", "format": entry["format"]}))
    return Response(
        content=content, status_code=200, media_type=mime_type, headers=headers
    )


@app.patch("/v1/share/{share_id}")
async def share_patch(share_id: str, request: Request) -> JSONResponse:
    """Retired capability-bearing mutation path for pre-generation objects.

    Legacy public links remain readable during their bounded TTL window, but
    extending/updating them through a capability-bearing request path would
    perpetuate that transport generation and create cross-deployment races.
    Current clients must use ``POST /v1/share/update`` with ``shareId`` in the
    bounded body; that route atomically upgrades the stored generation marker.
    """
    if not valid_share_id(share_id):
        raise HTTPException(status_code=404, detail="Share not found or expired.")
    entry = await _share_lookup_live(share_id)
    _require_legacy_share_entry(entry)
    logger.info(json.dumps({"event": "share.legacy_update_retired"}))
    return JSONResponse(
        {"error": "Legacy Share update path is retired. Use POST /v1/share/update."},
        status_code=410,
        headers={"Cache-Control": "no-store", **_legacy_share_headers(entry)},
    )


@app.delete("/v1/share/{share_id}")
async def share_delete(share_id: str, request: Request) -> JSONResponse:
    """Revoke a Global Share; public read capability alone is insufficient."""
    if not valid_share_id(share_id):
        raise HTTPException(status_code=404, detail="Share not found or expired.")
    entry = await _share_lookup_live(share_id)
    _require_legacy_share_entry(entry)
    edit_token = request.headers.get("x-share-edit-token", "")
    if not verify_edit_token(edit_token, entry.get("edit_hash", "")):
        logger.warning(json.dumps({"event": "share.edit_auth_fail"}))
        raise HTTPException(status_code=403, detail="Invalid share edit capability.")
    try:
        await _SHARE_STORE.delete_authorized(share_id, hash_edit_token(edit_token))
    except ShareStoreError as exc:
        raise _share_store_http_error(exc) from exc
    logger.info(json.dumps({"event": "share.revoke", "legacy_transport": True}))
    return JSONResponse(
        {"revoked": True},
        headers={"Cache-Control": "no-store", **_legacy_share_headers(entry)},
    )


def _feedback_review_enabled() -> bool:
    return FEEDBACK_REVIEW_MODE == "provider-pr"


def _feedback_review_pipeline_ready() -> bool:
    if not _feedback_review_enabled():
        return False
    if _FEEDBACK_REVIEW_LEDGER_CONFIG_ERROR or not _FEEDBACK_REVIEW_LEDGER_READY:
        return False
    manifest = _FEEDBACK_REVIEW_LEDGER.manifest()
    if FEEDBACK_REVIEW_REQUIRE_DURABLE and not bool(manifest.get("durable")):
        return False
    if FEEDBACK_REVIEW_REQUIRE_SHARED and not (
        bool(manifest.get("shared")) and bool(manifest.get("authoritative"))
    ):
        return False
    return _STORAGE.primary is not None and _STORAGE.primary_ready()


def _is_above_thr(
    label: str,
    thr: int = 64,
) -> bool:
    return len(label) > thr


def _validate_feedback_review_payload(  # ruff: ignore[too-many-branches]
    payload: Any,
) -> dict[str, Any]:
    """Validate explicit one-Q&A maintainer feedback without silent truncation."""
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=422, detail="Feedback review body must be an object."
        )
    if payload.get("schemaVersion") != 1:
        raise HTTPException(
            status_code=422, detail="Unsupported feedback review schemaVersion."
        )
    if (
        payload.get("consentFlag") is not True
        or payload.get("consentVersion") != FEEDBACK_REVIEW_CONSENT_VERSION
    ):
        raise HTTPException(
            status_code=403, detail="Explicit feedback review permission is required."
        )
    if (
        payload.get("trainingConsentFlag") is not True
        or payload.get("trainingConsentVersion") != FEEDBACK_TRAINING_CONSENT_VERSION
    ):
        raise HTTPException(
            status_code=403, detail="Explicit feedback training permission is required."
        )
    _refuse_credentials(payload)
    _validate_feedback_lineage_fields(payload, label="feedbackReview")
    query = payload.get("query")
    answer = payload.get("answer")
    message = payload.get("message", "")
    model = payload.get("model")
    if not isinstance(model, dict):
        raise HTTPException(
            status_code=422,
            detail="Feedback review requires originating model attribution.",
        )
    model_provider = model.get("provider")
    model_name = model.get("model")
    if (
        not isinstance(model_provider, str)
        or not model_provider.strip()
        or _is_above_thr(model_provider, 128)
        or not isinstance(model_name, str)
        or not model_name.strip()
        or _is_above_thr(model_name, 512)
    ):
        raise HTTPException(
            status_code=422,
            detail="Feedback review originating model attribution is invalid.",
        )
    if not isinstance(query, str) or not query.strip():
        raise HTTPException(
            status_code=422, detail="Feedback review requires the question text."
        )
    if not isinstance(answer, str) or not answer.strip():
        raise HTTPException(
            status_code=422, detail="Feedback review requires the answer text."
        )
    if (
        len(query) > MAX_CONVERSATION_MESSAGE_CHARS
        or len(answer) > MAX_CONVERSATION_MESSAGE_CHARS
    ):
        raise HTTPException(
            status_code=422, detail="Feedback review Q&A exceeds the supported size."
        )
    if not isinstance(message, str) or len(message) > MAX_CONTRIBUTION_NOTE_CHARS:
        raise HTTPException(
            status_code=422, detail="Feedback review note exceeds the supported size."
        )
    value = payload.get("ratingValue")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise HTTPException(
            status_code=422, detail="Feedback review requires a numeric rating."
        )
    scale_min = payload.get("ratingScaleMin")
    scale_max = payload.get("ratingScaleMax")
    if (
        not isinstance(scale_min, (int, float))
        or isinstance(scale_min, bool)
        or not isinstance(scale_max, (int, float))
        or isinstance(scale_max, bool)
        or scale_min >= scale_max
        or value < scale_min
        or value > scale_max
    ):
        raise HTTPException(
            status_code=422, detail="Feedback review rating scale is invalid."
        )
    mode = payload.get("ratingMode")
    if mode not in {"quick", "panel"}:
        raise HTTPException(
            status_code=422, detail="Feedback review ratingMode must be quick or panel."
        )
    label = payload.get("ratingLabel")
    title = payload.get("ratingTitle")

    if label is not None and (not isinstance(label, str) or _is_above_thr(label, 64)):
        raise HTTPException(
            status_code=422, detail="Feedback review ratingLabel is invalid."
        )
    if title is not None and (not isinstance(title, str) or _is_above_thr(title, 128)):
        raise HTTPException(
            status_code=422, detail="Feedback review ratingTitle is invalid."
        )

    # The feedback-review contract requires model attribution, not the model's
    # transport configuration.  Canonicalize to the minimum attribution shape
    # so custom endpoint URLs, provider descriptions, or auxiliary links cannot
    # become an accidental content-exfiltration channel.  This also makes the
    # browser JSON tab and the cloud JSONL projection deterministic.
    clean = dict(payload)
    clean["model"] = {
        "id": str(model.get("id") or "")[:256] or None,
        "provider": str(model_provider).strip(),
        "model": str(model_name).strip(),
    }
    page = payload.get("page", "")
    if page is not None and not isinstance(page, str):
        raise HTTPException(status_code=422, detail="Feedback review page is invalid.")
    clean["page"] = sanitize_share_page_url(page or "")
    return clean


def _feedback_review_reference(
    entry: dict[str, Any], review: Any | None = None
) -> dict[str, Any]:
    storage = entry.get("storage") if isinstance(entry.get("storage"), dict) else {}
    raw_review = (
        storage.get("review") if isinstance(storage.get("review"), dict) else {}
    )
    paths = storage.get("paths") if isinstance(storage.get("paths"), dict) else {}
    provider = str(getattr(review, "provider", "") or raw_review.get("provider") or "")[
        :32
    ]
    review_id = str(
        getattr(review, "review_id", "") or raw_review.get("reviewId") or ""
    )[:32]
    path = str(getattr(review, "path", "") or "")
    if not path:
        target_id = str(raw_review.get("targetId") or "")
        if target_id and target_id in paths:
            path = str(paths.get(target_id) or "")
        elif len(paths) == 1:
            path = str(next(iter(paths.values())) or "")
    path = path.replace("\\", "/").replace("\r", "").replace("\n", "")[:512]
    if not path or path.startswith("/") or ".." in path.split("/"):
        path = ""
    out: dict[str, Any] = {}
    if provider:
        out["reviewProvider"] = provider
    if review_id.isdigit():
        out["reviewId"] = review_id
    if path:
        out["reviewPath"] = path
    return out


def _feedback_review_public_status(
    entry: dict[str, Any], review: Any | None = None
) -> dict[str, Any]:
    state = str(entry.get("state") or "unknown")
    review_state = str(getattr(review, "status", "") or "").lower()
    if state == "eligible":
        status = "reviewed"
    elif state == "withdrawn":
        status = "withdrawn"
    elif state in {"deleted", "expired"}:
        status = state
    elif review_state in {"closed", "rejected"}:
        status = "rejected"
    else:
        status = "in_review"
    body = {
        "status": status,
        "reviewMode": FEEDBACK_REVIEW_MODE,
        "trainingEligible": state == "eligible",
        "feedbackReview": True,
        "reviewRevision": max(
            1, int((entry.get("operation") or {}).get("reviewRevision") or 1)
        ),
        "expiresAt": (
            int(float(entry.get("expiresAt") or 0) * 1000)
            if entry.get("expiresAt")
            else None
        ),
    }
    if review is not None:
        body["reviewStatus"] = review.status
    body.update(_feedback_review_reference(entry, review))
    return body


def _feedback_review_response(
    entry: dict[str, Any],
    *,
    receipt_id: str,
    delete_token: str,
    review: Any | None,
    replay: bool = False,
    review_update: str = "",
) -> JSONResponse:
    body = {
        "accepted": True,
        "receiptId": receipt_id,
        "idempotentReplay": bool(replay),
        **_feedback_review_public_status(entry, review),
    }
    if review_update:
        body["reviewUpdate"] = review_update
    if delete_token:
        body["deleteToken"] = delete_token
    return JSONResponse(body, headers={"Cache-Control": "no-store"})


async def _authorized_feedback_review_entry(
    receipt_id: str, request: Request
) -> dict[str, Any]:
    try:
        entry = await _FEEDBACK_REVIEW_LEDGER.get(receipt_id)
    except ContributionLedgerError as exc:
        raise _contribution_ledger_http_error(exc) from exc
    if entry is None:
        raise HTTPException(
            status_code=404, detail="Feedback review receipt not found."
        )
    supplied = request.headers.get("X-Feedback-Review-Token", "")
    if not supplied or not verify_edit_token(
        supplied, str(entry.get("deleteTokenHash") or "")
    ):
        raise HTTPException(
            status_code=403, detail="Invalid feedback review management capability."
        )
    return entry


async def _ensure_feedback_provider_review(entry: dict[str, Any]):
    if not _feedback_review_enabled():
        return None
    receipt_id = str(entry.get("receiptId") or "")
    storage_hint = (
        entry.get("storage") if isinstance(entry.get("storage"), dict) else {}
    )
    if isinstance(storage_hint.get("review"), dict):
        review = await _STORAGE.get_feedback_review(
            receipt_id, review_hint=storage_hint
        )
        if review is None:
            raise StorageWriteError("REVIEW_NOT_FOUND")
        return review
    records = [row for row in entry.get("records", []) if isinstance(row, dict)]
    if not records:
        raise StorageWriteError("EMPTY_REVIEW")
    content = ("\n".join(json.dumps(r, ensure_ascii=False) for r in records)).encode(
        "utf-8"
    )
    review = await _STORAGE.open_feedback_review(
        receipt_id=receipt_id,
        content=content,
        commit_message="Open maintainer feedback review · revision 1",
        path_timestamp=float(entry.get("receivedAt") or _time.time()),
    )
    try:
        bound = await _FEEDBACK_REVIEW_LEDGER.set_pending_storage(
            receipt_id, storage=review.storage_metadata()
        )
        entry["storage"] = bound.get("storage") or review.storage_metadata()
    except ContributionLedgerError as exc:
        raise StorageWriteError("REVIEW_BIND_LEDGER", transient=True) from exc
    return review


async def _sync_feedback_review_merge(
    entry: dict[str, Any],
) -> tuple[dict[str, Any], Any | None]:
    if not _feedback_review_enabled() or str(entry.get("state") or "") != "quarantined":
        return entry, None
    review = await _ensure_feedback_provider_review(entry)
    if review is None or review.status != "merged":
        return entry, review
    try:
        claimed = await _FEEDBACK_REVIEW_LEDGER.begin_promotion(
            str(entry.get("receiptId") or "")
        )
        claim = str(claimed.get("operationClaim") or "") or None
        reviewed = await _FEEDBACK_REVIEW_LEDGER.mark_promoted(
            str(entry.get("receiptId") or ""),
            storage=review.storage_metadata(),
            claim_token=claim,
        )
        logger.info(
            json.dumps({"event": "feedback_review.merged", "provider": review.provider})
        )
        return reviewed, review
    except ContributionLedgerError:
        current = await _FEEDBACK_REVIEW_LEDGER.get(str(entry.get("receiptId") or ""))
        if current is not None and str(current.get("state") or "") == "eligible":
            return current, review
        raise


@app.post("/v1/feedback/review")
async def create_feedback_review(request: Request) -> JSONResponse:
    """Create one explicit content-bearing maintainer feedback review."""
    if not _feedback_review_pipeline_ready():
        raise HTTPException(
            status_code=503, detail="Feedback review workflow is unavailable."
        )
    raw = await _read_limited_body(
        request, FEEDBACK_REVIEW_MAX_BODY_BYTES, "Feedback review"
    )
    try:
        payload = _validate_feedback_review_payload(json.loads(raw))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body.") from exc
    envelope = _operation_envelope(
        request,
        payload,
        "feedback-review",
        max_age_ms=FEEDBACK_REVIEW_TTL_SECONDS * 1000,
    )
    if envelope:
        receipt_id, delete_hash, operation_id = envelope
        delete_token = ""
    else:
        receipt_id, delete_token, operation_id = (
            uuid.uuid4().hex,
            generate_edit_token(),
            "",
        )
        delete_hash = hash_edit_token(delete_token)
    payload_digest = _canonical_payload_digest(payload)

    if envelope:
        try:
            existing = await _FEEDBACK_REVIEW_LEDGER.get(receipt_id)
        except ContributionLedgerError as exc:
            raise _contribution_ledger_http_error(exc) from exc
        if existing is not None:
            op = (
                existing.get("operation")
                if isinstance(existing.get("operation"), dict)
                else {}
            )
            if not (
                secrets.compare_digest(
                    str(op.get("payloadDigest") or ""), payload_digest
                )
                and secrets.compare_digest(
                    str(op.get("operationId") or ""), operation_id
                )
                and secrets.compare_digest(
                    str(existing.get("deleteTokenHash") or ""), delete_hash
                )
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Feedback review operation identity was reused with different content.",
                )
            review = await _ensure_feedback_provider_review(existing)
            return _feedback_review_response(
                existing,
                receipt_id=receipt_id,
                delete_token=delete_token,
                review=review,
                replay=True,
                review_update="unchanged",
            )

    client_ip = _client_ip(request)
    allowed, _count = await _consume_rate_limit(
        _feedback_review_rl,
        _feedback_review_rl_lock,
        client_ip,
        limit=FEEDBACK_REVIEW_RATE_LIMIT_PER_HOUR,
        scope="feedback-review",
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for feedback reviews.",
            headers={"Retry-After": "3600"},
        )

    server_ts_ms = int(_time.time() * 1000)
    record = normalize_feedback_review_record(
        payload, server_ts_ms=server_ts_ms, receipt_id=receipt_id
    )
    encoded = json.dumps(record, ensure_ascii=False).encode("utf-8")
    entry = {
        "receiptId": receipt_id,
        "kind": "feedback-review",
        "state": "quarantined",
        "records": [record],
        "bytes": len(encoded),
        "deleteTokenHash": delete_hash,
        "expiresAt": _time.time() + FEEDBACK_REVIEW_TTL_SECONDS,
        "receivedAt": _time.time(),
        "dedupKeys": [str(record.get("_dedup_key") or "")],
        "storage": {},
        "withdrawalStorage": {},
        "currentViewRemoval": {},
        "lastError": "",
        "operation": {
            "payloadDigest": payload_digest,
            "operationId": operation_id,
            "reviewRevision": 1,
        },
        "rowCount": 1,
    }
    try:
        await _FEEDBACK_REVIEW_LEDGER.create(entry)
    except ContributionLedgerError as exc:
        raise _contribution_ledger_http_error(exc) from exc
    try:
        review = await _ensure_feedback_provider_review(entry)
    except StorageWriteError as exc:
        logger.error(
            json.dumps({"event": "feedback_review.open_fail", "code": exc.code})
        )
        raise HTTPException(
            status_code=503,
            detail="Feedback was accepted into review lifecycle but its repository review could not be opened. Retry the same action.",
        ) from exc
    logger.info(
        json.dumps({"event": "feedback_review.opened", "provider": review.provider})
    )
    return _feedback_review_response(
        entry, receipt_id=receipt_id, delete_token=delete_token, review=review
    )


@app.put("/v1/feedback/review/{receipt_id}")
@_one_change_at_a_time
async def update_feedback_review(receipt_id: str, request: Request) -> JSONResponse:
    """Update one open feedback review; identical content is a no-op."""
    entry = await _authorized_feedback_review_entry(receipt_id, request)
    if str(entry.get("state") or "") == "quarantined":
        try:
            entry, current_review = await _sync_feedback_review_merge(entry)
        except (StorageWriteError, ContributionLedgerError) as exc:
            raise HTTPException(
                status_code=503, detail="Feedback review state could not be refreshed."
            ) from exc
    else:
        current_review = None
    if str(entry.get("state") or "") != "quarantined":
        raise HTTPException(
            status_code=409, detail="Feedback review is no longer open for updates."
        )
    if current_review is not None and current_review.status in {"closed", "rejected"}:
        raise HTTPException(
            status_code=409, detail="Feedback review was closed and cannot be updated."
        )
    raw = await _read_limited_body(
        request, FEEDBACK_REVIEW_MAX_BODY_BYTES, "Feedback review"
    )
    try:
        payload = _validate_feedback_review_payload(json.loads(raw))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body.") from exc
    digest = _canonical_payload_digest(payload)
    operation = (
        entry.get("operation") if isinstance(entry.get("operation"), dict) else {}
    )
    if str(operation.get("payloadDigest") or "") and secrets.compare_digest(
        str(operation.get("payloadDigest") or ""), digest
    ):
        review = current_review or await _ensure_feedback_provider_review(entry)
        return _feedback_review_response(
            entry,
            receipt_id=receipt_id,
            delete_token="",
            review=review,
            replay=True,
            review_update="unchanged",
        )
    record = normalize_feedback_review_record(
        payload, server_ts_ms=int(_time.time() * 1000), receipt_id=receipt_id
    )
    encoded = json.dumps(record, ensure_ascii=False).encode("utf-8")
    next_revision = _next_review_revision(operation)
    allowed, _count = await _consume_rate_limit(
        _feedback_review_update_rl,
        _feedback_review_update_rl_lock,
        _client_ip(request),
        limit=FEEDBACK_REVIEW_UPDATE_RATE_LIMIT_PER_HOUR,
        scope="feedback-review-update",
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded.",
            headers={"Retry-After": "3600"},
        )
    try:
        review = await _STORAGE.update_feedback_review(
            receipt_id=receipt_id,
            content=encoded,
            commit_message=f"Update maintainer feedback review · revision {next_revision}",
            path_timestamp=float(entry.get("receivedAt") or _time.time()),
            review_hint=(
                entry.get("storage") if isinstance(entry.get("storage"), dict) else None
            ),
        )
    except StorageWriteError as exc:
        if exc.code in {"REVIEW_CLOSED", "REVIEW_MERGED", "REVIEW_NOT_FOUND"}:
            raise HTTPException(
                status_code=409, detail="Feedback review is no longer open for updates."
            ) from exc
        raise HTTPException(
            status_code=503, detail="Feedback review could not be updated safely."
        ) from exc
    try:
        updated = await _FEEDBACK_REVIEW_LEDGER.replace_pending_payload(
            receipt_id,
            records=[record],
            byte_count=len(encoded),
            dedup_keys=[str(record.get("_dedup_key") or "")],
            payload_digest=digest,
            row_count=1,
            storage=review.storage_metadata(),
        )
    except ContributionLedgerError as exc:
        raise _contribution_ledger_http_error(exc) from exc
    logger.info(
        json.dumps(
            {
                "event": "feedback_review.updated",
                "revision": next_revision,
                "provider": review.provider,
            }
        )
    )
    return _feedback_review_response(
        updated,
        receipt_id=receipt_id,
        delete_token="",
        review=review,
        review_update="updated",
    )


@app.get("/v1/feedback/review/{receipt_id}")
async def feedback_review_status(  # ruff: ignore[undocumented-public-function]
    receipt_id: str,
    request: Request,
) -> JSONResponse:
    entry = await _authorized_feedback_review_entry(receipt_id, request)
    review = None
    if str(entry.get("state") or "") == "quarantined" and _feedback_review_enabled():
        try:
            entry, review = await _sync_feedback_review_merge(entry)
        except (StorageWriteError, ContributionLedgerError) as exc:
            logger.warning(
                json.dumps(
                    {
                        "event": "feedback_review.status_fail",
                        "error_type": type(exc).__name__,
                    }
                )
            )
    return JSONResponse(
        _feedback_review_public_status(entry, review),
        headers={"Cache-Control": "no-store"},
    )


@app.delete("/v1/feedback/review/{receipt_id}")
async def withdraw_feedback_review(receipt_id: str, request: Request) -> JSONResponse:
    """Withdraw pending or merged maintainer feedback using participant authority."""
    entry = await _authorized_feedback_review_entry(receipt_id, request)
    state = str(entry.get("state") or "")
    if state == "quarantined":
        try:
            entry, review = await _sync_feedback_review_merge(entry)
            state = str(entry.get("state") or "")
        except (StorageWriteError, ContributionLedgerError) as exc:
            raise HTTPException(
                status_code=503, detail="Feedback review state could not be refreshed."
            ) from exc
        if state == "quarantined":
            if review is not None and review.status not in {"closed", "rejected"}:
                try:
                    await _STORAGE.close_feedback_review(
                        receipt_id,
                        review_hint=(
                            entry.get("storage")
                            if isinstance(entry.get("storage"), dict)
                            else None
                        ),
                    )
                except StorageWriteError as exc:
                    raise HTTPException(
                        status_code=503,
                        detail="Feedback review could not be closed safely.",
                    ) from exc
            try:
                deleted = await _FEEDBACK_REVIEW_LEDGER.delete_pending(receipt_id)
            except ContributionLedgerError as exc:
                raise _contribution_ledger_http_error(exc) from exc
            logger.info(json.dumps({"event": "feedback_review.withdrawn_pending"}))
            body = _feedback_review_public_status(deleted, review)
            body["status"] = "withdrawn"
            return JSONResponse(body, headers={"Cache-Control": "no-store"})
    if state in {"deleted", "withdrawn"}:
        body = _feedback_review_public_status(entry, None)
        body["status"] = "withdrawn"
        return JSONResponse(body, headers={"Cache-Control": "no-store"})
    if state == "expired":
        raise HTTPException(status_code=410, detail="Feedback review receipt expired.")
    if state not in {"eligible", "promotion_uncertain", "withdrawal_uncertain"}:
        raise HTTPException(
            status_code=409,
            detail="Feedback review cannot be withdrawn in its current state.",
        )
    try:
        claimed = await _FEEDBACK_REVIEW_LEDGER.begin_withdrawal(receipt_id)
        claim = str(claimed.get("operationClaim") or "") or None
    except ContributionLedgerError as exc:
        raise _contribution_ledger_http_error(exc) from exc
    storage = claimed.get("storage") if isinstance(claimed.get("storage"), dict) else {}
    removal = await _STORAGE.remove_current_view(
        dict(storage.get("paths") or {}),
        record_id=str(storage.get("recordId") or "") or None,
    )
    try:
        withdrawn = await _FEEDBACK_REVIEW_LEDGER.mark_withdrawn(
            receipt_id,
            withdrawal_storage={},
            current_view_removal=removal,
            claim_token=claim,
        )
    except ContributionLedgerError as exc:
        raise HTTPException(
            status_code=503,
            detail="Feedback removal completed but lifecycle confirmation failed.",
        ) from exc
    logger.info(json.dumps({"event": "feedback_review.withdrawn_reviewed"}))
    body = _feedback_review_public_status(withdrawn, None)
    body["status"] = "withdrawn"
    body["currentViewRemoval"] = removal
    return JSONResponse(body, status_code=202, headers={"Cache-Control": "no-store"})


async def _page_feedback_dispatch(request: Request, raw: bytes) -> JSONResponse:
    """Validate and persist one current generic page-feedback request."""
    try:
        validated_payload = decode_page_feedback_request(raw)
        validated_payload = PAGE_FEEDBACK_SERVICE.validate_request(validated_payload)
    except PageFeedbackValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    request_hash = page_feedback_request_hash(validated_payload)
    allowed, _count = await _consume_page_feedback_rate(
        request, request_hash=request_hash
    )
    if not allowed:
        logger.warning(json.dumps({"event": "page_feedback.ratelimit"}))
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for page feedback submissions.",
            headers={"Retry-After": "3600"},
        )
    try:
        receipt = await PAGE_FEEDBACK_SERVICE.submit(
            validated_payload, http_client=_http_client
        )
    except PageFeedbackValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PageFeedbackConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except PageFeedbackServiceUnavailable as exc:
        logger.error(
            json.dumps(
                {
                    "event": "page_feedback.storage_unavailable",
                    "code": str(getattr(exc, "code", "unavailable")),
                }
            )
        )
        raise HTTPException(
            status_code=503, detail="Page feedback storage is temporarily unavailable."
        ) from exc
    except Exception as exc:  # pragma: no cover - defensive provider boundary
        logger.exception("Generic page feedback submission failed")
        raise HTTPException(
            status_code=503, detail="Page feedback could not be accepted safely."
        ) from exc

    logger.info(
        json.dumps(
            {
                "event": "page_feedback.accepted",
                "provider": receipt.get("provider", ""),
                "replay": receipt.get("status") == "replay",
                "mirror_degraded": sum(
                    1
                    for value in (receipt.get("mirrors") or {}).values()
                    if value != "ok"
                ),
            }
        )
    )
    return JSONResponse(receipt, status_code=202, headers={"Cache-Control": "no-store"})


@app.post("/v1/feedback")
async def feedback(request: Request) -> JSONResponse:
    """Accept only ``page.feedback-request.v2`` generic page feedback."""
    raw = await _read_limited_body(
        request, PAGE_FEEDBACK_MAX_BODY_BYTES, "Page feedback"
    )
    return await _page_feedback_dispatch(request, raw)


# -----------------------------------------------------------------------------
# Route capability classes
# -----------------------------------------------------------------------------


def _classes(route_class: str, *routes: tuple[str, str]) -> dict[tuple[str, str], str]:
    return dict.fromkeys(routes, route_class)


#: Every route this application serves, mapped to its capability class
#: (``_utils._site_profiles.ROUTE_CLASSES``). The check below stops startup
#: when a route is missing here or an entry is no longer served, so no
#: endpoint can be added without deciding who may call it.
ROUTE_CAPABILITY_CLASSES: dict[tuple[str, str], str] = {
    **_classes(
        "public",
        ("GET", "/"),
        ("HEAD", "/"),
        ("GET", "/health"),
        ("HEAD", "/health"),
    ),
    **_classes(
        "owner",
        ("GET", "/admin/paid-access"),
        ("POST", "/admin/paid-access"),
        ("GET", "/admin/settings-report"),
    ),
    **_classes("discovery", ("GET", "/v1/resource-capabilities")),
    **_classes(
        "chat",
        ("POST", "/v1/chat/completions"),
        ("GET", "/v1/own-key/models"),
        ("POST", "/v1/own-key/image"),
        ("POST", "/v1/own-key/speech"),
        ("POST", "/v1/own-key/video"),
        ("GET", "/v1/own-key/video/{job}"),
        ("DELETE", "/v1/own-key/video/{job}"),
    ),
    **_classes(
        "share",
        ("POST", "/v1/share"),
        ("GET", "/v1/share"),
        ("POST", "/v1/share/read"),
        ("POST", "/v1/share/download"),
        ("POST", "/v1/share/status"),
        ("POST", "/v1/share/update"),
        ("POST", "/v1/share/revoke"),
        ("HEAD", "/v1/share/{share_id}"),
        ("GET", "/v1/share/{share_id}"),
        ("PATCH", "/v1/share/{share_id}"),
        ("DELETE", "/v1/share/{share_id}"),
    ),
    # Assistant record workflows: contributions and the opt-in, content-bearing
    # review of assistant answers (/v1/feedback/review), which the assistant
    # derives from its contribute endpoint. Page feedback is POST /v1/feedback.
    **_classes(
        "contribute",
        ("POST", "/v1/contribute"),
        ("PUT", "/v1/contribute/{receipt_id}"),
        ("GET", "/v1/contribute/{receipt_id}"),
        ("DELETE", "/v1/contribute/{receipt_id}"),
        ("POST", "/v1/contribute/{receipt_id}/promote"),
        ("POST", "/v1/feedback/review"),
        ("PUT", "/v1/feedback/review/{receipt_id}"),
        ("GET", "/v1/feedback/review/{receipt_id}"),
        ("DELETE", "/v1/feedback/review/{receipt_id}"),
    ),
    **_classes(
        "learn_generation",
        ("POST", "/v1/image"),
        ("POST", "/v1/artifacts/provider-output"),
        ("POST", "/v1/artifacts/provider-output/cancel"),
        ("POST", "/v1/artifacts/zip-edit"),
        ("POST", "/v1/audio"),
        ("GET", "/v1/audio/{generation_id}"),
        ("POST", "/v1/audio/{generation_id}/cancel"),
        ("GET", "/v1/generated-artifacts/{artifact_id}"),
        ("POST", "/v1/document"),
        ("POST", "/v1/video"),
        ("GET", "/v1/video"),
        ("GET", "/v1/video/{generation_id}"),
        *(
            ("POST", f"/v1/video/{{generation_id}}/{action}")
            for action in ("cancel", "retry", "archive", "restore")
        ),
    ),
    **_classes(
        "learn_publication",
        ("GET", "/v1/learn"),
        ("POST", "/v1/learn"),
    ),
    **_classes("feedback", ("POST", "/v1/feedback")),
}


def _served_routes(routes: Any) -> set[tuple[str, str]]:
    """Return ``(METHOD, path)`` for every HTTP route of *routes*."""
    served: set[tuple[str, str]] = set()
    for route in routes:
        for method in getattr(route, "methods", None) or ():
            served.add((method, route.path))
    return served


try:
    check_route_classes(_served_routes(app.routes), ROUTE_CAPABILITY_CLASSES)
except SiteProfileError as exc:
    raise RuntimeError(f"AI proxy [ROUTE_CLASSES_INVALID]: {exc}") from None
