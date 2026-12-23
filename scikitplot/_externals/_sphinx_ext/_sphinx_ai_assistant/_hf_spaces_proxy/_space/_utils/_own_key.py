# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
A reader's own key: ask a known provider on the reader's account.

The site pays for its own models, so it may pause them or limit them. A reader
who has an account at a provider can use that instead: the browser sends the
provider's name and the key as two request headers, and the proxy passes the
question on to that provider, with that key.

Notes
-----
**User note** -- The key is used for the one request it came with. It is not
stored, not logged, not part of any answer, and goes to the named provider
only. Requests with an own key do not use the site's budget, so they also work
while the site's real models are paused.

**Developer note** -- The providers are a fixed table (:data:`PROVIDERS`). An
address from the browser would make this proxy a relay to any host, its own
network included. Every entry speaks the same OpenAI-compatible protocol, so a
new provider is one line here, with the page that documents it.

**Developer note** -- Alibaba (Qwen) is not here: its address holds the
reader's own workspace id. Its models are at OpenRouter and other hosts.

**Developer note** -- What a provider answers to one reader's key says nothing
about the next reader's. The refusals made here therefore have no ``scope``
and are never remembered (see :mod:`._availability`).

References
----------
.. [1] https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk
.. [2] https://ai.google.dev/gemini-api/docs/openai
.. [3] https://developers.openai.com/api/reference/resources/chat
.. [4] https://docs.mistral.ai/resources/migration-guides
.. [5] https://api-docs.deepseek.com/
.. [6] https://platform.kimi.ai/docs/api/overview.md
.. [7] https://openrouter.ai/docs/guides/features/compatibility
.. [8] https://docs.x.ai/docs/api-reference
.. [9] https://docs.z.ai/api-reference/introduction
.. [10] https://platform.minimax.io/docs/api-reference/text-openai-api
.. [11] https://console.groq.com/docs/openai
.. [12] https://inference-docs.cerebras.ai/resources/openai
.. [13] https://docs.together.ai/docs/openai-api-compatibility
.. [14] https://docs.fireworks.ai/tools-sdks/openai-compatibility
.. [15] https://docs.ollama.com/openai
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ._availability import Refusal, classify_refusal
from ._backend_model_catalog import models_url, parse_model_ids
from ._model_endpoints import ModelEndpoint

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "ENDPOINT_PREFIX",
    "KEY_HEADER",
    "PROVIDERS",
    "PROVIDER_HEADER",
    "OwnKeyError",
    "OwnKeyProvider",
    "models_request",
    "own_endpoint",
    "own_models",
    "own_payload",
    "own_refusal",
    "public_providers",
]

#: Request header with the provider's id.
PROVIDER_HEADER = "X-Model-Provider"
#: Request header with the reader's key.
KEY_HEADER = "X-Model-Key"
#: Endpoint ids made here begin with this; no configured one can (``_``).
ENDPOINT_PREFIX = "own_key_"
#: Most models listed for one key. Routers offer several hundred.
MAX_OWN_MODELS = 1000
#: The shortest answer limit sent. Reasoning counts towards a provider's limit;
#: the site's short one, which protects the site's budget, would leave no room
#: for the answer. It is a limit: only what is written is billed.
MIN_TOKEN_LIMIT = 8000

# A header value is printable ASCII; nothing else is a key.
_KEY = re.compile(r"[!-~]{8,512}")


@dataclass(frozen=True)
class OwnKeyProvider:
    """
    One provider that readers may use with their own key.

    Parameters
    ----------
    id : str
        What the browser sends in :data:`PROVIDER_HEADER`.
    name : str
        The provider's name for readers.
    url : str
        Its OpenAI-compatible chat address, ending in ``/chat/completions``.
    keys_url : str
        Where a reader gets a key.
    limit_field : str
        Name of the field that limits the length of an answer.
    list_headers : tuple of (str, str)
        Headers for its model list besides the bearer key. ``{key}`` stands
        for the key.
    list_params : tuple of (str, str)
        Query of its model list.
    """

    id: str
    name: str
    url: str
    keys_url: str
    limit_field: str = "max_tokens"
    list_headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    list_params: tuple[tuple[str, str], ...] = ()


#: The known providers, in the order readers see them.
PROVIDERS: dict[str, OwnKeyProvider] = {
    provider.id: provider
    for provider in (
        OwnKeyProvider(
            "anthropic",
            "Anthropic (Claude)",
            "https://api.anthropic.com/v1/chat/completions",
            "https://platform.claude.com/settings/keys",
            # The list is a part of the native API, which has its own headers.
            list_headers=(
                ("x-api-key", "{key}"),
                ("anthropic-version", "2023-06-01"),
            ),
            list_params=(("limit", "1000"),),
        ),
        OwnKeyProvider(
            "gemini",
            "Google Gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "https://aistudio.google.com/apikey",
        ),
        OwnKeyProvider(
            "openai",
            "OpenAI",
            "https://api.openai.com/v1/chat/completions",
            "https://platform.openai.com/api-keys",
            # "max_tokens" is deprecated, and reasoning models reject it.
            limit_field="max_completion_tokens",
        ),
        OwnKeyProvider(
            "mistral",
            "Mistral",
            "https://api.mistral.ai/v1/chat/completions",
            "https://console.mistral.ai/api-keys",
        ),
        OwnKeyProvider(
            "deepseek",
            "DeepSeek",
            "https://api.deepseek.com/chat/completions",
            "https://platform.deepseek.com/api_keys",
        ),
        OwnKeyProvider(
            "moonshot",
            "Moonshot (Kimi)",
            "https://api.moonshot.ai/v1/chat/completions",
            "https://platform.kimi.ai/console/api-keys",
        ),
        OwnKeyProvider(
            "xai",
            "xAI (Grok)",
            "https://api.x.ai/v1/chat/completions",
            "https://x.ai/api",
        ),
        OwnKeyProvider(
            "zai",
            "Z.ai (GLM)",
            "https://api.z.ai/api/paas/v4/chat/completions",
            "https://docs.z.ai/guides/overview/quick-start",
        ),
        OwnKeyProvider(
            "minimax",
            "MiniMax",
            "https://api.minimax.io/v1/chat/completions",
            "https://platform.minimax.io/docs/api-reference/text-openai-api",
        ),
        OwnKeyProvider(
            "openrouter",
            "OpenRouter",
            "https://openrouter.ai/api/v1/chat/completions",
            "https://openrouter.ai/settings/keys",
        ),
        OwnKeyProvider(
            "huggingface",
            "Hugging Face",
            "https://router.huggingface.co/v1/chat/completions",
            "https://huggingface.co/settings/tokens",
        ),
        OwnKeyProvider(
            "nebius",
            "Nebius",
            "https://api.tokenfactory.nebius.com/v1/chat/completions",
            "https://tokenfactory.nebius.com/",
        ),
        OwnKeyProvider(
            "groq",
            "Groq",
            "https://api.groq.com/openai/v1/chat/completions",
            "https://console.groq.com/keys",
            limit_field="max_completion_tokens",
        ),
        OwnKeyProvider(
            "cerebras",
            "Cerebras",
            "https://api.cerebras.ai/v1/chat/completions",
            "https://cloud.cerebras.ai/",
            limit_field="max_completion_tokens",
        ),
        OwnKeyProvider(
            "together",
            "Together AI",
            "https://api.together.ai/v1/chat/completions",
            "https://docs.together.ai/docs/administration/api-keys",
        ),
        OwnKeyProvider(
            "fireworks",
            "Fireworks AI",
            "https://api.fireworks.ai/inference/v1/chat/completions",
            "https://app.fireworks.ai/api-keys",
        ),
        OwnKeyProvider(
            "ollama",
            "Ollama Cloud",
            "https://ollama.com/v1/chat/completions",
            "https://ollama.com/settings/keys",
        ),
    )
}


class OwnKeyError(ValueError):
    """The two headers do not name a known provider and a usable key."""


def _asked(headers: Mapping[str, str]) -> tuple[OwnKeyProvider, str] | None:
    """Return the provider and key of a request, or None without either."""
    name = (headers.get(PROVIDER_HEADER) or "").strip()
    key = (headers.get(KEY_HEADER) or "").strip()
    if not name and not key:
        return None
    provider = PROVIDERS.get(name)
    if provider is None:
        raise OwnKeyError("This provider is not known here.")
    if not _KEY.fullmatch(key):
        raise OwnKeyError("The key is empty or has characters that no key has.")
    return provider, key


def own_endpoint(
    headers: Mapping[str, str], *, timeout_s: float
) -> ModelEndpoint | None:
    """
    Return the endpoint a request brings its own key for.

    Parameters
    ----------
    headers : mapping of str to str
        The request headers, looked up without regard to case.
    timeout_s : float
        Read timeout.

    Returns
    -------
    ModelEndpoint or None
        None when the request has neither header. The endpoint accepts every
        model id: the provider knows what the key may use.

    Raises
    ------
    OwnKeyError
        If only one header is there, the provider is unknown, or the key
        cannot be one. The message never holds the key.
    """
    asked = _asked(headers)
    if asked is None:
        return None
    provider, key = asked
    return ModelEndpoint(
        id=ENDPOINT_PREFIX + provider.id,
        provider=provider.id,
        url=provider.url,
        timeout_s=timeout_s,
        token=key,
        label=provider.name,
        any_model=True,
    )


def own_payload(body: bytes, endpoint: ModelEndpoint) -> bytes:
    """
    Fit a chat request to the provider of *endpoint*.

    Parameters
    ----------
    body : bytes
        The encoded OpenAI-compatible request.
    endpoint : ModelEndpoint
        From :func:`own_endpoint`.

    Returns
    -------
    bytes
        The request with this provider's name for the answer limit, and a
        limit of at least :data:`MIN_TOKEN_LIMIT`.
    """
    payload = json.loads(body)
    limit = max(int(payload.pop("max_tokens")), MIN_TOKEN_LIMIT)
    payload[PROVIDERS[endpoint.provider].limit_field] = limit
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def models_request(
    endpoint: ModelEndpoint,
) -> tuple[str, dict[str, str], dict[str, str]]:
    """
    Return how to ask which models a key may use.

    Parameters
    ----------
    endpoint : ModelEndpoint
        From :func:`own_endpoint`.

    Returns
    -------
    tuple of (str, dict, dict)
        Address, headers and query.
    """
    provider = PROVIDERS[endpoint.provider]
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {endpoint.token}",
        **{
            name: value.replace("{key}", endpoint.token)
            for name, value in provider.list_headers
        },
    }
    return str(models_url(endpoint.url)), headers, dict(provider.list_params)


def own_models(payload: Any) -> list[str]:
    """
    Return the model ids of a provider's list, as a chat request names them.

    Parameters
    ----------
    payload : object
        The decoded answer.

    Returns
    -------
    list of str
        At most :data:`MAX_OWN_MODELS`, without repeats.

    Raises
    ------
    TypeError
        If the answer is not a model list.

    Examples
    --------
    >>> own_models({"data": [{"id": "models/gemini-x"}, {"id": "gpt-x"}]})
    ['gemini-x', 'gpt-x']
    >>> own_models([{"id": "org/chat"}])
    ['org/chat']
    """
    # Together sends the bare list.
    if isinstance(payload, list):
        payload = {"data": payload}
    ids = parse_model_ids(payload, max_models=MAX_OWN_MODELS)
    # Gemini lists "models/<id>" and takes "<id>".
    return list(dict.fromkeys(i.removeprefix("models/") for i in ids))


def own_refusal(status: int, body: bytes = b"") -> Refusal:
    """
    Classify a refusal of the reader's key.

    Parameters
    ----------
    status : int
        The provider's HTTP status.
    body : bytes, optional
        The start of its body; only known marks in it are looked for.

    Returns
    -------
    Refusal
        Without ``scope``: it concerns this reader only.

    Examples
    --------
    >>> own_refusal(401).code, own_refusal(401).scope
    ('OWN_KEY_REJECTED', None)
    >>> own_refusal(429, b'{"error": {"code": "insufficient_quota"}}').code
    'OWN_KEY_OUT_OF_CREDIT'
    """
    marks = body.lower()
    if status == 402 or (  # noqa: PLR2004
        status == 429 and b"insufficient_quota" in marks  # noqa: PLR2004
    ):
        return Refusal("OWN_KEY_OUT_OF_CREDIT")
    # Gemini answers 400 to a wrong key.
    if (
        status in {401, 403}
        or b"api key not valid" in marks
        or b"api_key_invalid" in marks
    ):
        return Refusal("OWN_KEY_REJECTED")
    refusal = classify_refusal(status, body)
    if refusal.code == "UPSTREAM_MODEL_NOT_AVAILABLE":
        return Refusal("OWN_KEY_MODEL_NOT_AVAILABLE")
    return Refusal(refusal.code)


def public_providers() -> list[dict[str, str]]:
    """
    Return the providers as the browser may see them.

    Returns
    -------
    list of dict
        ``id``, ``name`` and ``keys_url`` of each, in order.
    """
    return [
        {"id": p.id, "name": p.name, "keys_url": p.keys_url} for p in PROVIDERS.values()
    ]
