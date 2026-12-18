# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_endpoint.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Sphinx-free validation of the ``endpoint`` runtime: one proxy, public values.

With ``ai_learn_runtime = "endpoint"`` the Learn pages talk to one AI proxy
without the AI Assistant panel. The site names the proxy's base URL and,
optionally, the model ids it routes; the browser script
``_static/endpoint-runtime.js`` publishes the same model and endpoint bridges
the Learn studios already read from the assistant.

Notes
-----
**User note.** Provider keys (Nebius, OpenAI, Hugging Face) are secrets of the
proxy deployment, never of ``conf.py``: everything validated here is written
into every page. A URL with credentials, a query or a fragment is refused, and
so is a setting whose name reads as a credential.

**Developer note.** Error messages never repeat a rejected value, so a pasted
key cannot reach a CI log. :func:`page_script` escapes the JSON for an inline
``<script>`` element.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from urllib.parse import urlsplit

__all__ = [
    "ENDPOINT_CONTRACT",
    "MAX_ENDPOINT_MODELS",
    "RUNTIMES",
    "EndpointError",
    "normalize_endpoint",
    "page_script",
]

#: Contract of the object ``page_script`` publishes as
#: ``window.AI_LEARN_ENDPOINT_CONFIG``.
ENDPOINT_CONTRACT = "ai-learn-endpoint-v1"
#: Accepted ``ai_learn_runtime`` values: no requests, the AI Assistant as the
#: model authority, or one proxy named by ``ai_learn_endpoint``.
RUNTIMES = ("none", "assistant", "endpoint")
#: Most model ids one site lists; every entry is serialised into every page.
MAX_ENDPOINT_MODELS = 32
_MAX_URL = 2048
_FIRST_PRINTABLE = 32  # control characters are below this code point
_KEYS = frozenset({"base", "models", "stub_models"})
_MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}")
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_CREDENTIAL_WORDS = frozenset(
    {
        "key",
        "apikey",
        "token",
        "secret",
        "password",
        "credential",
        "credentials",
        "bearer",
    }
)
#: Characters a JSON string may hold that would end or confuse an inline script.
_SCRIPT_ESCAPES = {
    "<": "\\u003c",
    ">": "\\u003e",
    "&": "\\u0026",
    "\u2028": "\\u2028",
    "\u2029": "\\u2029",
}


class EndpointError(ValueError):
    """Raised for an invalid ``ai_learn_endpoint``; the message never echoes a value."""


def _names_a_credential(key: object) -> bool:
    """Return whether a setting name reads as a credential (``api_key``, ``hf_token``)."""
    return any(
        part in _CREDENTIAL_WORDS for part in re.split(r"[_\-]+", str(key).lower())
    )


def _base(value: object) -> str:
    """Validate and normalise the proxy base URL; ``""`` stays ``""``."""
    if not isinstance(value, str):
        raise EndpointError("ai_learn_endpoint['base'] must be a string")
    value = value.strip()
    if not value:
        return ""
    where = "ai_learn_endpoint['base']"
    if len(value) > _MAX_URL or any(
        ch.isspace() or ord(ch) < _FIRST_PRINTABLE for ch in value
    ):
        raise EndpointError(f"{where} is too long or contains whitespace")
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018 -- raises ValueError for a malformed port
    except ValueError:
        raise EndpointError(f"{where} is not a valid URL") from None
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if parts.username is not None or parts.password is not None:
        raise EndpointError(
            f"{where} must not carry credentials: keep keys on the proxy as server secrets"
        )
    if parts.query or parts.fragment:
        raise EndpointError(f"{where} must not have a query or fragment")
    if (
        not host
        or scheme not in ("https", "http")
        or (scheme == "http" and host not in _LOOPBACK_HOSTS)
    ):
        raise EndpointError(
            f"{where} must be an https:// URL (http:// only for localhost or 127.0.0.1)"
        )
    path = parts.path.rstrip("/")
    if path == "/v1" or "/v1/" in path + "/":
        raise EndpointError(
            f"{where} must be the proxy's base URL, not a route: drop '/v1/...'"
        )
    return f"{scheme}://{parts.netloc.lower()}{path}"


def _models(value: object) -> list[str]:
    """Validate the model ids the proxy routes; order kept, duplicates refused."""
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(m, str) for m in value
    ):
        raise EndpointError("ai_learn_endpoint['models'] must be a list of strings")
    if len(value) > MAX_ENDPOINT_MODELS:
        raise EndpointError(
            f"ai_learn_endpoint['models'] lists more than {MAX_ENDPOINT_MODELS} models"
        )
    models: list[str] = []
    for index, raw in enumerate(value):
        model = raw.strip()
        if not _MODEL_RE.fullmatch(model):
            raise EndpointError(
                f"ai_learn_endpoint['models'][{index}] is not a model id "
                "(letters, digits and . _ : / -)"
            )
        if model in models:
            raise EndpointError(
                f"ai_learn_endpoint['models'][{index}] repeats an earlier model"
            )
        models.append(model)
    return models


def normalize_endpoint(value: object, *, runtime: str) -> dict[str, object]:
    """
    Validate ``ai_learn_endpoint`` against ``ai_learn_runtime``.

    Parameters
    ----------
    value : mapping or None
        ``{"base": str, "models": list of str, "stub_models": bool}``; every key
        optional. ``None`` and ``{}`` mean no endpoint.
    runtime : str
        The ``ai_learn_runtime`` value, already one of :data:`RUNTIMES`.

    Returns
    -------
    dict
        ``{"base", "models", "stub_models"}``; ``base`` is ``""`` when unset.

    Raises
    ------
    EndpointError
        For a non-mapping value, an unknown or credential-named key, an invalid
        value, ``runtime = "endpoint"`` without a base, or an endpoint with any
        other runtime (it would be silently unused, or compete with the AI
        Assistant's own endpoint settings).

    Examples
    --------
    >>> normalize_endpoint({"base": "https://Me-Proxy.hf.space/"}, runtime="endpoint")
    {'base': 'https://me-proxy.hf.space', 'models': [], 'stub_models': True}
    """
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise EndpointError("ai_learn_endpoint must be a dict")
    unknown = sorted(str(key) for key in value if key not in _KEYS)
    credentials = [key for key in unknown if _names_a_credential(key)]
    if credentials:
        raise EndpointError(
            f"ai_learn_endpoint must not hold credentials ({credentials}): every value is "
            "published in the pages. Keep provider keys on the proxy as server secrets"
        )
    if unknown:
        raise EndpointError(f"ai_learn_endpoint has unknown key(s): {unknown}")
    base = _base(value.get("base", ""))
    models = _models(value.get("models", []))
    stub_models = value.get("stub_models", True)
    if not isinstance(stub_models, bool):
        raise EndpointError("ai_learn_endpoint['stub_models'] must be True or False")
    if runtime == "endpoint" and not base:
        raise EndpointError(
            "ai_learn_runtime = 'endpoint' needs ai_learn_endpoint['base']: "
            "the public base URL of the AI proxy"
        )
    if runtime != "endpoint" and (base or models):
        raise EndpointError(
            f"ai_learn_endpoint is set but ai_learn_runtime = {runtime!r}: set "
            "ai_learn_runtime = 'endpoint', or remove ai_learn_endpoint (with the "
            "assistant runtime, configure its endpoint profiles instead)"
        )
    return {"base": base, "models": models, "stub_models": stub_models}


def page_script(endpoint: Mapping[str, object]) -> str:
    """
    Return the inline script that publishes ``window.AI_LEARN_ENDPOINT_CONFIG``.

    Parameters
    ----------
    endpoint : mapping
        The result of :func:`normalize_endpoint`.

    Returns
    -------
    str
        One JavaScript statement. The JSON is key-sorted (byte-identical pages
        for identical configuration) and escaped for an inline ``<script>``.

    Examples
    --------
    >>> page_script(
    ...     {"base": "https://p.example.org", "models": [], "stub_models": True}
    ... )[:40]
    'window.AI_LEARN_ENDPOINT_CONFIG=Object.f'
    """
    payload = {
        "contract": ENDPOINT_CONTRACT,
        "base": endpoint["base"],
        "models": list(endpoint["models"]),
        "stub_models": bool(endpoint["stub_models"]),
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    for raw, escaped in _SCRIPT_ESCAPES.items():
        text = text.replace(raw, escaped)
    return f"window.AI_LEARN_ENDPOINT_CONFIG=Object.freeze({text});"
