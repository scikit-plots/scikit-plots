# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Site profiles: which documentation site may use which proxy capability.

One HF Space proxy serves several documentation sites. Each site is described
by one profile in a registry file (contract ``proxy.site-profiles.v1``): its
exact browser origins and the capabilities it may use. This module parses and
validates that file into an immutable :class:`SiteRegistry`. It performs no
I/O apart from :func:`load_site_profiles` and never reads the environment.

Notes
-----
**User note** -- A profile chooses capabilities in one of two ways:

* ``"features"``: a set of feature names from :data:`FEATURES`
  (``assistant``, ``learn``, ``feedback``). Every non-empty combination is
  valid: 3 single, 3 pair and 1 triple combination. A ``"capabilities"``
  object may then turn off or tune capabilities that belong to those
  features, and nothing else.
* ``"capabilities"`` alone (a custom profile): exactly the capabilities
  listed with a value other than ``false`` are on.

A capability value is ``false`` (off), ``true`` (on, with the registry
``defaults`` policy) or a policy object. ``learn_publication`` needs
``{"target": <storage target id>}`` and ``feedback`` needs
``{"routes": [<feedback route id>, ...]}``, so neither accepts ``true``.
``learn_publication`` may also set ``repository`` (``owner/name``) and
``branch`` to publish somewhere other than the target's defaults; the
target still supplies the credential and workflow. A profile may carry a
``note`` for people reading the file.

Which provider answers a site is chosen the same way. The document's
``endpoints`` list declares model endpoints (:class:`EndpointSpec`), and a
profile's ``endpoints`` names the ones the site uses, in order of preference;
:data:`BUILTIN_ENDPOINT_IDS` are always available. A profile without the key
uses the deployment default. An entry names its credential variable, never
the credential.

``"site"`` is the address of the repository of the site, and ``"records"`` says where the
rated answers and the conversations go that readers give: ``"huggingface"``, or a list
whose first word is the main place and whose others are copies. The names follow from
the site; see :func:`._storage.read_place`. Without ``"records"`` they go to the platform
of the site, and without both to the place that the proxy has for all.

**Developer note** -- Parsing is strict and deterministic: unknown or missing
fields, duplicate JSON keys, non-finite numbers, oversized documents,
duplicate site IDs, an origin claimed twice, wildcard origins and empty
capability sets are all refused with :class:`SiteProfileError`. References
to the storage-target and feedback-route registries are checked separately by
:func:`check_references`, so this module does not import either registry.
Origin lookup is one dictionary access, whatever the number of profiles.

The feature table is part of contract ``v1``. Adding a capability to a
feature would silently grant it to every deployed profile that lists the
feature, so a new capability joins the contract as a new key that profiles
opt into, and changing an existing feature's capabilities needs a new
contract version. A test pins the ``v1`` table.

The ``site_id`` rule is imported from the page-feedback contract rather than
copied, so the two can never drift apart.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

from .._page_feedback._contracts import FeedbackValidationError, normalize_site_id
from .._page_feedback._stores import StoreError, site_repository, stores

__all__ = [
    "BUILTIN_ENDPOINT_IDS",
    "CAPABILITIES",
    "CONTRACT",
    "DEFAULT_MODEL_POLICY",
    "FEATURES",
    "MAX_ORIGINS_PER_PROFILE",
    "MAX_PROFILES",
    "MAX_SITE_PROFILES_BYTES",
    "RESERVED_SITE_IDS",
    "ROUTE_CLASSES",
    "CapabilityPolicy",
    "EndpointSpec",
    "ModelPolicy",
    "SiteProfile",
    "SiteProfileError",
    "SiteRegistry",
    "canonical_origin",
    "check_references",
    "check_route_classes",
    "decode_site_profiles",
    "feature_combinations",
    "load_site_profiles",
    "main",
    "parse_site_profiles",
    "preset_table",
]

#: Contract identifier every registry document must declare.
CONTRACT = "proxy.site-profiles.v1"

#: Every capability a site can hold, in canonical order.
CAPABILITIES: tuple[str, ...] = (
    "chat",
    "share",
    "contribute",
    "learn_generation",
    "learn_publication",
    "feedback",
)

#: Feature name to the capabilities it switches on. Together the features
#: cover :data:`CAPABILITIES` exactly once.
FEATURES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "assistant": ("chat", "share", "contribute"),
        "learn": ("learn_generation", "learn_publication"),
        "feedback": ("feedback",),
    }
)

#: Route classes: every capability plus the three that no profile toggles.
#: ``public`` routes serve anyone, ``owner`` routes require the owner bearer
#: token, and ``discovery`` routes describe the calling site to itself.
ROUTE_CLASSES: tuple[str, ...] = (*CAPABILITIES, "public", "owner", "discovery")

#: Site IDs kept for principals that are not registry sites.
RESERVED_SITE_IDS: frozenset[str] = frozenset({"anonymous", "opaque", "self"})

#: Largest accepted registry document, in bytes.
MAX_SITE_PROFILES_BYTES = 262_144

#: Largest accepted number of profiles in one registry.
MAX_PROFILES = 1024

#: Largest accepted number of origins in one profile.
MAX_ORIGINS_PER_PROFILE = 64

#: Largest accepted rate-limit value in a policy.
_MAX_RATE = 1_000_000

_REFERENCE_ID_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?\Z")
#: GitHub ``owner/name``: owner 1-39 letters, digits or inner '-'; name
#: 1-100 letters, digits, '.', '_' or '-', never ``.`` or ``..``.
_REPOSITORY_RE = re.compile(
    r"[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}/[A-Za-z0-9._-]{1,100}\Z"
)
_BRANCH_RE = re.compile(r"[A-Za-z0-9._/-]{1,255}\Z")
#: Longest accepted ``note``; notes are for people reading the file.
MAX_NOTE_CHARS = 200
#: Longest provider name shown to readers.
MAX_LABEL_CHARS = 40
_HOST_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")
_DEFAULT_PORTS = {"http": 80, "https": 443}

_TOP_KEYS = frozenset({"contract", "defaults", "endpoints", "profiles"})
_TOP_REQUIRED = frozenset({"contract", "profiles"})
_PROFILE_KEYS = frozenset(
    {
        "site_id",
        "origins",
        "features",
        "capabilities",
        "endpoints",
        "local_dev",
        "models",
        "note",
        "records",
        "site",
    }
)
#: Most places for the records of one site: the main one and its copies.
MAX_RECORD_PLACES = 8
_MODEL_POLICY_KEYS = frozenset({"default", "fallback", "reader_chooses_provider"})
_PROFILE_REQUIRED = frozenset({"site_id", "origins"})
_RATE_KEYS = frozenset({"requests_per_hour", "requests_per_day"})

#: Endpoints every deployment has, configured by environment variables:
#: ``BACKEND_URL``, ``HF_SPACES_MODEL_URL`` and ``HF_TOKEN``.
BUILTIN_ENDPOINT_IDS: tuple[str, ...] = ("backend", "model-space", "huggingface")

#: Most endpoints one registry may declare, and one site may use.
MAX_ENDPOINTS = 32

#: Most model ids one endpoint entry may list.
MAX_ENDPOINT_MODELS = 256

#: Longest endpoint address accepted.
MAX_URL_CHARS = 2048

#: Prefix a credential variable must have, so that a registry file can never
#: point ``HF_TOKEN`` or the owner token at an address of its own.
MODEL_KEY_ENV_PREFIX = "AI_MODEL_TOKEN_"

_TOKEN_ENV_RE = re.compile(MODEL_KEY_ENV_PREFIX + r"[A-Z0-9_]{1,64}\Z")
_MODEL_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}\Z")
_CATALOGS = ("live", "static")
_ENDPOINT_KEYS = frozenset(
    {"id", "provider", "label", "url", "token_env", "catalog", "models", "note"}
)
_ENDPOINT_REQUIRED = frozenset({"id", "provider", "url", "token_env", "catalog"})
#: Policy fields each capability accepts, and the reference it requires.
_POLICY_KEYS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "chat": _RATE_KEYS,
        "share": _RATE_KEYS,
        "contribute": _RATE_KEYS,
        "learn_generation": _RATE_KEYS,
        "learn_publication": _RATE_KEYS | {"target", "repository", "branch"},
        "feedback": _RATE_KEYS | {"routes"},
    }
)
_REQUIRED_REFERENCE: Mapping[str, str] = MappingProxyType(
    {"learn_publication": "target", "feedback": "routes"}
)


class SiteProfileError(ValueError):
    """Raised when a site-profile registry breaks ``proxy.site-profiles.v1``."""


@dataclass(frozen=True)
class CapabilityPolicy:
    """
    The resolved policy of one enabled capability.

    Parameters
    ----------
    requests_per_hour : int or None
        Per-site hourly request limit, or None for the global limits only.
    requests_per_day : int or None
        Per-site daily request limit, or None for the global limits only.
    target : str or None
        Storage target ID; set only for ``learn_publication``.
    routes : tuple of str
        Feedback route IDs; non-empty only for ``feedback``.
    repository : str or None
        ``owner/name`` overriding the target's repository, or None to use
        the target's. ``learn_publication`` only.
    branch : str or None
        Branch overriding the target's, or None to use the target's.
        ``learn_publication`` only.

    Notes
    -----
    **Developer note** -- ``repository`` and ``branch`` only redirect the
    target. The credential, workflow and path rules stay on the storage
    target, so a profile can never name or reach a token.
    """

    requests_per_hour: int | None = None
    requests_per_day: int | None = None
    target: str | None = None
    routes: tuple[str, ...] = ()
    repository: str | None = None
    branch: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """
        Return the policy as JSON-ready data, omitting unset fields.

        Returns
        -------
        dict
            Plain data with stable key order.
        """
        out: dict[str, Any] = {}
        if self.requests_per_hour is not None:
            out["requests_per_hour"] = self.requests_per_hour
        if self.requests_per_day is not None:
            out["requests_per_day"] = self.requests_per_day
        if self.target is not None:
            out["target"] = self.target
        if self.routes:
            out["routes"] = list(self.routes)
        if self.repository is not None:
            out["repository"] = self.repository
        if self.branch is not None:
            out["branch"] = self.branch
        return out


@dataclass(frozen=True)
class EndpointSpec:
    """
    One declared model endpoint.

    Parameters
    ----------
    id : str
        Stable id that profiles refer to; never a built-in id.
    provider : str
        Name shown to readers and used for its file-handling rules, for
        example ``nebius``. Checked against the known adapters by
        :func:`check_references`.
    url : str
        The exact chat-completions address, ending in ``/chat/completions``.
    token_env : str or None
        Name of the environment variable holding the key
        (``AI_MODEL_TOKEN_*``), or None for a server that needs none.
    catalog : str
        ``"live"``: accept what the provider's own ``/models`` lists.
        ``"static"``: accept exactly ``models``.
    models : tuple of str
        The accepted ids; with ``"live"``, an optional narrowing.
    note : str or None
        Free text for people reading the file.
    label : str or None
        The provider's name for readers. None: a known provider's own name.
    """

    id: str
    provider: str
    url: str
    token_env: str | None
    catalog: str
    models: tuple[str, ...] = ()
    note: str | None = None
    label: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """
        Return the entry as JSON-ready data.

        Returns
        -------
        dict
            Plain data with stable key order.
        """
        return {
            "id": self.id,
            "provider": self.provider,
            "url": self.url,
            "token_env": self.token_env,
            "catalog": self.catalog,
            "models": list(self.models),
            "note": self.note,
            **({"label": self.label} if self.label else {}),
        }


@dataclass(frozen=True)
class ModelPolicy:
    """
    How a site chooses a model and its provider.

    Parameters
    ----------
    default : str or None
        Model used when a request names none, and offered first: a model id
        or ``model@endpoint``. None: the first one that can answer.
    fallback : bool
        Whether the next provider of the *same* model is asked when one
        refuses without charging (no credit, a rejected key, a model it no
        longer serves).
    reader_chooses_provider : bool
        Whether readers see the providers and may name one. Off: the site's
        order decides and only plain model ids are accepted.
    """

    default: str | None = None
    fallback: bool = True
    reader_chooses_provider: bool = True

    def as_dict(self) -> dict[str, Any]:
        """
        Return the policy as JSON-ready data.

        Returns
        -------
        dict
        """
        return {
            "default": self.default,
            "fallback": self.fallback,
            "reader_chooses_provider": self.reader_chooses_provider,
        }


#: The policy of a site that says nothing about it.
DEFAULT_MODEL_POLICY = ModelPolicy()


@dataclass(frozen=True)
class SiteProfile:
    """
    One validated site profile.

    Parameters
    ----------
    site_id : str
        Stable site identifier, matching the page-feedback ``site_id`` rule.
    origins : tuple of str
        Canonical browser origins, sorted.
    features : tuple of str or None
        Sorted feature names, or None for a custom profile.
    capabilities : mapping of str to CapabilityPolicy
        Enabled capabilities only, in :data:`CAPABILITIES` order.
    local_dev : bool
        Whether this profile holds loopback development origins.
    note : str or None
        Free text for people reading the file; no logic reads it.
    endpoints : tuple of str or None
        Model endpoint IDs in order of preference, or None for the
        deployment default.
    models : ModelPolicy
        How the site chooses among them.
    site : str
        The address of the repository of the site, or "".
    records : tuple of str or None
        Where the records of the site go, as words; None when the profile does not say it.

    Notes
    -----
    **Developer note** -- Profiles are hashable (by every field but the
    read-only capability mapping), so they can key caches and rate-limit
    tables.
    """

    site_id: str
    origins: tuple[str, ...]
    features: tuple[str, ...] | None
    capabilities: Mapping[str, CapabilityPolicy] = field(hash=False)
    local_dev: bool = False
    note: str | None = None
    endpoints: tuple[str, ...] | None = None
    models: ModelPolicy = DEFAULT_MODEL_POLICY
    site: str = ""
    records: tuple[str, ...] | None = None

    def allows(self, capability: str) -> bool:
        """
        Return whether this site may use *capability*.

        Parameters
        ----------
        capability : str
            A name from :data:`CAPABILITIES`.

        Returns
        -------
        bool

        Raises
        ------
        KeyError
            If *capability* is not a known capability name, so a typo can
            never read as "disabled".
        """
        if capability not in CAPABILITIES:
            raise KeyError(capability)
        return capability in self.capabilities

    def as_dict(self) -> dict[str, Any]:
        """
        Return the resolved profile as JSON-ready data.

        Returns
        -------
        dict
            ``site_id``, ``origins``, ``features`` (None for custom),
            ``endpoints`` (None for the deployment default), ``local_dev``
            and ``capabilities``: every capability name mapped
            to ``False`` (off), ``True`` (on, no per-site settings) or its
            policy.
        """
        return {
            "site_id": self.site_id,
            "origins": list(self.origins),
            "features": None if self.features is None else list(self.features),
            "endpoints": None if self.endpoints is None else list(self.endpoints),
            # Left out while nothing is set: a file without it keeps its fingerprint.
            **(
                {"models": self.models.as_dict()}
                if self.models != DEFAULT_MODEL_POLICY
                else {}
            ),
            **({"site": self.site} if self.site else {}),
            **({"records": list(self.records)} if self.records else {}),
            "local_dev": self.local_dev,
            "note": self.note,
            "capabilities": {
                name: (
                    (self.capabilities[name].as_dict() or True)
                    if name in self.capabilities
                    else False
                )
                for name in CAPABILITIES
            },
        }


@dataclass(frozen=True)
class SiteRegistry:
    """
    An immutable, validated set of site profiles.

    Parameters
    ----------
    profiles : tuple of SiteProfile
        Profiles in document order.
    by_origin : mapping of str to SiteProfile
        Canonical origin to its profile.
    endpoints : tuple of EndpointSpec
        Declared model endpoints, in document order.
    """

    profiles: tuple[SiteProfile, ...]
    by_origin: Mapping[str, SiteProfile] = field(hash=False)
    endpoints: tuple[EndpointSpec, ...] = ()

    def profile_for_origin(self, origin: str) -> SiteProfile | None:
        """
        Return the profile that owns a browser ``Origin`` value.

        Parameters
        ----------
        origin : str
            The raw ``Origin`` header value.

        Returns
        -------
        SiteProfile or None
            None when the origin is malformed or not registered.
        """
        try:
            key = canonical_origin(origin)
        except SiteProfileError:
            return None
        return self.by_origin.get(key)

    def origins(self) -> tuple[str, ...]:
        """
        Return every registered origin, sorted.

        Returns
        -------
        tuple of str
            The exact list to give the CORS layer.
        """
        return tuple(sorted(self.by_origin))

    def fingerprint(self) -> str:
        """
        Return a digest of the resolved registry.

        Returns
        -------
        str
            ``sha256:<hex>`` of the canonical JSON of every resolved
            profile and declared endpoint. Two files that resolve to the same policy (profile
            or endpoint order, key order, feature order, origin spelling or ``true``
            versus an empty object aside) have the same fingerprint.

        Notes
        -----
        **User note** -- Compare the fingerprint that ``validate`` prints
        with the one the proxy logs at startup to confirm which registry a
        deployment runs, without publishing the registry itself.
        """
        # Profile order never changes policy (lookup is by origin), so it
        # must not change the fingerprint either.
        ordered = sorted(self.profiles, key=lambda p: p.site_id)
        canonical = json.dumps(
            {
                "endpoints": [
                    e.as_dict() for e in sorted(self.endpoints, key=lambda e: e.id)
                ],
                "profiles": [p.as_dict() for p in ordered],
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return "sha256:" + hashlib.sha256(canonical.encode("ascii")).hexdigest()

    def summary(self) -> dict[str, Any]:
        """
        Return counts safe for a public status page.

        Returns
        -------
        dict
            ``fingerprint``, ``profiles``, ``origins`` and, per capability,
            how many sites hold it. No origin, site ID, provider address or
            storage reference is included.
        """
        return {
            "contract": CONTRACT,
            "fingerprint": self.fingerprint(),
            "profiles": len(self.profiles),
            "origins": len(self.by_origin),
            "model_endpoints": len(self.endpoints),
            "sites_per_capability": {
                name: sum(1 for p in self.profiles if name in p.capabilities)
                for name in CAPABILITIES
            },
        }


# ---------------------------------------------------------------------------
# Origins
# ---------------------------------------------------------------------------


def _is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def canonical_origin(value: Any) -> str:
    """
    Return the canonical form of one browser origin.

    Parameters
    ----------
    value : str
        An origin such as ``https://docs.example.org``.

    Returns
    -------
    str
        Lower-case ``scheme://host[:port]`` without a default port, which is
        the form browsers send in the ``Origin`` header.

    Raises
    ------
    SiteProfileError
        If *value* is not a string, is ``*`` or ``null``, uses a scheme other
        than ``http``/``https``, carries user info, a path, query or fragment,
        has a non-ASCII host (write it in punycode), an invalid host label or
        an invalid port.

    Examples
    --------
    >>> canonical_origin("HTTPS://Docs.Example.org:443/")
    'https://docs.example.org'
    >>> canonical_origin("http://127.0.0.1:8000")
    'http://127.0.0.1:8000'
    """
    if not isinstance(value, str):
        raise SiteProfileError("origin must be a string")
    text = value.strip()
    if text.endswith("/"):
        text = text[:-1]
    if text in {"", "*", "null"}:
        raise SiteProfileError(f"origin {value!r} is not an exact origin")
    if not text.isascii():
        raise SiteProfileError(f"origin {value!r}: write the host in punycode")
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError as exc:
        raise SiteProfileError(f"origin {value!r} is malformed") from exc
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS:
        raise SiteProfileError(f"origin {value!r}: scheme must be http or https")
    if parts.username is not None or parts.password is not None:
        raise SiteProfileError(f"origin {value!r}: user info is not allowed")
    if parts.netloc.endswith(":"):
        raise SiteProfileError(f"origin {value!r}: empty port")
    if parts.path or parts.query or parts.fragment or "?" in text or "#" in text:
        raise SiteProfileError(
            f"origin {value!r}: path, query and fragment are not allowed"
        )
    netloc = _canonical_netloc(
        (parts.hostname or "").lower(), port, scheme, value=value
    )
    return f"{scheme}://{netloc}"


def _canonical_netloc(host: str, port: int | None, scheme: str, *, value: Any) -> str:
    """Return ``host[:port]`` without the scheme's default port."""
    if not host or "%" in host:
        raise SiteProfileError(f"origin {value!r} has no usable host")
    if port == 0:
        raise SiteProfileError(f"origin {value!r}: port 0 is not allowed")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is None:
        labels = host.split(".")
        if not all(_HOST_LABEL_RE.fullmatch(label) for label in labels):
            raise SiteProfileError(f"origin {value!r}: invalid host name")
        # Browsers read a host whose last label is numeric as an IPv4
        # address (127.1 is 127.0.0.1), so it could never match as a name.
        if labels[-1].isdigit():
            raise SiteProfileError(
                f"origin {value!r}: write an IP address in dotted-quad form"
            )
        netloc = host
    else:
        netloc = f"[{host}]" if isinstance(address, ipaddress.IPv6Address) else host
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        netloc = f"{netloc}:{port}"
    return netloc


def _origin_host(origin: str) -> str:
    return (urlsplit(origin).hostname or "").lower()


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _check_keys(
    value: Mapping[str, Any],
    allowed: frozenset[str],
    required: frozenset[str],
    where: str,
) -> None:
    extras = sorted(str(key) for key in value if key not in allowed)
    if extras:
        raise SiteProfileError(f"{where}: unsupported field(s): {', '.join(extras)}")
    missing = sorted(key for key in required if key not in value)
    if missing:
        raise SiteProfileError(f"{where}: missing field(s): {', '.join(missing)}")


def _object(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SiteProfileError(f"{where}: must be an object")
    return value


def _rate(value: Any, where: str) -> int:
    # bool is an int subclass; refuse it so ``true`` never means 1.
    if isinstance(value, bool) or not isinstance(value, int):
        raise SiteProfileError(f"{where}: must be an integer")
    if not 1 <= value <= _MAX_RATE:
        raise SiteProfileError(f"{where}: must be between 1 and {_MAX_RATE}")
    return value


def _reference_id(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _REFERENCE_ID_RE.fullmatch(value):
        raise SiteProfileError(f"{where}: use 1-64 lower-case letters, digits or '-'")
    return value


def _repository(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _REPOSITORY_RE.fullmatch(value):
        raise SiteProfileError(f"{where}: use owner/name")
    if value.split("/", 1)[1] in {".", ".."}:
        raise SiteProfileError(f"{where}: use owner/name")
    return value


def _branch(value: Any, where: str) -> str:
    """Accept a branch name that ``git check-ref-format --branch`` accepts."""
    if not isinstance(value, str) or not _BRANCH_RE.fullmatch(value):
        raise SiteProfileError(f"{where}: invalid branch name")
    parts = value.split("/")
    if (
        any(
            not part or part.startswith(".") or part.endswith(".lock") for part in parts
        )
        or ".." in value
        or value.endswith(".")
        or value.startswith("-")
    ):
        raise SiteProfileError(f"{where}: invalid branch name")
    return value


def _check_limits(hourly: int | None, daily: int | None, where: str) -> None:
    if hourly is not None and daily is not None and hourly > daily:
        raise SiteProfileError(
            f"{where}: requests_per_hour cannot exceed requests_per_day"
        )


def _parse_policy(
    capability: str,
    raw: Any,
    *,
    where: str,
    allow_reference: bool,
) -> CapabilityPolicy:
    obj = _object(raw, where)
    allowed = _POLICY_KEYS[capability]
    if not allow_reference:
        allowed = allowed & _RATE_KEYS
    _check_keys(obj, allowed, frozenset(), where)
    hourly = obj.get("requests_per_hour")
    daily = obj.get("requests_per_day")
    hourly = None if hourly is None else _rate(hourly, f"{where}.requests_per_hour")
    daily = None if daily is None else _rate(daily, f"{where}.requests_per_day")
    _check_limits(hourly, daily, where)
    target = obj.get("target")
    if target is not None:
        target = _reference_id(target, f"{where}.target")
    repository = obj.get("repository")
    if repository is not None:
        repository = _repository(repository, f"{where}.repository")
    branch = obj.get("branch")
    if branch is not None:
        branch = _branch(branch, f"{where}.branch")
    routes: tuple[str, ...] = ()
    if "routes" in obj:
        raw_routes = obj["routes"]
        if not isinstance(raw_routes, list) or not raw_routes:
            raise SiteProfileError(f"{where}.routes: must be a non-empty list")
        routes = tuple(
            _reference_id(item, f"{where}.routes[{i}]")
            for i, item in enumerate(raw_routes)
        )
        if len(set(routes)) != len(routes):
            raise SiteProfileError(f"{where}.routes: duplicate route id")
    return CapabilityPolicy(hourly, daily, target, routes, repository, branch)


def _parse_defaults(raw: Any) -> Mapping[str, CapabilityPolicy]:
    obj = _object(raw, "defaults")
    _check_keys(obj, frozenset(CAPABILITIES), frozenset(), "defaults")
    return {
        name: _parse_policy(
            name, obj[name], where=f"defaults.{name}", allow_reference=False
        )
        for name in CAPABILITIES
        if name in obj
    }


def _merge(base: CapabilityPolicy, override: CapabilityPolicy) -> CapabilityPolicy:
    """Return *override* with its unset limits taken from *base*."""
    hourly = override.requests_per_hour
    daily = override.requests_per_day
    return CapabilityPolicy(
        base.requests_per_hour if hourly is None else hourly,
        base.requests_per_day if daily is None else daily,
        override.target,
        override.routes,
        override.repository,
        override.branch,
    )


def _resolve_capability(
    name: str,
    raw: Any,
    defaults: Mapping[str, CapabilityPolicy],
    where: str,
    *,
    implied_by: str | None = None,
) -> CapabilityPolicy | None:
    base = defaults.get(name, CapabilityPolicy())
    if raw is False:
        return None
    if raw is True:
        if name in _REQUIRED_REFERENCE:
            reference = _REQUIRED_REFERENCE[name]
            reason = (
                f"enabled by feature {implied_by!r}"
                if implied_by
                else "true is not enough"
            )
            raise SiteProfileError(
                f"{where}: {reason}; set it to an object with {reference!r}, or false"
            )
        return base
    policy = _merge(base, _parse_policy(name, raw, where=where, allow_reference=True))
    # Re-check after merging: a default hourly limit can exceed a site's daily one.
    _check_limits(policy.requests_per_hour, policy.requests_per_day, where)
    reference = _REQUIRED_REFERENCE.get(name)
    if reference == "target" and policy.target is None:
        raise SiteProfileError(f"{where}: missing field(s): target")
    if reference == "routes" and not policy.routes:
        raise SiteProfileError(f"{where}: missing field(s): routes")
    return policy


def _parse_features(raw: Any, where: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw:
        raise SiteProfileError(f"{where}: must be a non-empty list of feature names")
    names: list[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, str) or item not in FEATURES:
            raise SiteProfileError(
                f"{where}[{index}]: unknown feature {item!r}; "
                f"use {', '.join(sorted(FEATURES))}"
            )
        if item in names:
            raise SiteProfileError(f"{where}: duplicate feature {item!r}")
        names.append(item)
    return tuple(sorted(names))


def _site_id(value: Any, where: str) -> str:
    """Apply the page-feedback ``site_id`` rule, requiring its canonical form.

    The rule is owned by the feedback contract, so a profile and a feedback
    event can never disagree about what a valid ``site_id`` is.
    """
    try:
        canonical = normalize_site_id(value)
    except FeedbackValidationError:
        raise SiteProfileError(f"{where}: use a stable ASCII identifier") from None
    if canonical != value:
        raise SiteProfileError(f"{where}: write it as {canonical!r}")
    if canonical in RESERVED_SITE_IDS:
        raise SiteProfileError(f"{where}: {canonical!r} is reserved")
    return canonical


def _parse_origins(raw: Any, *, local_dev: bool, where: str) -> tuple[str, ...]:
    """Return a profile's canonical origins, sorted, or refuse the list."""
    if not isinstance(raw, list) or not raw:
        raise SiteProfileError(f"{where}: must be a non-empty list")
    if len(raw) > MAX_ORIGINS_PER_PROFILE:
        raise SiteProfileError(f"{where}: more than {MAX_ORIGINS_PER_PROFILE} origins")
    origins: list[str] = []
    for i, item in enumerate(raw):
        try:
            origin = canonical_origin(item)
        except SiteProfileError as exc:
            raise SiteProfileError(f"{where}[{i}]: {exc}") from None
        loopback = _is_loopback_host(_origin_host(origin))
        if loopback and not local_dev:
            raise SiteProfileError(
                f'{where}[{i}]: loopback origin needs "local_dev": true'
            )
        if local_dev and not loopback:
            raise SiteProfileError(
                f"{where}[{i}]: a local_dev profile holds loopback origins only"
            )
        if origin.startswith("http://") and not loopback:
            raise SiteProfileError(f"{where}[{i}]: public origins must use https")
        if origin in origins:
            raise SiteProfileError(f"{where}[{i}]: duplicate origin {origin}")
        origins.append(origin)
    return tuple(sorted(origins))


def _requested_capabilities(
    obj: Mapping[str, Any], *, where: str
) -> tuple[tuple[str, ...] | None, dict[str, tuple[Any, str | None]]]:
    """Return ``(features, {capability: (value, implied_by)})`` for a profile.

    ``implied_by`` names the feature that switched a capability on when the
    profile did not set it explicitly, so an error can say why it is on.
    """
    caps = _object(obj.get("capabilities", {}), f"{where}.capabilities")
    unknown = sorted(str(k) for k in caps if k not in CAPABILITIES)
    if unknown:
        raise SiteProfileError(
            f"{where}.capabilities: unknown capability {', '.join(unknown)}"
        )
    if "features" not in obj:
        if "capabilities" not in obj:
            raise SiteProfileError(f"{where}: set features or capabilities")
        return None, {name: (caps[name], None) for name in CAPABILITIES if name in caps}
    features = _parse_features(obj["features"], f"{where}.features")
    owner = {cap: name for name in features for cap in FEATURES[name]}
    outside = sorted(k for k in caps if k not in owner)
    if outside:
        raise SiteProfileError(
            f"{where}.capabilities: {', '.join(outside)} is outside features "
            f"{list(features)}; add the feature or write a custom profile"
        )
    return features, {
        name: (caps[name], None) if name in caps else (True, owner[name])
        for name in CAPABILITIES
        if name in owner
    }


def _note(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if not (
        isinstance(value, str)
        and 0 < len(value) <= MAX_NOTE_CHARS
        and all(" " <= ch <= "~" for ch in value)
    ):
        raise SiteProfileError(
            f"{where}: 1-{MAX_NOTE_CHARS} printable ASCII characters"
        )
    return value


def _chat_url(value: Any, where: str) -> str:
    """Accept an exact chat-completions address that may receive a key."""
    if not isinstance(value, str) or not value.isascii() or len(value) > MAX_URL_CHARS:
        raise SiteProfileError(f"{where}: must be an ASCII URL")
    if any(ch <= " " or ch == "\x7f" for ch in value):
        raise SiteProfileError(f"{where}: must not contain spaces or control codes")
    try:
        parts = urlsplit(value)
        host = parts.hostname or ""
        port_ok = parts.port is None or parts.port > 0
    except ValueError as exc:
        raise SiteProfileError(f"{where}: malformed URL") from exc
    if not host or not port_ok:
        raise SiteProfileError(f"{where}: malformed URL")
    if "@" in parts.netloc or "?" in value or "#" in value:
        raise SiteProfileError(f"{where}: no user name, query or fragment")
    if parts.scheme != "https" and not (
        parts.scheme == "http" and _is_loopback_host(host.lower())
    ):
        raise SiteProfileError(f"{where}: use https (http only for this machine)")
    if not value.endswith("/chat/completions"):
        raise SiteProfileError(
            f"{where}: give the chat route, ending in /chat/completions"
        )
    return value


def _parse_endpoint(raw: Any, index: int) -> EndpointSpec:
    where = f"endpoints[{index}]"
    obj = _object(raw, where)
    _check_keys(obj, _ENDPOINT_KEYS, _ENDPOINT_REQUIRED, where)
    endpoint_id = _reference_id(obj["id"], f"{where}.id")
    where = f"endpoints[{index}] ({endpoint_id})"
    if endpoint_id in BUILTIN_ENDPOINT_IDS:
        raise SiteProfileError(f"{where}.id: is built in and set by environment")
    provider = obj["provider"]
    if not isinstance(provider, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", provider):
        raise SiteProfileError(f"{where}.provider: not a provider name")
    token_env = obj["token_env"]
    if token_env is not None and not (
        isinstance(token_env, str) and _TOKEN_ENV_RE.fullmatch(token_env)
    ):
        raise SiteProfileError(
            f"{where}.token_env: null, or a variable named {MODEL_KEY_ENV_PREFIX}*"
        )
    if obj["catalog"] not in _CATALOGS:
        raise SiteProfileError(f"{where}.catalog: must be live or static")
    models = obj.get("models", [])
    if (
        not isinstance(models, list)
        or len(models) > MAX_ENDPOINT_MODELS
        or not all(isinstance(m, str) and _MODEL_ID_RE.fullmatch(m) for m in models)
    ):
        raise SiteProfileError(
            f"{where}.models: a list of at most {MAX_ENDPOINT_MODELS} model ids"
        )
    if len(set(models)) != len(models):
        raise SiteProfileError(f"{where}.models: repeats a model id")
    if obj["catalog"] == "static" and not models:
        raise SiteProfileError(f"{where}.models: a static catalog needs model ids")
    return EndpointSpec(
        id=endpoint_id,
        provider=provider,
        url=_chat_url(obj["url"], f"{where}.url"),
        token_env=token_env,
        catalog=obj["catalog"],
        models=tuple(models),
        note=_note(obj.get("note"), f"{where}.note"),
        label=_label(obj.get("label"), f"{where}.label"),
    )


def _label(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or len(value) > MAX_LABEL_CHARS
        or not value.isprintable()
    ):
        raise SiteProfileError(f"{where}: 1-{MAX_LABEL_CHARS} printable characters")
    return value


def _model_policy(
    raw: Any, endpoints: tuple[str, ...] | None, where: str
) -> ModelPolicy:
    if raw is None:
        return DEFAULT_MODEL_POLICY
    obj = _object(raw, where)
    _check_keys(obj, _MODEL_POLICY_KEYS, frozenset(), where)
    default = obj.get("default")
    if default is not None:
        if not isinstance(default, str) or not _MODEL_ID_RE.fullmatch(default):
            raise SiteProfileError(f"{where}.default: not a model id")
        name = default.rpartition("@")[2] if "@" in default else ""
        if name and name not in (endpoints or BUILTIN_ENDPOINT_IDS):
            raise SiteProfileError(
                f"{where}.default: {name!r} is not an endpoint of this site"
            )
    for key in ("fallback", "reader_chooses_provider"):
        if not isinstance(obj.get(key, True), bool):
            raise SiteProfileError(f"{where}.{key}: must be true or false")
    return ModelPolicy(
        default=default,
        fallback=obj.get("fallback", True),
        reader_chooses_provider=obj.get("reader_chooses_provider", True),
    )


def _parse_endpoints(raw: Any) -> tuple[EndpointSpec, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_ENDPOINTS:
        raise SiteProfileError(
            f"registry.endpoints: must be a list of at most {MAX_ENDPOINTS}"
        )
    specs = tuple(_parse_endpoint(item, index) for index, item in enumerate(raw))
    seen: set[str] = set()
    hosts: dict[str, str] = {}
    for index, spec in enumerate(specs):
        if spec.id in seen:
            raise SiteProfileError(f"endpoints[{index}].id: duplicate id {spec.id!r}")
        seen.add(spec.id)
        if spec.token_env is not None:
            # One key belongs to one provider: sharing the variable between
            # hosts would hand the first provider's key to the second.
            host = urlsplit(spec.url).netloc.lower()
            if hosts.setdefault(spec.token_env, host) != host:
                raise SiteProfileError(
                    f"endpoints[{index}] ({spec.id}).token_env: {spec.token_env} "
                    "is already used for another host"
                )
    return specs


def _profile_endpoints(
    raw: Any, known: frozenset[str], where: str
) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw or len(raw) > MAX_ENDPOINTS:
        raise SiteProfileError(
            f"{where}: a non-empty list of endpoint ids; leave it out for the default"
        )
    ids = tuple(_reference_id(item, where) for item in raw)
    if len(set(ids)) != len(ids):
        raise SiteProfileError(f"{where}: repeats an endpoint id")
    unknown = [item for item in ids if item not in known]
    if unknown:
        raise SiteProfileError(f"{where}: unknown endpoint(s): {', '.join(unknown)}")
    return ids


def _parse_site(value: Any, where: str) -> str:
    """Return the address of the repository of a site, or ""."""
    if value is None:
        return ""
    try:
        site_repository(value if isinstance(value, str) else "")
    except StoreError as exc:
        raise SiteProfileError(f"{where}: {exc}") from None
    return value


def _parse_records(value: Any, site: str, where: str) -> tuple[str, ...] | None:
    """Return the words for the places of records, or None when there are none."""
    if value is None:
        return None
    words = [value] if isinstance(value, str) else value
    if not isinstance(words, list) or not 1 <= len(words) <= MAX_RECORD_PLACES:
        raise SiteProfileError(
            f"{where}: must be a place or a list of up to {MAX_RECORD_PLACES}"
        )
    try:
        stores("records", words, site=site)
    except StoreError as exc:
        raise SiteProfileError(f"{where}: {exc}") from None
    return tuple(words)


def _parse_profile(
    raw: Any,
    *,
    index: int,
    defaults: Mapping[str, CapabilityPolicy],
    endpoint_ids: frozenset[str],
) -> SiteProfile:
    where = f"profiles[{index}]"
    obj = _object(raw, where)
    _check_keys(obj, _PROFILE_KEYS, _PROFILE_REQUIRED, where)
    site_id = _site_id(obj["site_id"], f"{where}.site_id")
    where = f"profiles[{index}] ({site_id})"
    local_dev = obj.get("local_dev", False)
    if not isinstance(local_dev, bool):
        raise SiteProfileError(f"{where}.local_dev: must be true or false")
    note = _note(obj.get("note"), f"{where}.note")
    origins = _parse_origins(
        obj["origins"], local_dev=local_dev, where=f"{where}.origins"
    )
    features, requested = _requested_capabilities(obj, where=where)
    resolved: dict[str, CapabilityPolicy] = {}
    for name, (value, implied_by) in requested.items():
        policy = _resolve_capability(
            name, value, defaults, f"{where}.capabilities.{name}", implied_by=implied_by
        )
        if policy is not None:
            resolved[name] = policy
    if not resolved:
        raise SiteProfileError(
            f"{where}: no capability is enabled; leave the site out instead"
        )
    endpoints = _profile_endpoints(
        obj.get("endpoints"), endpoint_ids, f"{where}.endpoints"
    )
    site = _parse_site(obj.get("site"), f"{where}.site")
    return SiteProfile(
        site_id=site_id,
        origins=origins,
        features=features,
        capabilities=MappingProxyType(resolved),
        local_dev=local_dev,
        note=note,
        endpoints=endpoints,
        models=_model_policy(obj.get("models"), endpoints, f"{where}.models"),
        site=site,
        records=_parse_records(obj.get("records"), site, f"{where}.records"),
    )


def parse_site_profiles(payload: Any) -> SiteRegistry:
    """
    Validate a decoded registry document.

    Parameters
    ----------
    payload : dict
        The decoded JSON document.

    Returns
    -------
    SiteRegistry

    Raises
    ------
    SiteProfileError
        If any rule of ``proxy.site-profiles.v1`` is broken.
    """
    top = _object(payload, "registry")
    _check_keys(top, _TOP_KEYS, _TOP_REQUIRED, "registry")
    if top["contract"] != CONTRACT:
        raise SiteProfileError(f"registry.contract: must be {CONTRACT!r}")
    defaults = _parse_defaults(top.get("defaults", {}))
    endpoints = _parse_endpoints(top.get("endpoints", []))
    endpoint_ids = frozenset({*BUILTIN_ENDPOINT_IDS, *(e.id for e in endpoints)})
    raw_profiles = top["profiles"]
    if not isinstance(raw_profiles, list):
        raise SiteProfileError("registry.profiles: must be a list")
    if len(raw_profiles) > MAX_PROFILES:
        raise SiteProfileError(f"registry.profiles: more than {MAX_PROFILES} profiles")

    profiles: list[SiteProfile] = []
    by_origin: dict[str, SiteProfile] = {}
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_profiles):
        profile = _parse_profile(
            raw, index=index, defaults=defaults, endpoint_ids=endpoint_ids
        )
        if profile.site_id in seen_ids:
            raise SiteProfileError(
                f"profiles[{index}].site_id: duplicate site id {profile.site_id!r}"
            )
        seen_ids.add(profile.site_id)
        for origin in profile.origins:
            owner = by_origin.get(origin)
            if owner is not None:
                raise SiteProfileError(
                    f"profiles[{index}] ({profile.site_id}): origin {origin} "
                    f"is already claimed by {owner.site_id!r}"
                )
            by_origin[origin] = profile
        profiles.append(profile)
    return SiteRegistry(tuple(profiles), MappingProxyType(by_origin), endpoints)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SiteProfileError(f"duplicate JSON field in site profiles: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise SiteProfileError(f"non-finite JSON number in site profiles: {value}")


def decode_site_profiles(raw: bytes | str) -> SiteRegistry:
    """
    Parse registry JSON text, then validate it.

    Parameters
    ----------
    raw : bytes or str
        UTF-8 JSON text.

    Returns
    -------
    SiteRegistry

    Raises
    ------
    SiteProfileError
        If the text is larger than :data:`MAX_SITE_PROFILES_BYTES`, is not
        JSON, repeats an object key, holds ``NaN``/``Infinity`` or breaks a
        registry rule.
    """
    if not isinstance(raw, (bytes, str)):
        raise SiteProfileError("site profiles must be JSON text")
    size = len(raw.encode("utf-8") if isinstance(raw, str) else raw)
    if size > MAX_SITE_PROFILES_BYTES:
        raise SiteProfileError(f"site profiles exceed {MAX_SITE_PROFILES_BYTES} bytes")
    try:
        payload = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except SiteProfileError:
        raise
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
        ValueError,
    ) as exc:
        raise SiteProfileError("site profiles are not valid JSON") from exc
    return parse_site_profiles(payload)


def load_site_profiles(path: str | Path) -> SiteRegistry:
    """
    Read and validate a registry file.

    Parameters
    ----------
    path : str or pathlib.Path
        A UTF-8 JSON file.

    Returns
    -------
    SiteRegistry

    Raises
    ------
    SiteProfileError
        If the file cannot be read or is invalid. The message names the file
        but never echoes its content.
    """
    file = Path(path)
    try:
        with file.open("rb") as handle:
            raw = handle.read(MAX_SITE_PROFILES_BYTES + 1)
    except OSError as exc:
        raise SiteProfileError(f"cannot read site profiles file {file.name}") from exc
    return decode_site_profiles(raw)


# ---------------------------------------------------------------------------
# Cross-registry and route checks
# ---------------------------------------------------------------------------


def check_references(
    registry: SiteRegistry,
    *,
    feedback_routes: Mapping[str, str],
    publication_targets: Iterable[str],
    model_providers: Iterable[str],
) -> None:
    """
    Check that every profile reference resolves in its own registry.

    Parameters
    ----------
    registry : SiteRegistry
        The validated site registry.
    feedback_routes : mapping of str to str
        Feedback route ID to the ``site_id`` that route serves.
    publication_targets : iterable of str
        IDs of storage targets with authority ``learn-ai-publication``.
    model_providers : iterable of str
        Resource adapter names an endpoint may carry.

    Raises
    ------
    SiteProfileError
        If a feedback route ID is unknown or serves another site, or a
        publication target ID or an endpoint's provider is unknown.
    """
    providers = frozenset(model_providers)
    for spec in registry.endpoints:
        if spec.provider not in providers:
            raise SiteProfileError(
                f"endpoint {spec.id!r}: provider {spec.provider!r} is not one of "
                f"{', '.join(sorted(providers))}"
            )
    targets = frozenset(publication_targets)
    for profile in registry.profiles:
        feedback = profile.capabilities.get("feedback")
        for route_id in feedback.routes if feedback else ():
            served = feedback_routes.get(route_id)
            if served is None:
                raise SiteProfileError(
                    f"{profile.site_id}: feedback route {route_id!r} does not exist"
                )
            if served != profile.site_id:
                raise SiteProfileError(
                    f"{profile.site_id}: feedback route {route_id!r} serves "
                    f"site {served!r}"
                )
        publication = profile.capabilities.get("learn_publication")
        if publication is not None and publication.target not in targets:
            raise SiteProfileError(
                f"{profile.site_id}: publication target {publication.target!r} "
                "is not a learn-ai-publication target"
            )


def check_route_classes(
    registered: Iterable[tuple[str, str]],
    classified: Mapping[tuple[str, str], str],
) -> None:
    """
    Check that the route table classifies exactly the registered routes.

    Parameters
    ----------
    registered : iterable of (str, str)
        ``(METHOD, path)`` for every route the application serves.
    classified : mapping of (str, str) to str
        ``(METHOD, path)`` to a name from :data:`ROUTE_CLASSES`.

    Raises
    ------
    SiteProfileError
        If a registered route has no class, a classified route is not
        registered (a stale entry), or a class name is unknown.
    """
    bad = sorted(
        f"{m} {p} -> {c}" for (m, p), c in classified.items() if c not in ROUTE_CLASSES
    )
    if bad:
        raise SiteProfileError(f"unknown route class: {'; '.join(bad)}")
    served = set(registered)
    missing = sorted(f"{m} {p}" for m, p in served - set(classified))
    if missing:
        raise SiteProfileError(
            f"route(s) without a capability class: {'; '.join(missing)}"
        )
    stale = sorted(f"{m} {p}" for m, p in set(classified) - served)
    if stale:
        raise SiteProfileError(f"classified route(s) not served: {'; '.join(stale)}")


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------


def feature_combinations() -> tuple[tuple[str, ...], ...]:
    """
    Return every valid ``features`` value, in a fixed order.

    Returns
    -------
    tuple of tuple of str
        All non-empty subsets of :data:`FEATURES`, by size then name.

    Examples
    --------
    >>> len(feature_combinations())
    7
    >>> feature_combinations()[0]
    ('assistant',)
    """
    names = sorted(FEATURES)
    subsets = [
        tuple(name for bit, name in enumerate(names) if mask >> bit & 1)
        for mask in range(1, 1 << len(names))
    ]
    return tuple(sorted(subsets, key=lambda s: (len(s), s)))


def preset_table() -> list[dict[str, Any]]:
    """
    Return each feature combination with the capabilities it enables.

    Returns
    -------
    list of dict
        ``{"features": [...], "capabilities": [...]}`` per combination;
        capabilities in :data:`CAPABILITIES` order.
    """
    return [
        {
            "features": list(combo),
            "capabilities": [
                cap
                for cap in CAPABILITIES
                if any(cap in FEATURES[name] for name in combo)
            ],
        }
        for combo in feature_combinations()
    ]


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _dump(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=False, ensure_ascii=True)


def main(argv: Sequence[str] | None = None) -> int:
    """
    Validate, explain or list site profiles from the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        0 on success, 1 when the registry is invalid or an origin is not
        registered, 2 on a usage error.

    Notes
    -----
    Sub-commands:

    * ``validate FILE``: exit 0 when FILE is a valid registry.
    * ``explain FILE [ORIGIN]``: print every resolved profile, or the one
      that owns ORIGIN.
    * ``presets``: print the 7 feature combinations and their capabilities.

    Output is stable JSON, so CI can compare it with a stored copy. The
    references to feedback routes, storage targets and providers are checked
    by the proxy at startup, not here.
    """
    parser = argparse.ArgumentParser(
        prog="site_profiles", description="Check proxy.site-profiles.v1 files."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="validate a registry file")
    validate.add_argument("file")
    explain = sub.add_parser("explain", help="print resolved profiles")
    explain.add_argument("file")
    explain.add_argument("origin", nargs="?")
    sub.add_parser("presets", help="print the feature combinations")
    args = parser.parse_args(argv)

    if args.command == "presets":
        sys.stdout.write(_dump(preset_table()) + "\n")
        return 0
    try:
        registry = load_site_profiles(args.file)
    except SiteProfileError as exc:
        sys.stderr.write(f"invalid: {exc}\n")
        return 1
    if args.command == "validate":
        sys.stdout.write(_dump(registry.summary()) + "\n")
        return 0
    if args.origin is None:
        sys.stdout.write(_dump([p.as_dict() for p in registry.profiles]) + "\n")
        return 0
    profile = registry.profile_for_origin(args.origin)
    if profile is None:
        sys.stderr.write("not registered\n")
        return 1
    sys.stdout.write(_dump(profile.as_dict()) + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
