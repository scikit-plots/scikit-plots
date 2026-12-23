"""
Route table: where the feedback of one site and one docs channel is stored.

A route table is public, declarative data (contract ``page.feedback-routes.v1``).
It maps ``(site_id, channel)`` to the places where answers are kept. A place is a
word, such as ``github`` (:mod:`._places`), or a storage target that is written out:
one primary and up to four mirrors. A folder of a word and the fields of a target may
hold the placeholders ``{site_id}`` and ``{channel}``, so one route can serve every
channel of a site.

Notes
-----
**User notes.** The file holds no secrets. A target names the environment
variable that holds its credential (``token_env``); the value stays on the
server. Routes are tried in file order and the first route whose site matches
and whose channel pattern matches wins, so put specific channels before
wildcards. A channel with no route is refused (``route_not_found``) instead of
being stored somewhere by default.

**Developer notes.** This module validates structure and renders templates
only. Each rendered target is then validated by the reader that uses it (the
service's target parser), so the rules for a repository name or a branch live
in one place. Resolution is a dictionary lookup for exact channels and a scan
of precompiled patterns otherwise; tables are bounded (:data:`MAX_ROUTES`).

Examples
--------
>>> table = parse_routes(
...     {
...         "contract": "page.feedback-routes.v1",
...         "routes": [
...             {
...                 "id": "docs",
...                 "site_id": "my-docs",
...                 "channels": ["*"],
...                 "site": "https://github.com/org/docs",
...             }
...         ],
...     }
... )
>>> resolved = table.resolve("my-docs", "0.5")
>>> resolved.targets[0]["repo"], resolved.targets[0]["paths"]["feedback"]
('org/docs-feedback', '0.5')
"""

from __future__ import annotations

import copy
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from ._contracts import FeedbackValidationError, normalize_channel, normalize_site_id
from ._places import read_places
from ._stores import StoreError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    from ._stores import Store

logger = logging.getLogger(__name__)

ROUTES_CONTRACT = "page.feedback-routes.v1"
#: Most routes one table may hold.
MAX_ROUTES = 256
#: Most channel patterns one route may list.
MAX_PATTERNS = 64
#: Most storage targets one route may list (one primary, four mirrors).
MAX_TARGETS = 5
#: Largest route-table document accepted, in bytes.
MAX_ROUTES_BYTES = 256 * 1024
#: Placeholders a template may use.
PLACEHOLDERS = ("site_id", "channel")
#: Target fields that may hold placeholders, as key paths into a target.
TEMPLATE_PATHS = (
    ("repo",),
    ("branch",),
    ("database",),
    ("repository_path",),
    ("url",),
    ("paths", "feedback"),
)

_ROUTE_ID_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?\Z")
_PATTERN_RE = re.compile(r"[a-z0-9._*-]{1,64}\Z")
_TEMPLATE_TOKEN_RE = re.compile(r"\{\{|\}\}|\{([^{}]*)\}|[{}]")
_ALLOWED_TOP = frozenset({"contract", "routes"})
_REQUIRED_ROUTE = frozenset({"id", "site_id", "channels"})
_ALLOWED_ROUTE = _REQUIRED_ROUTE | {"site", "storage"}
#: Stands for every site, in a table that serves whoever may write to it.
ANY_SITE = "*"
#: Key names that would carry a secret value; ``token_env`` names a variable.
_SECRET_KEY_WORDS = ("token", "secret", "password", "authorization", "credential")


class RouteConfigError(ValueError):
    """Raised when a route table breaks the ``page.feedback-routes.v1`` rules."""


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RouteConfigError(f"duplicate JSON field in route table: {key}")
        result[key] = value
    return result


def _reject_nonfinite_json(value: str) -> None:
    raise RouteConfigError(f"non-finite JSON number in route table: {value}")


def _check_keys(
    value: Mapping[str, Any],
    allowed: frozenset[str],
    where: str,
    required: frozenset[str] | None = None,
) -> None:
    extras = sorted(str(key) for key in value if key not in allowed)
    if extras:
        raise RouteConfigError(f"{where}: unsupported field(s): {', '.join(extras)}")
    missing = sorted(key for key in required or allowed if key not in value)
    if missing:
        raise RouteConfigError(f"{where}: missing field(s): {', '.join(missing)}")


def parse_template(template: str, *, where: str) -> tuple[tuple[str, str], ...]:
    """
    Split a template into literal and placeholder parts.

    Parameters
    ----------
    template : str
        Text with ``{site_id}`` and ``{channel}`` placeholders; ``{{`` and
        ``}}`` stand for literal braces.
    where : str
        Location named in error messages.

    Returns
    -------
    tuple of (str, str)
        ``("text", literal)`` and ``("field", name)`` parts, in order.

    Raises
    ------
    RouteConfigError
        On an unknown placeholder, a format spec or conversion
        (``{channel!r}``, ``{channel:>3}``), or a lone brace.

    Notes
    -----
    **Developer notes.** ``str.format`` is not used: it would accept attribute
    and index access (``{channel.__class__}``) and format specs, which turn a
    data file into a small program.
    """
    if not isinstance(template, str):
        raise RouteConfigError(f"{where}: template must be a string")
    parts: list[tuple[str, str]] = []
    position = 0
    for match in _TEMPLATE_TOKEN_RE.finditer(template):
        if match.start() > position:
            parts.append(("text", template[position : match.start()]))
        token = match.group(0)
        if token in {"{{", "}}"}:
            parts.append(("text", token[0]))
        elif match.group(1) is None:
            raise RouteConfigError(f"{where}: unbalanced brace in {template!r}")
        elif match.group(1) not in PLACEHOLDERS:
            raise RouteConfigError(
                f"{where}: unknown placeholder {{{match.group(1)}}}; "
                f"use one of {', '.join('{' + n + '}' for n in PLACEHOLDERS)}"
            )
        else:
            parts.append(("field", match.group(1)))
        position = match.end()
    if position < len(template):
        parts.append(("text", template[position:]))
    return tuple(parts)


def render_template(
    parts: tuple[tuple[str, str], ...], *, site_id: str, channel: str
) -> str:
    """Join parsed template *parts* with the given *site_id* and *channel*."""
    values = {"site_id": site_id, "channel": channel}
    return "".join(values[text] if kind == "field" else text for kind, text in parts)


def _channel_pattern(value: Any, *, where: str) -> tuple[str, re.Pattern[str] | None]:
    """Return ``(pattern, compiled)``; *compiled* is ``None`` for an exact channel."""
    if not isinstance(value, str) or not _PATTERN_RE.fullmatch(value):
        raise RouteConfigError(
            f"{where}: a channel pattern uses channel characters and '*' only"
        )
    if "*" not in value:
        try:
            normalize_channel(value)
        except FeedbackValidationError as exc:
            raise RouteConfigError(f"{where}: {exc}") from exc
        return value, None
    if "**" in value:
        raise RouteConfigError(f"{where}: '**' is not a pattern; use one '*'")
    # '*' matches one or more channel characters; every other character is
    # literal. The full channel rule is checked on the channel itself.
    body = "[a-z0-9._-]+".join(re.escape(piece) for piece in value.split("*"))
    return value, re.compile(body + r"\Z")


def _check_no_secret_values(value: Any, *, where: str) -> None:
    """Refuse key names that would hold a credential value in a public file."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            name = str(key).lower()
            if name != "token_env" and any(word in name for word in _SECRET_KEY_WORDS):
                raise RouteConfigError(
                    f"{where}: field {key!r} would hold a secret; a route table is "
                    "public, so name the credential's variable in token_env instead"
                )
            _check_no_secret_values(item, where=f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_no_secret_values(item, where=f"{where}[{index}]")


def _strings(
    value: Any, path: tuple[str, ...]
) -> Iterator[tuple[tuple[str, ...], str]]:
    """Yield ``(path, text)`` for every string inside *value*."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _strings(item, (*path, str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(item, (*path, str(index)))


@dataclass(frozen=True)
class _CompiledTarget:
    raw: Mapping[str, Any]
    templates: tuple[tuple[tuple[str, ...], tuple[tuple[str, str], ...]], ...]


def _compile_target(raw: Any, *, where: str) -> _CompiledTarget:
    if not isinstance(raw, dict):
        raise RouteConfigError(f"{where}: a storage target must be an object")
    _check_no_secret_values(raw, where=where)
    strings = dict(_strings(raw, ()))
    for path in TEMPLATE_PATHS:
        holder: Any = raw
        for key in path[:-1]:
            holder = holder.get(key) if isinstance(holder, dict) else None
        if isinstance(holder, dict) and path[-1] in holder and path not in strings:
            raise RouteConfigError(f"{where}.{'.'.join(path)}: must be a string")
    templates = tuple(
        (path, parse_template(strings[path], where=f"{where}.{'.'.join(path)}"))
        for path in TEMPLATE_PATHS
        if path in strings
    )
    # A placeholder anywhere else would silently stay unrendered.
    for path, value in strings.items():
        if path not in TEMPLATE_PATHS and any(
            f"{{{name}}}" in value for name in PLACEHOLDERS
        ):
            raise RouteConfigError(
                f"{where}.{'.'.join(path)}: placeholders are allowed only in "
                + ", ".join(".".join(p) for p in TEMPLATE_PATHS)
            )
    return _CompiledTarget(
        raw=MappingProxyType(copy.deepcopy(raw)), templates=templates
    )


@dataclass(frozen=True)
class Route:
    """
    One validated route: a site, its channel patterns and storage targets.

    ``repositories`` are the main repository and its copies, when the places are
    words for Git platforms. The service writes to the first of them only.
    """

    id: str
    site_id: str
    channels: tuple[str, ...]
    repositories: tuple[Store, ...]
    _exact: frozenset[str]
    _wildcards: tuple[re.Pattern[str], ...]
    _targets: tuple[_CompiledTarget, ...]

    def matches(self, channel: str) -> bool:
        """Return whether *channel* is served by this route."""
        return channel in self._exact or any(
            pattern.fullmatch(channel) for pattern in self._wildcards
        )

    def render(
        self, channel: str, site_id: str | None = None
    ) -> tuple[dict[str, Any], ...]:
        """
        Render this route's storage targets for *channel*.

        Parameters
        ----------
        channel : str
            A valid channel; this method does not check that the route
            serves it (:meth:`RouteTable.resolve` does).
        site_id : str, optional
            The site, for a route that serves every site.

        Returns
        -------
        tuple of dict
            New dictionaries, one per target, in file order.
        """
        site = site_id or ("any-site" if self.site_id == ANY_SITE else self.site_id)
        return tuple(
            _render_target(target, site_id=site, channel=channel)
            for target in self._targets
        )

    def sample_channel(self) -> str | None:
        """
        Return one valid channel this route serves, or ``None``.

        Notes
        -----
        **Developer notes.** Used to validate rendered targets at start. An
        exact channel is returned as it is; for a pattern, each ``*`` is
        replaced by ``0`` and the result is kept when it is a valid channel.
        """
        for pattern in self.channels:
            candidate = pattern.replace("*", "0")
            try:
                normalize_channel(candidate)
            except FeedbackValidationError:
                continue
            if self.matches(candidate):
                return candidate
        return None


@dataclass(frozen=True)
class ResolvedRoute:
    """The storage targets of one route, rendered for one site and channel."""

    route_id: str
    site_id: str
    channel: str
    targets: tuple[dict[str, Any], ...]


def _render_target(
    target: _CompiledTarget, *, site_id: str, channel: str
) -> dict[str, Any]:
    rendered = copy.deepcopy(dict(target.raw))
    for path, parts in target.templates:
        text = render_template(parts, site_id=site_id, channel=channel)
        if len(path) == 1:
            rendered[path[0]] = text
        else:
            rendered[path[0]] = {**rendered[path[0]], path[1]: text}
    return rendered


@dataclass(frozen=True)
class RouteTable:
    """
    Ordered, validated routes with first-match resolution.

    Use :func:`parse_routes`, :func:`decode_routes` or :func:`load_routes` to
    build one.
    """

    routes: tuple[Route, ...]

    @property
    def site_ids(self) -> tuple[str, ...]:
        """Site IDs that the routes name, in first-seen order."""
        return tuple(
            dict.fromkeys(
                route.site_id for route in self.routes if route.site_id != ANY_SITE
            )
        )

    def serves(self, site_id: str) -> bool:
        """Return whether at least one route takes answers of *site_id*."""
        return any(route.site_id in {site_id, ANY_SITE} for route in self.routes)

    def find(self, site_id: str, channel: str) -> Route | None:
        """Return the first route serving *site_id* and *channel*, or ``None``."""
        for route in self.routes:
            if route.site_id in {site_id, ANY_SITE} and route.matches(channel):
                return route
        return None

    def resolve(self, site_id: Any, channel: Any) -> ResolvedRoute:
        """
        Render the storage targets for one feedback event.

        Parameters
        ----------
        site_id : str
            The event's site.
        channel : str
            The event's docs channel.

        Returns
        -------
        ResolvedRoute
            Targets with every placeholder filled in; each call returns new
            dictionaries, so a caller may change them freely.

        Raises
        ------
        FeedbackValidationError
            ``invalid_channel`` or the site rule if an identifier is
            malformed; ``route_not_found`` if no route serves the pair.
        """
        site = normalize_site_id(site_id)
        lane = normalize_channel(channel)
        route = self.find(site, lane)
        if route is None:
            raise FeedbackValidationError(
                "no feedback route serves this site and channel",
                code="route_not_found",
            )
        return ResolvedRoute(
            route_id=route.id,
            site_id=site,
            channel=lane,
            targets=route.render(lane, site),
        )


def _places_of(
    raw: dict[str, Any], where: str
) -> tuple[tuple[_CompiledTarget, ...], tuple[Store, ...]]:
    """Read where one route keeps answers: its targets, its repository and copies."""
    try:
        storage, repositories = read_places(
            raw.get("storage"), site=raw.get("site", "")
        )
    except StoreError as exc:
        raise RouteConfigError(f"{where}.storage: {exc}") from exc
    if len(storage) > MAX_TARGETS:
        raise RouteConfigError(
            f"{where}.storage: list 1 to {MAX_TARGETS} storage targets"
        )
    targets = tuple(
        _compile_target(item, where=f"{where}.storage[{position}]")
        for position, item in enumerate(storage)
    )
    roles = [target.raw.get("role") for target in targets]
    if roles.count("primary") != 1 or any(
        r not in {"primary", "mirror"} for r in roles
    ):
        raise RouteConfigError(
            f"{where}.storage: exactly one target has role 'primary'; "
            "every other target has role 'mirror'"
        )
    target_ids = [target.raw.get("id") for target in targets]
    if len(set(target_ids)) != len(target_ids):
        raise RouteConfigError(f"{where}.storage: target ids must be unique")
    return targets, repositories


def _parse_route(raw: Any, *, index: int) -> Route:
    where = f"routes[{index}]"
    if not isinstance(raw, dict):
        raise RouteConfigError(f"{where}: a route must be an object")
    _check_keys(raw, _ALLOWED_ROUTE, where, _REQUIRED_ROUTE)
    route_id = raw["id"]
    if not isinstance(route_id, str) or not _ROUTE_ID_RE.fullmatch(route_id):
        raise RouteConfigError(
            f"{where}.id: use 1-64 lower-case letters, digits or '-'"
        )
    try:
        site_id = raw["site_id"]
        if site_id != ANY_SITE:
            site_id = normalize_site_id(site_id)
    except FeedbackValidationError as exc:
        raise RouteConfigError(f"{where}.site_id: {exc}") from exc
    channels = raw["channels"]
    if not isinstance(channels, list) or not 1 <= len(channels) <= MAX_PATTERNS:
        raise RouteConfigError(
            f"{where}.channels: list 1 to {MAX_PATTERNS} channel patterns"
        )
    exact: set[str] = set()
    wildcards: list[re.Pattern[str]] = []
    names: list[str] = []
    for position, value in enumerate(channels):
        pattern, compiled = _channel_pattern(
            value, where=f"{where}.channels[{position}]"
        )
        if pattern in names:
            raise RouteConfigError(f"{where}.channels: {pattern!r} is listed twice")
        names.append(pattern)
        if compiled is None:
            exact.add(pattern)
        else:
            wildcards.append(compiled)
    targets, repositories = _places_of(raw, where)
    return Route(
        id=route_id,
        site_id=site_id,
        channels=tuple(names),
        repositories=repositories,
        _exact=frozenset(exact),
        _wildcards=tuple(wildcards),
        _targets=targets,
    )


def _check_reachable(routes: list[Route]) -> None:
    """
    Refuse a pattern that an earlier route of this site, or of all, always wins.

    Detected exactly: an exact channel matched by an earlier route, a repeated
    pattern, and any pattern after a site's catch-all ``"*"``. Wildcard
    patterns that only partly overlap are legal and resolve first-match.
    """
    seen: dict[str, list[tuple[Route, str]]] = {}
    for route in routes:
        earlier = seen.setdefault(route.site_id, [])
        for_all = seen.get(ANY_SITE, []) if route.site_id != ANY_SITE else []
        for pattern in route.channels:
            for prior, prior_pattern in [*for_all, *earlier]:
                shadowed = prior_pattern in {"*", pattern} or (
                    "*" not in pattern and prior.matches(pattern)
                )
                if shadowed:
                    raise RouteConfigError(
                        f"route {route.id!r}: channel pattern {pattern!r} can never "
                        f"match; route {prior.id!r} ({prior_pattern!r}) comes first"
                    )
        earlier.extend((route, pattern) for pattern in route.channels)


def parse_routes(payload: Any) -> RouteTable:
    """
    Validate a decoded route table.

    Parameters
    ----------
    payload : dict
        ``{"contract": "page.feedback-routes.v1", "routes": [...]}``.

    Returns
    -------
    RouteTable
        The validated, ordered table.

    Raises
    ------
    RouteConfigError
        On any structural error: unknown or missing fields, a malformed
        identifier or pattern, a bad template, a field that would hold a
        secret, not exactly one primary target, duplicate route ids, or an
        unreachable pattern.

    See Also
    --------
    decode_routes : Parse JSON text with strict semantics first.
    load_routes : Read a file, then decode it.
    """
    if not isinstance(payload, dict):
        raise RouteConfigError("route table must be a JSON object")
    _check_keys(payload, _ALLOWED_TOP, "route table")
    if payload["contract"] != ROUTES_CONTRACT:
        raise RouteConfigError(f"route table contract must be {ROUTES_CONTRACT!r}")
    raw_routes = payload["routes"]
    if not isinstance(raw_routes, list) or not 1 <= len(raw_routes) <= MAX_ROUTES:
        raise RouteConfigError(f"routes: list 1 to {MAX_ROUTES} routes")
    routes = [_parse_route(item, index=index) for index, item in enumerate(raw_routes)]
    ids = [route.id for route in routes]
    if len(set(ids)) != len(ids):
        raise RouteConfigError("routes: route ids must be unique")
    _check_reachable(routes)
    return RouteTable(routes=tuple(routes))


def decode_routes(raw: bytes | str) -> RouteTable:
    """
    Parse route-table JSON text, then validate it with :func:`parse_routes`.

    Duplicate object keys, ``NaN``/``Infinity`` and documents larger than
    :data:`MAX_ROUTES_BYTES` are refused, so two JSON readers cannot disagree
    about which route a file means.
    """
    if not isinstance(raw, (bytes, str)):
        raise RouteConfigError("route table must be JSON text")
    size = len(raw.encode("utf-8") if isinstance(raw, str) else raw)
    if size > MAX_ROUTES_BYTES:
        raise RouteConfigError(f"route table exceeds {MAX_ROUTES_BYTES} bytes")
    try:
        payload = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json,
        )
    except RouteConfigError:
        raise
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
        ValueError,
    ) as exc:
        raise RouteConfigError("route table is not valid JSON") from exc
    return parse_routes(payload)


def load_routes(path: str | Path) -> RouteTable:
    """
    Read and validate a route-table file.

    Parameters
    ----------
    path : str or pathlib.Path
        A UTF-8 JSON file.

    Returns
    -------
    RouteTable

    Raises
    ------
    RouteConfigError
        If the file is missing, larger than :data:`MAX_ROUTES_BYTES`, or
        invalid.
    """
    file = Path(path)
    try:
        with file.open("rb") as handle:
            raw = handle.read(MAX_ROUTES_BYTES + 1)
    except OSError as exc:
        raise RouteConfigError(f"cannot read route table {file.name!r}") from exc
    table = decode_routes(raw)
    # Counts and the file name only: a table is public, but a record still
    # names what was loaded, never its contents (Rule 141).
    logger.debug(
        "loaded route table %s: %d route(s), %d site(s)",
        file.name,
        len(table.routes),
        len(table.site_ids),
    )
    return table
